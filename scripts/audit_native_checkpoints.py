#!/usr/bin/env python3
"""NumPy reconstruction of predictions from both released DeepKla checkpoints.

Checkpoints (under --data-dir, default data/raw):
  1. GitHub repository checkpoint (DeepKla/predict/51bp_rusuan.h5 @ d9f0f5ef987c,
     Keras 2.0.6 weights-only HDF5, 632,184 B,
     SHA-256 1b75a502b57b25d875232c7820f66dff33714890de5b2cfcfbadf3a7d2925103).
  2. Official DeepKla web-server checkpoint (extracted from
     http://lin-group.cn/server/DeepKla/predict/code.rar -> 51bp_rusuan_test.h5,
     Keras 2.1.2 full model+optimizer HDF5, 1,243,936 B,
     SHA-256 efa2b16c5acaa9d01888b1dbc4f36c97655e2b6a3695e04285691c0c5c08093b).

Implements a NumPy operator reconstruction of the Keras 2.0.6 / 2.1.2
TensorFlow-backend inference graph directly from the HDF5 float32 weight arrays
on single-threaded CPU without executing upstream top-level scripts:
  - Encoding: trans() + createTrainTestData(nb_words=23, start_char=1,
    oov_char=2, index_from=3) + pre-padding to maxlen=200 (maps 'Y'=20 -> 23 -> oov=2).
  - Architecture:
      Embedding(23, 128, mask_zero=False) -> Dropout(0.25, eval no-op)
      -> Conv1D(64, k=10, valid, relu) -> MaxPool1D(2)
      -> Conv1D(64, k=5, valid, relu) -> MaxPool1D(2)
      -> Bidirectional(GRU(50, return_sequences=True, hard_sigmoid, tanh, reset_after=False), concat)
      -> AttentionWithContext(100): Keras K.dot(x, K.expand_dims(W)) -> x @ W.T + b -> tanh -> @ u -> exp/sum
      -> Dense(1) -> Sigmoid.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import sklearn
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import fisher_exact
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold

from audit_datasets_and_splits import conflicting_label_rows, legacy_stratified_folds

REPO_ROOT = Path(__file__).resolve().parents[1]

AA_DIC = {
    "A": 1, "B": 22, "U": 23, "J": 24, "Z": 25, "O": 26,
    "C": 2, "D": 3, "E": 4, "F": 5, "G": 6, "H": 7, "I": 8,
    "K": 9, "L": 10, "M": 11, "N": 12, "P": 13, "Q": 14,
    "R": 15, "S": 16, "T": 17, "V": 18, "W": 19, "Y": 20, "X": 21,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_fasta(path: Path) -> List[Tuple[str, int]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [(lines[i + 1], int(lines[i][1:].strip())) for i in range(0, len(lines), 2)]


def encode_deepkla_exact(seqs: List[str], nb_words: int = 23, maxlen: int = 200) -> np.ndarray:
    mat = np.full((len(seqs), maxlen), 0, dtype=np.int64)
    for row_i, s in enumerate(seqs):
        raw = [AA_DIC[ch] for ch in s]
        toks = [1] + [w + 3 for w in raw]
        toks = [2 if (w >= nb_words or w < 0) else w for w in toks]
        seq_len = len(toks)
        mat[row_i, maxlen - seq_len :] = toks
    return mat


def hard_sigmoid_keras2(x: np.ndarray) -> np.ndarray:
    return np.clip(0.2 * x + 0.5, 0.0, 1.0).astype(np.float32)


def conv1d_valid_relu(x: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
    n_batch, t_len, c_in = x.shape
    k_len, c_in_w, c_out = W.shape
    assert c_in == c_in_w
    t_out = t_len - k_len + 1
    win = sliding_window_view(x, k_len, axis=1)
    win = np.transpose(win, (0, 1, 3, 2)).reshape(n_batch * t_out, k_len * c_in)
    out = (win @ W.reshape(k_len * c_in, c_out)).reshape(n_batch, t_out, c_out) + b
    return np.maximum(out, 0.0).astype(np.float32)


def maxpool1d_2(x: np.ndarray) -> np.ndarray:
    n_batch, t_len, channels = x.shape
    t2 = t_len // 2
    return x[:, : t2 * 2, :].reshape(n_batch, t2, 2, channels).max(axis=2)


def gru_keras2(
    x: np.ndarray,
    W: np.ndarray,
    U: np.ndarray,
    b: np.ndarray,
    go_backwards: bool = False,
) -> np.ndarray:
    if go_backwards:
        x = x[:, ::-1, :]
    n_batch, t_len, _ = x.shape
    units = U.shape[0]
    w_z, w_r, w_h = W[:, :units], W[:, units : 2 * units], W[:, 2 * units :]
    u_z, u_r, u_h = U[:, :units], U[:, units : 2 * units], U[:, 2 * units :]
    b_z, b_r, b_h = b[:units], b[units : 2 * units], b[2 * units :]

    x_z = x @ w_z + b_z
    x_r = x @ w_r + b_r
    x_h = x @ w_h + b_h

    h_tm1 = np.full((n_batch, units), 0.0, dtype=np.float32)
    outs = np.empty((n_batch, t_len, units), dtype=np.float32)
    for t in range(t_len):
        z = hard_sigmoid_keras2(x_z[:, t, :] + h_tm1 @ u_z)
        r = hard_sigmoid_keras2(x_r[:, t, :] + h_tm1 @ u_r)
        hh = np.tanh(x_h[:, t, :] + (r * h_tm1) @ u_h).astype(np.float32)
        h_tm1 = (z * h_tm1 + (1.0 - z) * hh).astype(np.float32)
        outs[:, t, :] = h_tm1
    if go_backwards:
        outs = outs[:, ::-1, :]
    return outs


def forward_deepkla_h5(x_idx: np.ndarray, h5_path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    with h5py.File(h5_path, "r") as f:
        kv = f.attrs["keras_version"]
        bk = f.attrs["backend"]
        meta = {
            "keras_version": kv.decode() if isinstance(kv, bytes) else str(kv),
            "backend": bk.decode() if isinstance(bk, bytes) else str(bk),
            "has_model_config": "model_config" in f.attrs,
            "has_optimizer_weights": "optimizer_weights" in f,
        }
        g = f["model_weights"] if "model_weights" in f else f
        emb_w = g["embedding_5/embedding_5/embeddings:0"][:].astype(np.float32)
        c1_w = g["conv1d_9/conv1d_9/kernel:0"][:].astype(np.float32)
        c1_b = g["conv1d_9/conv1d_9/bias:0"][:].astype(np.float32)
        c2_w = g["conv1d_10/conv1d_10/kernel:0"][:].astype(np.float32)
        c2_b = g["conv1d_10/conv1d_10/bias:0"][:].astype(np.float32)
        fg_w = g["bidirectional_5/bidirectional_5/forward_gru_5/kernel:0"][:].astype(np.float32)
        fg_u = g["bidirectional_5/bidirectional_5/forward_gru_5/recurrent_kernel:0"][:].astype(np.float32)
        fg_b = g["bidirectional_5/bidirectional_5/forward_gru_5/bias:0"][:].astype(np.float32)
        bg_w = g["bidirectional_5/bidirectional_5/backward_gru_5/kernel:0"][:].astype(np.float32)
        bg_u = g["bidirectional_5/bidirectional_5/backward_gru_5/recurrent_kernel:0"][:].astype(np.float32)
        bg_b = g["bidirectional_5/bidirectional_5/backward_gru_5/bias:0"][:].astype(np.float32)
        att_w = g["attention_with_context_5/attention_with_context_5/attention_with_context_5_W:0"][:].astype(np.float32)
        att_b = g["attention_with_context_5/attention_with_context_5/attention_with_context_5_b:0"][:].astype(np.float32)
        att_u = g["attention_with_context_5/attention_with_context_5/attention_with_context_5_u:0"][:].astype(np.float32)
        dn_w = g["dense_5/dense_5/kernel:0"][:].astype(np.float32)
        dn_b = g["dense_5/dense_5/bias:0"][:].astype(np.float32)

    x = emb_w[x_idx]
    x = maxpool1d_2(conv1d_valid_relu(x, c1_w, c1_b))
    x = maxpool1d_2(conv1d_valid_relu(x, c2_w, c2_b))
    fwd = gru_keras2(x, fg_w, fg_u, fg_b, go_backwards=False)
    bwd = gru_keras2(x, bg_w, bg_u, bg_b, go_backwards=True)
    h = np.concatenate([fwd, bwd], axis=-1)

    # Keras 2.0.6/2.1.2 K.dot(h, K.expand_dims(W)) contraction -> matmul(h, W.T).
    uit = np.tanh(h @ att_w.T + att_b).astype(np.float32)
    ait = (uit @ att_u).astype(np.float32)
    a = np.exp(ait.astype(np.float64))
    a = a / (np.sum(a, axis=1, keepdims=True) + 1e-7)
    ctx = np.sum(h.astype(np.float64) * a[:, :, None], axis=1)
    logits = (ctx @ dn_w.astype(np.float64) + dn_b.astype(np.float64)).reshape(-1)
    probs = 1.0 / (1.0 + np.exp(-logits))
    return probs.astype(np.float64), meta


def score_distinct_windows(rows: List[Tuple[str, int]], checkpoint: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    windows = list(dict.fromkeys(seq for seq, _ in rows))
    scores, metadata = forward_deepkla_h5(encode_deepkla_exact(windows), checkpoint)
    score_by_window = dict(zip(windows, scores, strict=True))
    return np.array([score_by_window[seq] for seq, _ in rows]), metadata


def eval_stratum(y: np.ndarray, s: np.ndarray, n_boot: int = 10000, seed: int = 20261203) -> Dict[str, Any]:
    auc = float(roc_auc_score(y, s))
    auprc = float(average_precision_score(y, s))
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    aucs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sp_b = s[rng.choice(pos_idx, size=len(pos_idx), replace=True)]
        sn_b = np.sort(s[rng.choice(neg_idx, size=len(neg_idx), replace=True)])
        below = np.searchsorted(sn_b, sp_b, side="left")
        at_or_below = np.searchsorted(sn_b, sp_b, side="right")
        aucs[b] = (below.sum() + at_or_below.sum()) / (2 * len(sp_b) * len(sn_b))

    n1, n2 = len(pos_idx), len(neg_idx)
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc * auc / (1.0 + auc)
    var = (auc * (1.0 - auc) + (n1 - 1) * (q1 - auc * auc) + (n2 - 1) * (q2 - auc * auc)) / (n1 * n2)
    hm_se = float(np.sqrt(max(var, 0.0)))

    pred = (s >= 0.5).astype(int)
    tp = int(np.sum((pred == 1) & (y == 1)))
    tn = int(np.sum((pred == 0) & (y == 0)))
    fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1)))
    return {
        "n": int(len(y)),
        "n_pos": int(n1),
        "n_neg": int(n2),
        "auroc": auc,
        "auprc": auprc,
        "strat_boot_ci95": [float(np.quantile(aucs, 0.025)), float(np.quantile(aucs, 0.975))],
        "strat_boot_sd": float(np.std(aucs, ddof=1)),
        "hanley_mcneil_se": hm_se,
        "acc": float(accuracy_score(y, pred)),
        "sn_rec": float(recall_score(y, pred, zero_division=0)),
        "sp": float(tn / n2) if n2 else 0.0,
        "pre": float(precision_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def singleton_negative_rates(train80, split, holdout, unique_negative, scores) -> dict:
    fold_train, fold_validation = split
    groups = {
        "fold_train": train80[fold_train],
        "fold_validation": train80[fold_validation],
        "holdout20": holdout,
    }
    rates = {}
    for name, indices in groups.items():
        retained = indices[unique_negative[indices]]
        rates[name] = {"false_positives": int((scores[retained] >= 0.5).sum()), "n": len(retained)}
    fit = rates["fold_train"]
    val = rates["fold_validation"]
    hold = rates["holdout20"]
    fit_row = [fit["false_positives"], fit["n"] - fit["false_positives"]]
    val_row = [val["false_positives"], val["n"] - val["false_positives"]]
    hold_row = [hold["false_positives"], hold["n"] - hold["false_positives"]]
    excluded = [v + h for v, h in zip(val_row, hold_row, strict=True)]
    return {
        **rates,
        "train_vs_validation_fisher_p": float(fisher_exact([fit_row, val_row]).pvalue),
        "train_vs_holdout20_fisher_p": float(fisher_exact([fit_row, hold_row]).pvalue),
        "train_vs_excluded_fisher_p": float(fisher_exact([fit_row, excluded]).pvalue),
    }


def fold4_singleton_negative_check(train_rows, labels, scores) -> dict:
    counts = Counter(seq for seq, label in train_rows if label == 0)
    unique_negative = np.array([label == 0 and counts[seq] == 1 for seq, label in train_rows])
    order = np.random.RandomState(113).permutation(len(labels))
    cut = int(len(labels) * 0.8)
    train80 = order[:cut]
    current = list(StratifiedKFold(5, shuffle=True, random_state=7).split(train80, labels[train80]))
    legacy = list(legacy_stratified_folds(labels[train80], 5, 7))
    modern_rates = [
        singleton_negative_rates(train80, fold, order[cut:], unique_negative, scores)
        for fold in current
    ]
    legacy_rates = [
        singleton_negative_rates(train80, fold, order[cut:], unique_negative, scores)
        for fold in legacy
    ]
    return {
        "modern_sklearn_version": sklearn.__version__,
        "modern": modern_rates[4],
        "legacy_0_20_4": legacy_rates[4],
        "modern_all_folds": modern_rates,
        "legacy_all_folds": legacy_rates,
        "validation_overlap_rows": int(np.intersect1d(current[4][1], legacy[4][1]).size),
        "modern_validation_rows": len(current[4][1]),
        "legacy_validation_rows": len(legacy[4][1]),
        "scope": (
            "Array positions give the zero-based fold numbers. Modern and legacy summary "
            "entries report fold 4. The historical fold membership and the Figure 2 checkpoint "
            "remain unresolved."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data/raw",
        help="Directory holding verified upstream inputs (default: data/raw).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "replay_out",
        help="Output directory for score CSVs, JSON, and Markdown summaries (default: replay_out).",
    )
    args = parser.parse_args()
    sources = args.data_dir
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    gh_h5 = sources / "deep_original.h5"
    ws_h5 = sources / "webserver_extracted" / "code" / "51bp_rusuan_test.h5"

    out_json = out_dir / "native_checkpoints.json"
    out_md = out_dir / "native_checkpoints.md"
    out_csv_test = out_dir / "deepkla_native_test_scores_both_checkpoints.csv"
    out_csv_train = out_dir / "deepkla_native_train_scores_both_checkpoints.csv"

    train_rows = parse_fasta(sources / "deep_train.fa")
    test_rows = parse_fasta(sources / "deep_test.fa")
    train_pos_set = {s for s, y in train_rows if y == 1}
    train_neg_set = {s for s, y in train_rows if y == 0}
    train_all_set = train_pos_set | train_neg_set

    y_train = np.array([y for _, y in train_rows], dtype=np.int64)
    y_test = np.array([y for _, y in test_rows], dtype=np.int64)
    is_overlap = np.array([s in train_all_set for s, _ in test_rows], dtype=bool)
    conflicts = conflicting_label_rows(test_rows)
    absent_conflict_groups = sorted(
        sorted(indices) for seq, indices in conflicts.items() if seq not in train_all_set
    )
    assert len(absent_conflict_groups) == 1 and len(absent_conflict_groups[0]) == 2, (
        f"Expected single discordant residual pair, got {absent_conflict_groups}"
    )
    res_pair = absent_conflict_groups[0]
    assert tuple(res_pair) == (169, 263), f"Unexpected residual conflict row indices: {res_pair}"
    assert [int(y_test[i]) for i in res_pair] == [1, 0], (
        f"Unexpected residual conflict labels: {[int(y_test[i]) for i in res_pair]}"
    )
    assert test_rows[res_pair[0]][0] == test_rows[res_pair[1]][0]
    conflict_neg_indices = {
        idx for indices in conflicts.values() for idx in indices if y_test[idx] == 0
    }
    retain_no_conflict_neg = np.array([i not in conflict_neg_indices for i in range(len(test_rows))])
    retain = np.array([seq not in conflicts for seq, _ in test_rows])
    drop_neg_overlap = is_overlap & retain_no_conflict_neg
    drop_neg_absent = ~is_overlap & retain_no_conflict_neg
    clean_overlap = is_overlap & retain
    clean_absent = ~is_overlap & retain

    s_tr_gh, meta_gh = score_distinct_windows(train_rows, gh_h5)
    s_te_gh, _ = score_distinct_windows(test_rows, gh_h5)

    s_tr_ws, meta_ws = score_distinct_windows(train_rows, ws_h5)
    s_te_ws, _ = score_distinct_windows(test_rows, ws_h5)
    assert s_te_ws[res_pair[0]] == s_te_ws[res_pair[1]]
    assert s_te_gh[res_pair[0]] == s_te_gh[res_pair[1]]

    with out_csv_test.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "row_idx",
            "true_label",
            "in_train_exact",
            "in_train_pos",
            "in_train_neg",
            "github_51bp_rusuan_score",
            "webserver_51bp_rusuan_test_score",
        ])
        for i, (seq, lbl) in enumerate(test_rows):
            w.writerow([
                i,
                lbl,
                int(seq in train_all_set),
                int(seq in train_pos_set),
                int(seq in train_neg_set),
                f"{s_te_gh[i]:.10f}",
                f"{s_te_ws[i]:.10f}",
            ])

    with out_csv_train.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_idx", "true_label", "github_51bp_rusuan_score", "webserver_51bp_rusuan_test_score"])
        for i, label in enumerate(y_train):
            w.writerow([i, int(label), f"{s_tr_gh[i]:.17g}", f"{s_tr_ws[i]:.17g}"])

    displayed_scores = np.asarray([float("%.2f" % (score * 100)) for score in s_te_ws])
    displayed_f32 = np.asarray([
        float("%.2f" % (score * np.float32(100))) for score in s_te_ws.astype(np.float32)
    ])
    test_metrics = eval_stratum(y_test, s_te_ws)
    displayed_auroc = float(roc_auc_score(y_test, displayed_scores))
    displayed_ap = float(average_precision_score(y_test, displayed_scores))
    table2_values = {
        "ACC": test_metrics["acc"],
        "Rec": test_metrics["sn_rec"],
        "Pre": test_metrics["pre"],
        "AUC": displayed_auroc,
        "MCC": test_metrics["mcc"],
        "F1": test_metrics["f1"],
        "SP": test_metrics["sp"],
        "AUPRC": displayed_ap,
    }
    article = ET.parse(sources / "pcbertkla_PMC12629241.xml")
    table = next(t for t in article.findall(".//table-wrap") if t.findtext("label") == "Table 2")
    rows = [["".join(cell.itertext()).strip() for cell in row] for row in table.findall(".//tr")]
    deepkla_row = next(row for row in rows if row[0] == "DeepKla")
    table2_recorded = dict(zip(rows[0][1:], deepkla_row[1:]))

    res = {
        "webserver_displayed_percent_test_354": {
            "auroc": displayed_auroc,
            "average_precision": displayed_ap,
            "float32_multiply_sensitivity": {
                "changed_zero_based_rows": np.flatnonzero(displayed_scores != displayed_f32).tolist(),
                "auroc": float(roc_auc_score(y_test, displayed_f32)),
                "average_precision": float(average_precision_score(y_test, displayed_f32)),
            },
            "pcbert_table2_deepkla_four_decimal_matches": {
                key: f"{value:.4f}" == table2_recorded[key] for key, value in table2_values.items()
            },
        },
        "schema": "deepkla_audit_native_checkpoints_v2",
        "inference_scope": (
            "NumPy implementation of the model operators. Attention normalization, context "
            "accumulation and output projection use float64. Each distinct window is evaluated "
            "once per cohort and its score is joined back to all rows."
        ),
        "scores_csv": out_csv_test.name,
        "scores_csv_sha256": sha256_file(out_csv_test),
        "train_scores_csv": out_csv_train.name,
        "train_scores_csv_sha256": sha256_file(out_csv_train),
        "label_conflict_sensitivity": {
            "scope": (
                "Descriptive point-estimate sensitivity across the five discordant test windows "
                "(all five match experimentally supported positives in Gao et al., 2020 Table_1.XLSX, "
                "verified independently by scripts/audit_primary_site_lineage.py -> primary_site_lineage.json): "
                "(1) original released labels (under checkpoints), (2) removing only the five "
                "conflicting negative rows while retaining the Gao-supported positive rows, and "
                "(3) pair-dropping both rows for each conflicting window."
            ),
            "n_conflicting_windows": len(conflicts),
            "n_conflicting_negative_rows": len(conflict_neg_indices),
            "residual_conflict_pair": {
                "row_indices_0based": [int(i) for i in res_pair],
                "labels": [int(y_test[i]) for i in res_pair],
                "webserver_score": float(s_te_ws[res_pair[0]]),
                "webserver_score_rounded_6dec": f"{s_te_ws[res_pair[0]]:.6f}",
                "github_score": float(s_te_gh[res_pair[0]]),
            },
            "webserver_all_drop_conflicting_negatives": {
                "n": int(retain_no_conflict_neg.sum()),
                "n_pos": int(y_test[retain_no_conflict_neg].sum()),
                "n_neg": int((y_test[retain_no_conflict_neg] == 0).sum()),
                "auroc": float(roc_auc_score(y_test[retain_no_conflict_neg], s_te_ws[retain_no_conflict_neg])),
                "positives_detected_at_gt_0.5": int(((s_te_ws[retain_no_conflict_neg] > 0.5) & (y_test[retain_no_conflict_neg] == 1)).sum()),
            },
            "webserver_overlap_drop_conflicting_negatives": {
                "n": int(drop_neg_overlap.sum()),
                "n_pos": int(y_test[drop_neg_overlap].sum()),
                "n_neg": int((y_test[drop_neg_overlap] == 0).sum()),
                "auroc": float(roc_auc_score(y_test[drop_neg_overlap], s_te_ws[drop_neg_overlap])),
                "positives_detected_at_gt_0.5": int(((s_te_ws[drop_neg_overlap] > 0.5) & (y_test[drop_neg_overlap] == 1)).sum()),
            },
            "webserver_absent_drop_conflicting_negatives": {
                "n": int(drop_neg_absent.sum()),
                "n_pos": int(y_test[drop_neg_absent].sum()),
                "n_neg": int((y_test[drop_neg_absent] == 0).sum()),
                "auroc": float(roc_auc_score(y_test[drop_neg_absent], s_te_ws[drop_neg_absent])),
                "positives_detected_at_gt_0.5": int(((s_te_ws[drop_neg_absent] > 0.5) & (y_test[drop_neg_absent] == 1)).sum()),
            },
            "webserver_all_without_conflicting_labels": {
                "n": int(retain.sum()),
                "n_pos": int(y_test[retain].sum()),
                "n_neg": int((y_test[retain] == 0).sum()),
                "auroc": float(roc_auc_score(y_test[retain], s_te_ws[retain])),
                "positives_detected_at_gt_0.5": int(((s_te_ws[retain] > 0.5) & (y_test[retain] == 1)).sum()),
            },
            "webserver_overlap_without_conflicting_labels": eval_stratum(
                y_test[clean_overlap], s_te_ws[clean_overlap]
            ),
            "webserver_absent_without_conflicting_labels": eval_stratum(
                y_test[clean_absent], s_te_ws[clean_absent]
            ),
            "github_overlap_without_conflicting_labels": eval_stratum(
                y_test[clean_overlap], s_te_gh[clean_overlap]
            ),
            "github_absent_without_conflicting_labels": eval_stratum(
                y_test[clean_absent], s_te_gh[clean_absent]
            ),
        },
        "published_paper_claims": {
            "DeepKla_iMeta2022_Fig2BD_indep354": {
                "Sn": 0.9718, "Sp": 0.8927, "Acc": 0.9322, "MCC": 0.8671, "AUC": 0.9722,
            },
            "PCBertKla_BIB2025_Table2_DeepKla_indep354": {
                "ACC": 0.9322, "Rec": 0.9718, "Pre": 0.9005, "AUC": 0.9618,
                "MCC": 0.8671, "F1": 0.9348, "SP": 0.8927, "AUPRC": 0.9444,
            },
        },
        "checkpoints": {
            "webserver_51bp_rusuan_test_h5": {
                "source_url": "http://lin-group.cn/server/DeepKla/predict/code.rar",
                "archive_sha256": sha256_file(sources / "webserver_code.rar"),
                "file": "data/raw/webserver_extracted/code/51bp_rusuan_test.h5",
                "size_bytes": ws_h5.stat().st_size,
                "sha256": sha256_file(ws_h5),
                "h5_metadata": meta_ws,
                "note": "The iMeta Figure 2 AUROC of 0.9722 remains unattributed.",
                "train_3487": eval_stratum(y_train, s_tr_ws),
                "test_all_354": test_metrics,
                "fold4_singleton_negative_check": fold4_singleton_negative_check(train_rows, y_train, s_tr_ws),
                "test_overlap_255": eval_stratum(y_test[is_overlap], s_te_ws[is_overlap]),
                "test_unseen_99": eval_stratum(y_test[~is_overlap], s_te_ws[~is_overlap]),
            },
            "github_51bp_rusuan_h5": {
                "source_url": "https://raw.githubusercontent.com/linDing-group/DeepKla/d9f0f5ef987cd65f1562f1ba312e5608ddd44f9e/DeepKla/predict/51bp_rusuan.h5",
                "file": "data/raw/deep_original.h5",
                "sha256": sha256_file(gh_h5),
                "h5_metadata": meta_gh,
                "note": "The relationship to the original Figure 2 checkpoint is unresolved.",
                "train_3487": eval_stratum(y_train, s_tr_gh),
                "test_all_354": eval_stratum(y_test, s_te_gh),
                "test_overlap_255": eval_stratum(y_test[is_overlap], s_te_gh[is_overlap]),
                "test_unseen_99": eval_stratum(y_test[~is_overlap], s_te_gh[~is_overlap]),
            },
        },
        "unseen_7_positives_raw_scores": [
            {
                "row_idx": i,
                "label": int(lbl),
                "webserver_h5_score": float(s_te_ws[i]),
                "github_h5_score": float(s_te_gh[i]),
                "sequence": seq,
            }
            for i, (seq, lbl) in enumerate(test_rows)
            if (not is_overlap[i]) and lbl == 1
        ],
    }
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    fold_check = res["checkpoints"]["webserver_51bp_rusuan_test_h5"]["fold4_singleton_negative_check"]
    clean = res["label_conflict_sensitivity"]
    ws_unseen = res["checkpoints"]["webserver_51bp_rusuan_test_h5"]["test_unseen_99"]
    rp = clean["residual_conflict_pair"]
    dn_ov = clean["webserver_overlap_drop_conflicting_negatives"]
    dn_ab = clean["webserver_absent_drop_conflicting_negatives"]
    pd_ov = clean["webserver_overlap_without_conflicting_labels"]
    pd_ab = clean["webserver_absent_without_conflicting_labels"]
    md = [
        "# Native DeepKla checkpoint replay record",
        "",
        f"- Reconstructed test scores are in [{out_csv_test.name}]({out_csv_test.name}) (SHA-256 `{res['scores_csv_sha256']}`). {res['inference_scope']}",
        f"- Training scores for each original FASTA row are in [{out_csv_train.name}]({out_csv_train.name}) (SHA-256 `{res['train_scores_csv_sha256']}`).",
        f"- Discordant test label sensitivity (point estimates; all {clean['n_conflicting_windows']} contradictory windows match experimentally supported positives in Gao et al., 2020 `Table_1.XLSX`, verified in `primary_site_lineage.json`; residual pair `row_idx` {rp['row_indices_0based'][0]} [+]{'/'}{rp['row_indices_0based'][1]} [-] scores `{rp['webserver_score_rounded_6dec']}`): primary labels give residual AUROC **{ws_unseen['auroc']:.4f}** (`n={ws_unseen['n']}`, `{ws_unseen['confusion']['tp']}/{ws_unseen['n_pos']}` detected); removing only the {clean['n_conflicting_negative_rows']} conflicting negative rows gives overlap AUROC **{dn_ov['auroc']:.4f}** (`n={dn_ov['n']}`) and residual AUROC **{dn_ab['auroc']:.4f}** (`n={dn_ab['n']}`, `{dn_ab['positives_detected_at_gt_0.5']}/{dn_ab['n_pos']}` detected); pair-dropping both rows of each discordant window gives overlap AUROC **{pd_ov['auroc']:.4f}** (`n={pd_ov['n']}`) and residual AUROC **{pd_ab['auroc']:.4f}** (`n={pd_ab['n']}`, `{pd_ab['confusion']['tp']}/{pd_ab['n_pos']}` detected, after removing the experimentally supported missed positive at `row_idx` {rp['row_indices_0based'][0]}).",
        f"- The released server checkpoint gives AUROC **{test_metrics['auroc']:.6f}**. Formatting probabilities as two-decimal percentages gives AUROC **{displayed_auroc:.7f}** and average precision **{displayed_ap:.7f}**. Those values and the six threshold metrics reproduce the DeepKla row in PCBert-Kla Table 2 to four decimals. The original iMeta Figure 2D AUROC of 0.9722 remains unattributed.",
        f"- Splitter-version membership differs because of `StratifiedKFold` shuffling changes across `scikit-learn` versions: fold 4 shares only {fold_check['validation_overlap_rows']}/{fold_check['modern_validation_rows']} validation rows between `scikit-learn` {fold_check['modern_sklearn_version']} and `0.20.4` (singleton-negative counts in [{out_json.name}]({out_json.name})). Separately, fold 4 matters in the archived web-server script (`code.rar` `SEL_CNN_BiGRU_Attention.py`) because `model.save(model_save)` at `L335` (with `model_save = '51bp_rusuan_test.h5'` at `L283`) runs inside each fold and overwrites the same path, whereas the pinned GitHub script (`61d0a9e65895`) has only commented `#model.save_weights(model_save,overwrite=True)` at `L334` and no active save call; in both scripts, `model.fit` (`L332`) uses `EarlyStopping(monitor='val_loss', ...)` (`L326–L329`) as its sole callback. Neither script check establishes the historical invocation that produced either distributed `.h5` file.",
        "",
        "| Checkpoint | Stratum | n (pos/neg) | AUROC | Strat Boot 95% CI | HM SE | AUPRC | ACC | Sn/Rec | Sp | MCC |",
        "| --- | --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for ck_key, ck_label in [
        ("webserver_51bp_rusuan_test_h5", "WebServer `51bp_rusuan_test.h5`"),
        ("github_51bp_rusuan_h5", "GitHub `51bp_rusuan.h5`"),
    ]:
        ck = res["checkpoints"][ck_key]
        for sk, sl in [
            ("train_3487", "Train (`3487`)"),
            ("test_all_354", "Test ALL (`354`)"),
            ("test_overlap_255", "Test OVERLAP (`255`)"),
            ("test_unseen_99", "Test WITHOUT EXACT WINDOW MATCH (`99`, `7p/92n`)"),
        ]:
            m = ck[sk]
            ci = m["strat_boot_ci95"]
            md.append(
                f"| {ck_label} | {sl} | {m['n']} ({m['n_pos']}/{m['n_neg']}) | **{m['auroc']:.6f}** | "
                f"`[{ci[0]:.4f}, {ci[1]:.4f}]` | `±{m['hanley_mcneil_se']:.4f}` | {m['auprc']:.4f} | "
                f"{m['acc']:.4f} | {m['sn_rec']:.4f} | {m['sp']:.4f} | {m['mcc']:.4f} |"
            )
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}, {out_md}, {out_csv_test}, and {out_csv_train}", flush=True)


if __name__ == "__main__":
    main()
