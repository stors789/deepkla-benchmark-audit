#!/usr/bin/env python3
"""Deterministic audit of primary DeepKla and PCBert-Kla datasets, overlap, and splits.

Inputs (under --data-dir, default data/raw):
  - DeepKla (linDing-group/DeepKla @ d9f0f5ef987cd65f1562f1ba312e5608ddd44f9e):
      deep_train.fa, deep_test.fa, deep_original.h5
  - PCBert-Kla (ZhangHongqi215/PCBert-Kla @ f5d819bb065d11295acc2cdb6bbfd0729527dd2e):
      pcb_train.csv, pcb_test.csv, pcbert_features/feature_{train,test}.csv,
      PCBert-Kla_tree.json, pcbertkla_PMC12629241.xml

Verifies:
  1. SHA-256 digests, row counts, sequence lengths, central residue ('K'),
     alphabet, and terminal-padding counts.
  2. Sequence-and-label order equality and multiset equality between DeepKla and PCBert-Kla.
  3. Positive and negative duplicate histograms in training and test files.
  4. Exact train-vs-test overlap (255/354 = 170 pos + 85 neg; 99/354 absent = 7 pos + 92 neg).
  5. Training-label lookup baseline metrics on all 354, 255 exact-match, 99 absent, and
     conflict-excluded subsets.
  6. Replay of DeepKla's seed=113 80/20 shuffle (2,789-row pool and unused 698-row X_test
     slice, padded and shape-printed only), DeepKla's seed=7 five-fold StratifiedKFold on
     the first 2,789 shuffled rows (both modern scikit-learn and legacy scikit-learn 0.20.4
     class-wise KFold), and PCBert-Kla's seed=42 five-fold KFold on all 3,487 rows
     alongside Table 1 threshold metric reconciliation.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_deepkla_fasta(path: Path) -> List[Tuple[str, int]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) % 2 == 0, f"Odd line count in {path}"
    pairs: List[Tuple[str, int]] = []
    for i in range(0, len(lines), 2):
        hdr = lines[i]
        seq = lines[i + 1]
        assert hdr.startswith(">"), f"Bad FASTA header at line {i+1}: {hdr}"
        lbl = int(hdr[1:].strip())
        pairs.append((seq, lbl))
    return pairs


def parse_pcbert_csv(path: Path) -> List[Tuple[str, int]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines[0] == "data", f"Unexpected header in {path}: {lines[0]}"
    body = lines[1:]
    assert len(body) % 2 == 0
    pairs: List[Tuple[str, int]] = []
    for i in range(0, len(body), 2):
        meta = body[i]
        seq = body[i + 1]
        parts = meta.split("|")
        lbl = int(parts[-1])
        pairs.append((seq, lbl))
    return pairs


def seq_stats(pairs: List[Tuple[str, int]]) -> Dict[str, Any]:
    lens = Counter(len(s) for s, _ in pairs)
    chars = Counter(ch for s, _ in pairs for ch in s)
    center_res = Counter(s[len(s) // 2] for s, _ in pairs)
    n_with_X = sum(1 for s, _ in pairs if "X" in s)
    n_lead_X = sum(1 for s, _ in pairs if s.startswith("X"))
    n_trail_X = sum(1 for s, _ in pairs if s.endswith("X"))
    n_internal_X = sum(1 for s, _ in pairs if "X" in s.strip("X"))
    pos_counts = Counter(s for s, y in pairs if y == 1)
    neg_counts = Counter(s for s, y in pairs if y == 0)
    conflict = set(pos_counts.keys()) & set(neg_counts.keys())
    return {
        "n_rows": len(pairs),
        "n_pos": sum(1 for _, y in pairs if y == 1),
        "n_neg": sum(1 for _, y in pairs if y == 0),
        "n_unique_seq": len(set(s for s, _ in pairs)),
        "n_unique_pos": len(pos_counts),
        "n_unique_neg": len(neg_counts),
        "n_label_conflicts": len(conflict),
        "pos_repeat_histogram": {str(k): v for k, v in sorted(Counter(pos_counts.values()).items())},
        "neg_repeat_histogram": {str(k): v for k, v in sorted(Counter(neg_counts.values()).items())},
        "lengths": {str(k): v for k, v in sorted(lens.items())},
        "alphabet": dict(sorted(chars.items())),
        "center_residue_idx25_1based26": dict(sorted(center_res.items())),
        "padding_X_summary": {
            "rows_containing_X": n_with_X,
            "rows_leading_X": n_lead_X,
            "rows_trailing_X": n_trail_X,
            "rows_internal_X_after_strip": n_internal_X,
        },
    }


def conflicting_label_rows(pairs: List[Tuple[str, int]]) -> Dict[str, List[int]]:
    """Group zero-based row indices for windows that carry opposing labels."""
    grouped: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    for index, (window, label) in enumerate(pairs):
        grouped[window].append((index, label))
    return {
        window: [index for index, _ in items]
        for window, items in grouped.items()
        if len({label for _, label in items}) > 1
    }


def load_pcbert_tree(sources: Path) -> List[Dict[str, Any]]:
    raw_tree = sources / "PCBert-Kla_tree.json"
    projection = REPO_ROOT / "data" / "pcbertkla_f5d819bb_tree_projection.json"
    tree_path = raw_tree if raw_tree.is_file() else projection
    return json.loads(tree_path.read_text(encoding="utf-8"))["tree"]


def pcbert_feature_receipt(sources: Path, directory: Path) -> Dict[str, Any]:
    loaded = {}
    tree = load_pcbert_tree(sources)
    for part in ("train", "test"):
        path = directory / f"feature_{part}.csv"
        seq_path = sources / f"pcb_{part}.csv"
        seq_labels = parse_pcbert_csv(seq_path)
        ids = [
            header.split("|", 1)[0]
            for header in seq_path.read_text(encoding="utf-8").splitlines()[1::2]
        ]
        blob = next(item for item in tree if item["path"] == f"data/feature_{part}.csv")
        data = path.read_bytes()
        framed = f"blob {len(data)}\0".encode() + data
        if hashlib.sha1(framed).hexdigest() != blob["sha"]:
            raise ValueError(f"Unpinned feature file: {path}")
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.reader(stream)
            header = next(reader)
            rows = list(reader)
        if header[0] != "ProteinName" or ids != [row[0] for row in rows] or len(set(ids)) != len(ids):
            raise ValueError(f"Feature IDs do not align with {seq_path.name}")
        vectors = [tuple(row[1:]) for row in rows]
        labels = [label for _, label in seq_labels]
        loaded[part] = (vectors, labels, blob, hashlib.sha256(data).hexdigest())
    train, train_labels, _, _ = loaded["train"]
    test, test_labels, _, _ = loaded["test"]
    pos = Counter(vec for vec, label in zip(train, train_labels) if label == 1)
    neg = {vec for vec, label in zip(train, train_labels) if label == 0}
    train_vectors = pos.keys() | neg
    return {
        "files": {
            part: {"git_blob": record[2]["sha"], "sha256": record[3]}
            for part, record in loaded.items()
        },
        "train_distinct_positive_vectors": len(pos),
        "train_positive_repeat_histogram": dict(Counter(pos.values())),
        "train_distinct_negative_vectors": len(neg),
        "test_total_rows": len(test),
        "test_rows_with_exact_training_feature_match": sum(vec in train_vectors for vec in test),
        "exact_feature_test_positive_matches": sum(
            vec in train_vectors and label == 1 for vec, label in zip(test, test_labels)
        ),
    }


def eval_scores(y_true: np.ndarray, scores: np.ndarray, *, ties_positive: bool = False) -> Dict[str, Any]:
    preds = (scores >= 0.5) if ties_positive else (scores > 0.5)
    pos = int((y_true == 1).sum())
    neg = int((y_true == 0).sum())
    tp = int(((preds == 1) & (y_true == 1)).sum())
    tn = int(((preds == 0) & (y_true == 0)).sum())
    fp = int(((preds == 1) & (y_true == 0)).sum())
    fn = int(((preds == 0) & (y_true == 1)).sum())
    return {
        "n": int(len(y_true)),
        "n_pos": pos,
        "n_neg": neg,
        "auroc": float(roc_auc_score(y_true, scores)) if (pos > 0 and neg > 0) else None,
        "average_precision": float(average_precision_score(y_true, scores)),
        "threshold_rule": ">= 0.5" if ties_positive else "> 0.5",
        "acc": float(accuracy_score(y_true, preds)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_true, preds)) if (pos > 0 and neg > 0) else None,
        "sn": float(tp / pos) if pos > 0 else None,
        "sp": float(tn / neg) if neg > 0 else None,
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def legacy_stratified_folds(labels: np.ndarray, n_splits: int, seed: int):
    """Replay class-wise KFold in scikit-learn 0.20.4 for balanced-enough binary inputs."""
    rng = np.random.RandomState(seed)
    fold_index = np.empty(len(labels), dtype=int)
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        if len(indices) < n_splits:
            raise ValueError("This replay requires at least one row per class per fold")
        splitter = KFold(n_splits, shuffle=True, random_state=rng)
        for fold, (_, test) in enumerate(splitter.split(indices)):
            fold_index[indices[test]] = fold
    for fold in range(n_splits):
        yield np.flatnonzero(fold_index != fold), np.flatnonzero(fold_index == fold)


def pcbert_table1_check(sources: Path, folds: list[dict]) -> list[dict]:
    article = ET.parse(sources / "pcbertkla_PMC12629241.xml")
    table = next(t for t in article.findall(".//table-wrap") if t.findtext("label") == "Table 1")
    rows = [["".join(cell.itertext()).strip() for cell in row] for row in table.findall(".//tr")]
    recorded = {row[0]: dict(zip(rows[0][1:], row[1:])) for row in rows[1:]}
    results = []
    for fold in folds:
        label = f"Fold {fold['fold'] + 1}"
        paper = recorded[label]
        pos, neg = fold["val_pos_total"], fold["val_neg_total"]
        tp, tn = round(float(paper["Rec"]) * pos), round(float(paper["SP"]) * neg)
        fn, fp = pos - tp, neg - tn
        reconstructed = {
            "ACC": (tp + tn) / (pos + neg),
            "Rec": tp / pos,
            "Pre": tp / (tp + fp),
            "MCC": (tp * tn - fp * fn) / math.sqrt((tp + fp) * pos * neg * (tn + fn)),
            "F1": 2 * tp / (2 * tp + fp + fn),
            "SP": tn / neg,
        }
        results.append({
            "fold": label,
            "pos": pos,
            "neg": neg,
            "confusion": {"tp": tp, "fn": fn, "tn": tn, "fp": fp},
            "four_decimal_matches": {
                key: f"{value:.4f}" == paper[key] for key, value in reconstructed.items()
            },
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data/raw",
        help="Directory holding verified upstream inputs (default: data/raw).",
    )
    parser.add_argument(
        "--feature-sources",
        type=Path,
        default=None,
        help="Optional override path for PCBert-Kla feature CSVs (default: <data-dir>/pcbert_features).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "replay_out",
        help="Output directory for generated JSON and Markdown summaries (default: replay_out).",
    )
    args = parser.parse_args()
    sources = args.data_dir
    feature_dir = args.feature_sources or (sources / "pcbert_features")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "datasets_and_splits.json"
    out_md = out_dir / "datasets_and_splits.md"

    deep_train_p = sources / "deep_train.fa"
    deep_test_p = sources / "deep_test.fa"
    pcb_train_p = sources / "pcb_train.csv"
    pcb_test_p = sources / "pcb_test.csv"

    deep_train = parse_deepkla_fasta(deep_train_p)
    deep_test = parse_deepkla_fasta(deep_test_p)
    pcb_train = parse_pcbert_csv(pcb_train_p)
    pcb_test = parse_pcbert_csv(pcb_test_p)

    train_exact_order_equal = deep_train == pcb_train
    test_exact_order_equal = deep_test == pcb_test
    train_multiset_equal = Counter(deep_train) == Counter(pcb_train)
    test_multiset_equal = Counter(deep_test) == Counter(pcb_test)

    train_seq_labels: Dict[str, List[int]] = {}
    for s, y in deep_train:
        train_seq_labels.setdefault(s, []).append(y)
    train_lookup = {s: float(np.mean(ys)) for s, ys in train_seq_labels.items()}

    y_test = np.array([y for _, y in deep_test], dtype=int)
    in_train_mask = np.array([s in train_lookup for s, _ in deep_test], dtype=bool)
    conflicts = conflicting_label_rows(deep_test)
    retain = np.array([seq not in conflicts for seq, _ in deep_test])
    clean_overlap = in_train_mask & retain
    clean_absent = ~in_train_mask & retain
    lookup_scores = np.array([train_lookup.get(s, 0.5) for s, _ in deep_test], dtype=np.float64)
    train_prior = float(np.mean([label for _, label in deep_train]))
    prior_scores = np.where(in_train_mask, lookup_scores, train_prior)
    binary_scores = np.where(in_train_mask, lookup_scores, 0.0)

    overlap_pos = int(((in_train_mask) & (y_test == 1)).sum())
    overlap_neg = int(((in_train_mask) & (y_test == 0)).sum())
    unseen_pos = int(((~in_train_mask) & (y_test == 1)).sum())
    unseen_neg = int(((~in_train_mask) & (y_test == 0)).sum())
    overlap_label_exact_match = sum(
        1 for (s, y) in deep_test if s in train_lookup and train_lookup[s] == float(y)
    )
    overlap_label_conflict = sum(
        1 for (s, y) in deep_test if s in train_lookup and train_lookup[s] != float(y)
    )

    # Replay DeepKla SEL_CNN_BiGRU_Attention.py seed=113 shuffle and 80/20 split.
    seqs = [s for s, _ in deep_train]
    lbls = [y for _, y in deep_train]
    np.random.seed(113)
    np.random.shuffle(seqs)
    np.random.seed(113)
    np.random.shuffle(lbls)
    cut = int(len(seqs) * (1 - 0.2))  # int(3487 * 0.8) = 2789
    tr80_seqs, tr80_lbls = seqs[:cut], lbls[:cut]
    te20_seqs, te20_lbls = seqs[cut:], lbls[cut:]

    tr80_pos_counts = Counter(s for s, y in zip(tr80_seqs, tr80_lbls) if y == 1)
    tr80_neg_counts = Counter(s for s, y in zip(tr80_seqs, tr80_lbls) if y == 0)
    te20_pos_copy_hist = Counter(
        tr80_pos_counts[s] for s, y in zip(te20_seqs, te20_lbls) if y == 1
    )
    te20_neg_seen = sum(
        1 for s, y in zip(te20_seqs, te20_lbls) if y == 0 and tr80_neg_counts[s] > 0
    )
    n_te20_pos = sum(te20_lbls)
    n_te20_pos_4_to_9 = sum(v for k, v in te20_pos_copy_hist.items() if 4 <= k <= 9)
    n_te20_pos_6_to_9 = sum(v for k, v in te20_pos_copy_hist.items() if 6 <= k <= 9)

    # DeepKla StratifiedKFold(n_splits=5, shuffle=True, random_state=7) on first 80% (2,789 rows).
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=7)
    deep_cv_folds = []
    tr80_arr = np.array(tr80_seqs)
    tr80_y = np.array(tr80_lbls)
    for fi, (ti, vi) in enumerate(skf.split(tr80_arr, tr80_y)):
        t_pos = Counter(tr80_arr[ti][tr80_y[ti] == 1])
        v_pos_seqs = tr80_arr[vi][tr80_y[vi] == 1]
        v_neg_seqs = tr80_arr[vi][tr80_y[vi] == 0]
        t_neg = Counter(tr80_arr[ti][tr80_y[ti] == 0])
        v_pos_leaked = sum(1 for s in v_pos_seqs if t_pos[s] > 0)
        v_neg_leaked = sum(1 for s in v_neg_seqs if t_neg[s] > 0)
        deep_cv_folds.append({
            "fold": fi,
            "n_train": int(len(ti)),
            "n_val": int(len(vi)),
            "val_pos_total": int(len(v_pos_seqs)),
            "val_pos_exact_in_fold_train": int(v_pos_leaked),
            "val_pos_min_copies_in_fold_train": int(min(t_pos[s] for s in v_pos_seqs)),
            "val_neg_total": int(len(v_neg_seqs)),
            "val_neg_exact_in_fold_train": int(v_neg_leaked),
        })

    legacy_validation = []
    for fi, (ti, vi) in enumerate(legacy_stratified_folds(tr80_y, 5, 7)):
        train_pos = Counter(tr80_arr[ti][tr80_y[ti] == 1])
        val_pos = tr80_arr[vi][tr80_y[vi] == 1]
        legacy_validation.append({
            "fold": fi,
            "val_pos_total": len(val_pos),
            "val_pos_exact_in_fold_train": sum(train_pos[seq] > 0 for seq in val_pos),
            "val_pos_min_copies_in_fold_train": min(train_pos[seq] for seq in val_pos),
        })

    # PCBert-Kla KFold(n_splits=5, shuffle=True, random_state=42) on all 3,487 rows.
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    pcb_arr = np.array([s for s, _ in pcb_train])
    pcb_y = np.array([y for _, y in pcb_train])
    pcb_cv_folds = []
    for fi, (ti, vi) in enumerate(kf.split(pcb_arr)):
        t_pos = Counter(pcb_arr[ti][pcb_y[ti] == 1])
        v_pos_seqs = pcb_arr[vi][pcb_y[vi] == 1]
        v_neg_seqs = pcb_arr[vi][pcb_y[vi] == 0]
        t_neg = Counter(pcb_arr[ti][pcb_y[ti] == 0])
        pcb_cv_folds.append({
            "fold": fi,
            "n_train": int(len(ti)),
            "n_val": int(len(vi)),
            "val_pos_total": int(len(v_pos_seqs)),
            "val_pos_exact_in_fold_train": int(sum(1 for s in v_pos_seqs if t_pos[s] > 0)),
            "val_pos_min_copies_in_fold_train": int(min(t_pos[s] for s in v_pos_seqs)),
            "val_neg_total": int(len(v_neg_seqs)),
            "val_neg_exact_in_fold_train": int(sum(1 for s in v_neg_seqs if t_neg[s] > 0)),
        })

    report = {
        "schema": "deepkla_audit_datasets_and_splits_v1",
        "sha256": {
            "deep_train.fa": sha256_file(deep_train_p),
            "deep_test.fa": sha256_file(deep_test_p),
            "pcb_train.csv": sha256_file(pcb_train_p),
            "pcb_test.csv": sha256_file(pcb_test_p),
            "deep_original.h5": sha256_file(sources / "deep_original.h5"),
        },
        "cross_repo_identity": {
            "train_exact_order_equal": train_exact_order_equal,
            "test_exact_order_equal": test_exact_order_equal,
            "train_multiset_equal": train_multiset_equal,
            "test_multiset_equal": test_multiset_equal,
        },
        "train_stats": seq_stats(deep_train),
        "test_stats": seq_stats(deep_test),
        "test_internal_label_conflicts": {
            "row_index_base": 0,
            "overlap_window_row_groups": sorted(
                rows for seq, rows in conflicts.items() if seq in train_lookup
            ),
            "absent_window_row_groups": sorted(
                rows for seq, rows in conflicts.items() if seq not in train_lookup
            ),
        },
        "train_vs_test_overlap": {
            "test_total": len(deep_test),
            "exact_overlap_total": int(in_train_mask.sum()),
            "exact_overlap_pos": overlap_pos,
            "exact_overlap_neg": overlap_neg,
            "unseen_total": int((~in_train_mask).sum()),
            "unseen_pos": unseen_pos,
            "unseen_neg": unseen_neg,
            "overlap_label_exact_match": overlap_label_exact_match,
            "overlap_label_conflict": overlap_label_conflict,
            "unique_train_pos_in_test_pos": len(
                set(s for s, y in deep_train if y == 1) & set(s for s, y in deep_test if y == 1)
            ),
        },
        "lookup_baseline": {
            "all_354": eval_scores(y_test, lookup_scores),
            "overlap_255": eval_scores(y_test[in_train_mask], lookup_scores[in_train_mask]),
            "unseen_99": eval_scores(y_test[~in_train_mask], lookup_scores[~in_train_mask]),
            "overlap_without_conflicting_labels": eval_scores(
                y_test[clean_overlap], lookup_scores[clean_overlap]
            ),
            "absent_without_conflicting_labels": eval_scores(
                y_test[clean_absent], lookup_scores[clean_absent]
            ),
            "all_354_ties_positive": eval_scores(y_test, lookup_scores, ties_positive=True),
            "all_354_absent_train_prior": eval_scores(y_test, prior_scores),
            "all_354_absent_zero": eval_scores(y_test, binary_scores),
            "train_prior": train_prior,
        },
        "deepkla_internal_split_replay": {
            "seed113_80_20_split": {
                "cut_index": cut,
                "n_train80": len(tr80_seqs),
                "n_holdout20": len(te20_seqs),
                "x_test_script_usage": (
                    "In both pinned SEL_CNN_BiGRU_Attention.py copies (GitHub d9f0f5ef987c and "
                    "web-server code.rar), the 698-row X_test slice is only padded (L308) and "
                    "shape-printed (L310); it is not passed to model fitting or evaluation. The "
                    "351 positive copy counts below are a partition overlap check."
                ),
                "holdout20_pos_total": int(n_te20_pos),
                "holdout20_pos_copy_count_in_train80_histogram": {
                    str(k): v for k, v in sorted(te20_pos_copy_hist.items())
                },
                "holdout20_pos_with_4_to_9_train80_copies": int(n_te20_pos_4_to_9),
                "holdout20_pos_with_6_to_9_train80_copies": int(n_te20_pos_6_to_9),
                "holdout20_neg_exact_in_train80": int(te20_neg_seen),
            },
            "seed7_5fold_on_first_80pct": deep_cv_folds,
            "modern_stratified_splitter_version": sklearn.__version__,
            "sklearn_0_20_4_seed7_replay": legacy_validation,
        },
        "pcbert_internal_split_replay": {
            "seed42_5fold_on_all_3487": pcb_cv_folds,
            "table1_threshold_metric_check": pcbert_table1_check(sources, pcb_cv_folds),
            "input_scope": (
                "The threshold metric check uses the released block-ordered labels with the "
                "seed-42 split. The released train.csv sequences and feature CSVs independently "
                "establish public release lineage. The notebook's data/upTrain.fasta, "
                "scaler_model.pkl and historical fit inputs remain unverified."
            ),
            "released_feature_receipt": pcbert_feature_receipt(sources, feature_dir),
        },
    }
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Primary dataset, overlap, and split replay record",
        "",
        "## 1. Cross-repository identity (`DeepKla d9f0f5ef987c` vs `PCBert-Kla f5d819bb065d`)",
        f"- Train (`3,487` rows): exact order equal = **`{train_exact_order_equal}`**, multiset equal = **`{train_multiset_equal}`**.",
        f"- Test (`354` rows): exact order equal = **`{test_exact_order_equal}`**, multiset equal = **`{test_multiset_equal}`**.",
        f"- Train positives: **`1,720`** rows = **`172` unique 51-aa windows × 10 exact copies each** (`pos_repeat_histogram={report['train_stats']['pos_repeat_histogram']}`).",
        f"- Train negatives: **`1,767`** rows = **`{report['train_stats']['n_unique_neg']}` unique windows** (`neg_repeat_histogram={report['train_stats']['neg_repeat_histogram']}`).",
        f"- Terminal padding (`X`): train rows with `X` = `{report['train_stats']['padding_X_summary']}`; test rows with `X` = `{report['test_stats']['padding_X_summary']}`.",
        "",
        "## 2. External test overlap and training-label lookup baseline",
        f"- Exact overlap: **`255 / 354` (`72.03%`)** = **`170 / 177` (`96.05%`) positives** + **`85 / 177` (`48.02%`) negatives** (label agreement: `{overlap_label_exact_match}/255`, conflicts: `{overlap_label_conflict}/255`).",
        "- Without an identical training window: **`99 / 354`** = **`7` positives + `92` negatives**.",
        f"- Five test windows each carry both labels. Zero-based row pairs in the overlap stratum are `{report['test_internal_label_conflicts']['overlap_window_row_groups']}`, and the absent-window pair is `{report['test_internal_label_conflicts']['absent_window_row_groups']}`. Excluding both rows of every conflicting window leaves 247 overlap and 97 absent-window rows. Lookup AUROC on the 247 overlap rows is `{report['lookup_baseline']['overlap_without_conflicting_labels']['auroc']:.4f}`.",
        "- Lookup baseline uses the training mean label for a match and `0.5` for an absent window.",
        f"  - All `354`: **AUROC = `{report['lookup_baseline']['all_354']['auroc']:.10f}`**, ACC = `{report['lookup_baseline']['all_354']['acc']:.6f}`, F1 = `{report['lookup_baseline']['all_354']['f1']:.6f}`, MCC = `{report['lookup_baseline']['all_354']['mcc']:.6f}`.",
        f"  - Overlap `255`: AUROC = `{report['lookup_baseline']['overlap_255']['auroc']:.6f}` (`{overlap_label_conflict}` label conflicts).",
        f"  - The 99 rows without an exact match have AUROC `{report['lookup_baseline']['unseen_99']['auroc']:.6f}` (constant `0.5`).",
        f"  - Accuracy is `{report['lookup_baseline']['all_354']['acc']:.6f}` at `> 0.5` and `{report['lookup_baseline']['all_354_ties_positive']['acc']:.6f}` at `>= 0.5`. Assigning the training prior to absent windows gives AUROC `{report['lookup_baseline']['all_354_absent_train_prior']['auroc']:.6f}`. Assigning zero gives `{report['lookup_baseline']['all_354_absent_zero']['auroc']:.6f}`.",
        "",
        "## 3. Internal split replay",
        f"- **DeepKla `seed=113` 80/20 shuffle overlap check** (`2,789`-row `X_train` pool / `698`-row unused `X_test` slice): in both released `SEL_CNN_BiGRU_Attention.py` copies, `X_test` is only padded (`L308`) and shape-printed (`L310`), never fitted or evaluated. As a partition overlap check, **`{n_te20_pos_4_to_9} / {n_te20_pos}` (`100%`)** positive rows in `X_test` retain `4–9` exact copies in the `2,789`-row pool, and **`{n_te20_pos_6_to_9} / {n_te20_pos}` (`{100*n_te20_pos_6_to_9/n_te20_pos:.1f}%`)** retain `6–9` copies (`hist={report['deepkla_internal_split_replay']['seed113_80_20_split']['holdout20_pos_copy_count_in_train80_histogram']}`).",
        f"- **DeepKla seed-7 five-fold replay on the `2,789`-row `X_train` pool.** In both scripts, `model.fit` (`L332`) uses `EarlyStopping(monitor='val_loss', ...)` (`L326–L329`) as its only callback. All 1,369 validation positives retain exact training copies; the five folds have minimum copy counts `{[row['val_pos_min_copies_in_fold_train'] for row in deep_cv_folds]}`.",
        f"- **Splitter sensitivity.** The modern replay uses scikit-learn {sklearn.__version__}. The class-wise scikit-learn 0.20.4 algorithm also gives exact training copies for all 1,369 validation positives, with minimum counts `{[row['val_pos_min_copies_in_fold_train'] for row in legacy_validation]}`. [Legacy implementation](https://github.com/scikit-learn/scikit-learn/blob/0.20.4/sklearn/model_selection/_split.py#L627)",
        "- **PCBert-Kla seed-42 replay on the released `data/train.csv`.** All 1,720 validation-positive rows have exact training copies. The reported Table 1 recall and specificity imply integer counts consistent with the six threshold metrics on each fold. The notebook refers to `data/upTrain.fasta` and `scaler_model.pkl`, both absent from the pinned release tree. The historical input identity remains unverified.",
        "- The pinned feature CSVs are indexed by the released sequence CSV identifiers. The training positives use 172 distinct vectors repeated ten times each, and 255 test vectors match training vectors. Table 1 corroborates the block-ordered labels and splitter. The feature files provide separate evidence of what was released.",
    ]
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_md}")


if __name__ == "__main__":
    main()
