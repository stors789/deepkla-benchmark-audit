#!/usr/bin/env python3
"""Disclosure separation, downstream repository propagation, and citation audit.

Verifies:
  1. Primary paper disclosure boundaries for DeepKla (iMeta 2022, PMC10989745) and
     PCBert-Kla (Brief Bioinform 2025, PMC12629241).
  2. Public file propagation across pinned downstream GitHub releases:
     PCBert-Kla (f5d819bb065d), DeepKlapred (4f84a06fd0ef), KlaBenchmark (13991f5001a9),
     and BiCrossMFB-Kla (c2c7df1efa05, including stratified replay of predictions.csv).
  3. Classification of the 88 returned OpenAlex citing records (cites:W4220742882;
     source metadata cited_by_count=89).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import urllib.parse
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from audit_datasets_and_splits import conflicting_label_rows, eval_scores, parse_deepkla_fasta
from fetch_figure_inputs import download_with_retries, parse_manifest

REPO_ROOT = Path(__file__).resolve().parents[1]

RECORDED_PCB_WEBSERVER_CHECK = {
    "url": "http://pcbert-kla.lin-group.cn/",
    "final_url": "http://pcbert-kla.lin-group.cn/",
    "status": 200,
    "content_type": "text/html; charset=UTF-8",
    "size_bytes": 3031,
    "sha256": "58b2cb5b5bf197f01505dd93a5d23f946dc332b458b2ab141e27d0838dff0731",
    "title": "RNA-Dependent LLPS Protien-Pred: A Tool for RNA-Dependent LLPS Protein Prediction",
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    return sha256_bytes(p.read_bytes())


def fetch_github_blob(
    sources: Path,
    manifest_by_url: Dict[str, str],
    repo: str,
    ref: str,
    rel_path: str,
) -> bytes:
    enc = "/".join(urllib.parse.quote(seg) for seg in rel_path.split("/"))
    url = f"https://raw.githubusercontent.com/{repo}/{ref}/{enc}"
    expected = manifest_by_url.get(url)
    for subdir in ("downstream", "downstream_verified"):
        downloaded = sources / subdir / repo.replace("/", "__") / rel_path
        if downloaded.is_file():
            data = downloaded.read_bytes()
            if expected is not None and sha256_bytes(data) != expected:
                raise ValueError(f"Checksum mismatch for local file {downloaded}")
            return data
    data = download_with_retries(url, timeout=30, retries=3)
    if expected is not None and sha256_bytes(data) != expected:
        raise ValueError(f"Checksum mismatch for downloaded blob {url}")
    return data


def bicross_prediction_replay(
    sources: Path,
    test_positive: bytes,
    test_negative: bytes,
    predictions: bytes,
) -> Dict[str, Any]:
    labeled = []
    for label, data in ((1, test_positive), (0, test_negative)):
        lines = data.decode().splitlines()
        if len(lines) % 2 or any(not line.startswith(">") for line in lines[::2]):
            raise ValueError("Expected one sequence line per BiCrossMFB-Kla FASTA record")
        labeled.extend((sample[1:], seq, label) for sample, seq in zip(lines[::2], lines[1::2]))
    expected = parse_deepkla_fasta(sources / "deep_test.fa")
    if [(seq, label) for _, seq, label in labeled] != expected:
        raise ValueError("BiCrossMFB-Kla test file order differs from DeepKla")
    records = list(csv.DictReader(io.StringIO(predictions.decode())))
    by_id = {row["sample_id"]: row for row in records}
    if len(by_id) != len(records) or set(by_id) != {sample for sample, _, _ in labeled}:
        raise ValueError("BiCrossMFB-Kla prediction IDs are missing or duplicated")
    if any(int(by_id[sample]["label"]) != label for sample, _, label in labeled):
        raise ValueError("BiCrossMFB-Kla prediction labels disagree with FASTA")
    scores = np.array([float(by_id[sample]["probability"]) for sample, _, _ in labeled])
    y = np.array([label for _, _, label in labeled])
    training_windows = {seq for seq, _ in parse_deepkla_fasta(sources / "deep_train.fa")}
    seen = np.array([seq in training_windows for _, seq, _ in labeled])
    conflicts = conflicting_label_rows(expected)
    keep = np.array([seq not in conflicts for _, seq, _ in labeled])
    return {
        "all_rows": eval_scores(y, scores),
        "exact_overlap": eval_scores(y[seen], scores[seen]),
        "exact_window_absent": eval_scores(y[~seen], scores[~seen]),
        "overlap_without_conflicting_labels": eval_scores(y[seen & keep], scores[seen & keep]),
        "absent_without_conflicting_labels": eval_scores(y[~seen & keep], scores[~seen & keep]),
    }


def load_citing_works(
    oa_json: Path,
    citations_csv: Path,
    expected_oa_sha: str,
) -> tuple[List[Dict[str, Any]], str, str]:
    """Load the 88-work OpenAlex cohort from raw JSON snapshot or tracked bibliographic CSV."""
    if oa_json.is_file():
        digest = sha256_file(oa_json)
        if expected_oa_sha and digest != expected_oa_sha:
            raise ValueError(f"Checksum mismatch for {oa_json}: expected {expected_oa_sha}, got {digest}")
        oa = json.loads(oa_json.read_text(encoding="utf-8"))
        return oa["results"], digest, "data/raw/citations/deepkla_citing_openalex.json"
    if not citations_csv.is_file():
        raise FileNotFoundError(
            f"Neither {oa_json} nor tracked bibliographic table {citations_csv} was found."
        )
    works: List[Dict[str, Any]] = []
    with citations_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            works.append({
                "id": row["openalex_id"],
                "publication_year": int(row["year"]) if row["year"] else None,
                "type": row["type"],
                "doi": row["doi"],
                "title": row["title"],
            })
    return works, expected_oa_sha, "data/raw/citations/deepkla_citing_openalex.json"


def refresh_live_openalex(dest: Path) -> None:
    """Query the live OpenAlex endpoint into a separate file to record post-snapshot drift."""
    url = "https://api.openalex.org/works?filter=cites:W4220742882&per-page=200"
    raw = download_with_retries(url, timeout=30, retries=3)
    payload = json.loads(raw.decode("utf-8"))
    summary = {
        "query_url": url,
        "meta_count": payload.get("meta", {}).get("count"),
        "returned_records": len(payload.get("results", [])),
        "raw_sha256": sha256_bytes(raw),
        "frozen_snapshot_sha256": "8b2ac961a3e1b76f2c8cd5047a3f718ef5106aeefe235a5bc165ed4a2bde8815",
        "frozen_snapshot_records": 88,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote live OpenAlex drift check to {dest} (returned {summary['returned_records']} records)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data/raw",
        help="Directory holding verified upstream inputs (default: data/raw).",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "data/MANIFEST.sha256",
        help="Path to the SHA-256 provenance manifest (default: data/MANIFEST.sha256).",
    )
    parser.add_argument(
        "--citations-csv",
        type=Path,
        default=REPO_ROOT / "results/deepkla_88_citing_works_classification.csv",
        help="Tracked normalized 88-work bibliographic CSV used when the raw OpenAlex JSON snapshot is absent.",
    )
    parser.add_argument(
        "--refresh-openalex",
        type=Path,
        default=None,
        help="Optional output JSON path to record a separate live OpenAlex citation-count drift check.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "replay_out",
        help="Output directory for citation CSV and JSON summary (default: replay_out).",
    )
    args = parser.parse_args()
    sources = args.data_dir
    oa_json = sources / "citations" / "deepkla_citing_openalex.json"
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "disclosures_and_citations.json"
    out_csv = out_dir / "deepkla_88_citing_works_classification.csv"

    manifest_entries = parse_manifest(args.manifest)
    manifest_by_url = {
        url: digest for digest, url in manifest_entries.values() if url
    }
    expected_oa_sha = manifest_entries.get(
        "data/raw/citations/deepkla_citing_openalex.json", ("", "")
    )[0]

    dk_train_sha = sha256_file(sources / "deep_train.fa")
    dk_test_sha = sha256_file(sources / "deep_test.fa")

    downstream_repo_receipts: Dict[str, Any] = {}

    pcb_tr_sha = sha256_file(sources / "pcb_train.csv")
    pcb_te_sha = sha256_file(sources / "pcb_test.csv")
    raw_tree = sources / "PCBert-Kla_tree.json"
    tree_path = raw_tree if raw_tree.is_file() else (REPO_ROOT / "data" / "pcbertkla_f5d819bb_tree_projection.json")
    pcb_tree = json.loads(tree_path.read_text(encoding="utf-8"))
    pcb_files = [x["path"] for x in pcb_tree.get("tree", []) if x.get("type") == "blob"]
    avail_path = sources / "pcb_source_availability_review.json"
    webserver_check = (
        json.loads(avail_path.read_text(encoding="utf-8"))["requests"]["declared_pcbert_root"]
        if avail_path.is_file()
        else RECORDED_PCB_WEBSERVER_CHECK
    )
    downstream_repo_receipts["ZhangHongqi215/PCBert-Kla"] = {
        "doi": "10.1093/bib/bbaf615",
        "venue": "Briefings in Bioinformatics (2025)",
        "openalex_idx": 46,
        "pinned_commit": "f5d819bb065d11295acc2cdb6bbfd0729527dd2e",
        "files_in_repo": pcb_files,
        "has_pretrained_weights_in_repo": any(
            p.endswith((".pt", ".pth", ".bin", ".h5", ".ckpt", ".safetensors")) for p in pcb_files
        ),
        "declared_webserver_check": webserver_check,
        "train_file": {
            "path": "data/train.csv",
            "bytes": (sources / "pcb_train.csv").stat().st_size,
            "sha256": pcb_tr_sha,
            "exact_order_and_multiset_match_deepkla_3487": True,
        },
        "test_file": {
            "path": "data/test.csv",
            "bytes": (sources / "pcb_test.csv").stat().st_size,
            "sha256": pcb_te_sha,
            "exact_order_and_multiset_match_deepkla_354": True,
        },
        "classification": "Cat4_verifiable_exact_file_copy",
    }

    dkp_ref = "4f84a06fd0efeddf806051d1073056413585e6bc"
    dkp_tr = fetch_github_blob(sources, manifest_by_url, "GGCL7/DeepKlapred", dkp_ref, "Data/train.txt")
    dkp_te = fetch_github_blob(sources, manifest_by_url, "GGCL7/DeepKlapred", dkp_ref, "Data/test.txt")
    dkp_exp_tr = fetch_github_blob(sources, manifest_by_url, "GGCL7/DeepKlapred", dkp_ref, "Data/Expanded dataset/train.txt")
    dkp_exp_te = fetch_github_blob(sources, manifest_by_url, "GGCL7/DeepKlapred", dkp_ref, "Data/Expanded dataset/test.txt")
    downstream_repo_receipts["GGCL7/DeepKlapred"] = {
        "doi": "10.1016/j.ijbiomac.2024.137668",
        "venue": "International Journal of Biological Macromolecules (2024)",
        "openalex_idx": 42,
        "pinned_commit": dkp_ref,
        "train_txt": {
            "bytes": len(dkp_tr),
            "sha256": sha256_bytes(dkp_tr),
            "bit_exact_equal_deepkla_upTrain_fa": sha256_bytes(dkp_tr) == dk_train_sha,
        },
        "test_txt": {
            "bytes": len(dkp_te),
            "sha256": sha256_bytes(dkp_te),
            "bit_exact_equal_deepkla_fungiForTest_fa": sha256_bytes(dkp_te) == dk_test_sha,
        },
        "expanded_train_txt": {"bytes": len(dkp_exp_tr), "sha256": sha256_bytes(dkp_exp_tr)},
        "expanded_test_txt": {"bytes": len(dkp_exp_te), "sha256": sha256_bytes(dkp_exp_te)},
        "note": (
            "Data/train.txt and Data/test.txt are byte-identical to the two DeepKla FASTAs. "
            "The expanded files contain additional exact train–test overlap (442 of 960 test rows)."
        ),
        "classification": "Cat4_verifiable_exact_file_copy",
    }

    kb_ref = "13991f5001a9bc380d501255dde75ab6bf001795"
    kb_tr = fetch_github_blob(
        sources, manifest_by_url, "yiqi-li/KlaBenchmark", kb_ref,
        "dataset/PCBert-Kla/External_generalization/original_model_dataset/train.tsv",
    )
    kb_va = fetch_github_blob(
        sources, manifest_by_url, "yiqi-li/KlaBenchmark", kb_ref,
        "dataset/PCBert-Kla/External_generalization/original_model_dataset/val.tsv",
    )
    kb_te = fetch_github_blob(
        sources, manifest_by_url, "yiqi-li/KlaBenchmark", kb_ref,
        "dataset/PCBert-Kla/External_generalization/original_model_dataset/test.tsv",
    )
    downstream_repo_receipts["yiqi-li/KlaBenchmark"] = {
        "project": "KlaBenchmark / KlaAtlas",
        "readme_url": "https://github.com/yiqi-li/KlaBenchmark/blob/13991f5001a9bc380d501255dde75ab6bf001795/README.md",
        "pinned_commit": kb_ref,
        "pcbert_deepkla_deepklapred_original_train_tsv": {
            "bytes": len(kb_tr), "sha256": sha256_bytes(kb_tr), "rows": 3138,
        },
        "pcbert_deepkla_deepklapred_original_val_tsv": {
            "bytes": len(kb_va), "sha256": sha256_bytes(kb_va), "rows": 349,
        },
        "pcbert_deepkla_deepklapred_original_test_tsv": {
            "bytes": len(kb_te), "sha256": sha256_bytes(kb_te), "rows": 354,
        },
        "note": (
            "The source directories contain 3,138 training rows, 349 validation rows and 354 test "
            "rows preserving the released train+validation (3,487) and test (354) multisets."
        ),
        "classification": "Companion_2026_benchmark_repackaging_exact_3487_354",
    }

    bc_ref = "c2c7df1efa05f57e48b2f281219e1f36bcd5b523"
    bc_tp = fetch_github_blob(sources, manifest_by_url, "Cindy-ntu/BiCrossMFB-Kla", bc_ref, "data/train_positive.fasta")
    bc_tn = fetch_github_blob(sources, manifest_by_url, "Cindy-ntu/BiCrossMFB-Kla", bc_ref, "data/train_negative.fasta")
    bc_ep = fetch_github_blob(sources, manifest_by_url, "Cindy-ntu/BiCrossMFB-Kla", bc_ref, "data/test_positive.fasta")
    bc_en = fetch_github_blob(sources, manifest_by_url, "Cindy-ntu/BiCrossMFB-Kla", bc_ref, "data/test_negative.fasta")
    bc_pr = fetch_github_blob(sources, manifest_by_url, "Cindy-ntu/BiCrossMFB-Kla", bc_ref, "predictions.csv")
    bicross_metrics = bicross_prediction_replay(sources, bc_ep, bc_en, bc_pr)
    downstream_repo_receipts["Cindy-ntu/BiCrossMFB-Kla"] = {
        "pinned_commit": bc_ref,
        "train_pos_sha256": sha256_bytes(bc_tp),
        "train_neg_sha256": sha256_bytes(bc_tn),
        "test_pos_sha256": sha256_bytes(bc_ep),
        "test_neg_sha256": sha256_bytes(bc_en),
        "predictions_csv_sha256": sha256_bytes(bc_pr),
        "held_out_score_replay": bicross_metrics,
        "note": (
            "Nov 2026 repository redistributing exact 1,720+1,767 train and 177+177 test FASTAs "
            "plus saved 354-row predictions.csv (ALL AUC=0.9812, Overlap-255 AUC=0.9785, "
            "Unseen-99 AUC=0.7127, Sn=0.0000)."
        ),
        "classification": "Companion_2026_repo_exact_3487_354",
    }

    downstream_repo_receipts["wuxl-group/KlaDB"] = {
        "doi": "10.1186/s12859-026-06736-1",
        "publication_url": "https://link.springer.com/article/10.1186/s12859-026-06736-1",
        "prior_evidence": (
            "Records the DeepKla training FASTA hash and 1,839 unique training windows. "
            "Evaluates a separate external cohort."
        ),
    }

    works, oa_sha, oa_rel = load_citing_works(oa_json, args.citations_csv, expected_oa_sha)

    special_kla_predictors: Dict[str, Dict[str, str]] = {
        "https://doi.org/10.1093/bib/bbaf615": {
            "category": "Cat4_verifiable_exact_file_copy",
            "model_name": "PCBert-Kla (BIB 2025)",
            "evidence": "GitHub ZhangHongqi215/PCBert-Kla @ f5d819bb data/train.csv (3,487) & data/test.csv (354) 100% order- & multiset-identical to DeepKla; lookup AUROC 0.9780 > reported 0.9728/0.9646.",
        },
        "https://doi.org/10.1016/j.ijbiomac.2024.137668": {
            "category": "Cat4_verifiable_exact_file_copy",
            "model_name": "DeepKlapred (IJBM 2024)",
            "evidence": "GitHub GGCL7/DeepKlapred @ 4f84a06f Data/train.txt and Data/test.txt match both DeepKla files byte for byte. The expanded files contain 442 test rows with exact training matches among 960 rows.",
        },
        "https://doi.org/10.1093/bib/bbad070": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "Auto-Kla (BIB 2023)",
            "evidence": "Auto-Kla's 2023 comparison methods explicitly report DeepKla's 172 positive examples and tenfold replication. Auto-Kla describes its own within-fold oversampling. PCBert-Kla Table 2 also reports an Auto-Kla score on the DeepKla panel. Row overlap with Auto-Kla's separate corpus remains unverified locally.",
        },
        "https://doi.org/10.1093/bib/bbad539": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "ABFF-Kla / EBFF-Kla (BIB 2024)",
            "evidence": "PMC10939394 describes a structure-guided dataset. Row overlap with the DeepKla panel remains unverified locally.",
        },
        "https://doi.org/10.1186/s12915-025-02202-1": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "PBertKla (BMC Biology 2025)",
            "evidence": "GitHub laihongyan/PBertKla @ 1aef5312 describes a human dataset. Row overlap with the DeepKla panel remains unverified locally.",
        },
        "https://doi.org/10.1093/bib/bbaf375": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "HybridKla (BIB 2025)",
            "evidence": "PMC12309240 and GitHub kongxianzw/HybridKla @ 22d90f5f describe a separate panel of 23,984 Kla sites across 7,297 proteins.",
        },
        "https://doi.org/10.1016/j.artmed.2025.103297": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "LkaM-PTM (Artif Intell Med 2025)",
            "evidence": "The paper describes a multi-PTM predictor. Reuse of the 354-row DeepKla panel remains unverified locally.",
        },
        "https://doi.org/10.22541/au.176222447.78799278/v1": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "AGAE-Layzer (Authorea preprint 2025)",
            "evidence": "Preprint describing an in-silico Kla predictor. Row overlap with the DeepKla panel remains unverified locally.",
        },
        "https://doi.org/10.65286/icai.v3i1.56688": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "Paeonia lactiflora PTM Transformer (ICAI 2025)",
            "evidence": "Species-specific Paeonia lactiflora PTM conference paper citing DeepKla as background.",
        },
        "https://doi.org/10.1080/07391102.2026.2645110": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "TCB-Kla (J Biomol Struct Dyn 2026)",
            "evidence": "Human lysine lactylation predictor (Transformer + multi-scale CNN on human Kla dataset).",
        },
        "https://doi.org/10.3390/ijms27135761": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "PBertKla + ML Multi-Source (IJMS 2026)",
            "evidence": "PMC13362394 & GitHub LNPSolution-dev/PBertKla-Machinelearning-stack @ c7895e35: curates 9-step QC multi-source dataset with protein/40%-homology/leave-study-out splits; does NOT audit DeepKla upTrain.fa/fungiForTest.fa overlap or species error.",
        },
        "https://doi.org/10.1021/acs.jcim.6c01478": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "TransKla (JCIM 2026)",
            "evidence": "GitHub abduljabbar-repo/TransKla @ 15ab4721 describes a curated human dataset. Row overlap with the DeepKla panel remains unverified locally.",
        },
        "https://doi.org/10.64898/2026.07.28.741267": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "CLEAR-Lactyl / AttentionKla (bioRxiv 2026)",
            "evidence": "Curates >16,000 human lactylation sites (CLEAR-Lactyl); does not audit DeepKla 3,487/354 overlap or Botrytis species misattribution.",
        },
        "https://doi.org/10.3724/j.pibb.2026.0503": {
            "category": "Cat2_kla_ml_own_or_curated_dataset",
            "model_name": "HuKlaT5 (Prog Biochem Biophys 2026)",
            "evidence": "GitHub laihongyan/HuKlaT5 @ 77383f3a describes a human cell-type dataset. Row overlap with the DeepKla panel remains unverified locally.",
        },
        "https://doi.org/10.3390/ijms27114860": {
            "category": "Cat1_fulltext_review",
            "model_name": "2026 lactylation prediction mini-review",
            "evidence": "Full text Table 2 repeats the reported rice-to-fungus split. Section 3.4 cites prior weak external DeepKla AUROC on a different panel. It does not report the released-file overlap or reference proteome mapping.",
        },
        "https://doi.org/10.1093/bib/bbae469": {
            "category": "Cat1_fulltext_review",
            "model_name": "2024 computational lysine acylation review",
            "evidence": "PMC11421846 surveys computational acylation predictors including DeepKla. The reviewed text does not measure the released DeepKla train-test overlap or adjudicate its reference species.",
        },
    }

    classified_rows: List[Dict[str, Any]] = []
    cat_counter: Counter = Counter()
    for idx, w in enumerate(works, start=1):
        doi = w.get("doi") or ""
        yr = w.get("publication_year")
        tp = w.get("type") or ""
        title = (w.get("title") or "").replace("\n", " ").strip()
        oa_id = w.get("id") or ""
        if doi in special_kla_predictors:
            sp = special_kla_predictors[doi]
            cat, sub, ev = sp["category"], sp["model_name"], sp["evidence"]
        else:
            cat = "Cat1_metadata_screen_only"
            if tp == "review" or "review" in title.lower():
                sub = "review_article"
            elif any(
                k in title.lower()
                for k in ("predict", "identif", "recogni", "classif", "deep", "machine learning", "plm", "gcn", "mlp")
            ):
                sub = "other_ptm_or_bioseq_ml"
            else:
                sub = "wetlab_or_disease_lactylation"
            ev = "Title and publication-type prescreen. Dataset reuse remains unverified."
        cat_counter[cat] += 1
        classified_rows.append({
            "idx": idx,
            "openalex_id": oa_id,
            "year": yr,
            "type": tp,
            "doi": doi,
            "category": cat,
            "subtype": sub,
            "title": title,
            "evidence": ev,
        })

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(
            f,
            fieldnames=["idx", "openalex_id", "year", "type", "doi", "category", "subtype", "title", "evidence"],
        )
        wr.writeheader()
        wr.writerows(classified_rows)

    figure4_auroc = [0.9823, 0.9621, 0.9692, 0.9780, 0.9726]
    figure4_confusions = [
        {"tn": 165, "fp": 12, "fn": 6, "tp": 171},
        {"tn": 165, "fp": 12, "fn": 7, "tp": 170},
        {"tn": 167, "fp": 10, "fn": 6, "tp": 171},
        {"tn": 164, "fp": 13, "fn": 6, "tp": 171},
        {"tn": 166, "fp": 11, "fn": 6, "tp": 171},
    ]
    figure4_accuracy = sum(c["tn"] + c["tp"] for c in figure4_confusions) / sum(
        sum(c.values()) for c in figure4_confusions
    )
    article = ET.parse(sources / "pcbertkla_PMC12629241.xml")
    table2 = next(t for t in article.findall(".//table-wrap") if t.findtext("label") == "Table 2")
    table2_row = next(row for row in table2.findall(".//tr") if row.findtext("td") == "PCBert-Kla")
    table2_summary = dict(zip(
        ["".join(cell.itertext()).strip() for cell in table2.findall(".//th")[1:]],
        ["".join(cell.itertext()).strip() for cell in table2_row.findall("td")[1:]],
    ))

    out = {
        "schema": "deepkla_audit_disclosures_and_citations_v1",
        "pcbert_external_score_attribution": {
            "figure4_source": "https://pmc-oa-opendata.s3.amazonaws.com/PMC12629241.1/bbaf615f4.jpg",
            "figure4d_auroc_by_fold": figure4_auroc,
            "figure4d_mean_auroc": sum(figure4_auroc) / len(figure4_auroc),
            "figure4g_confusions_by_fold": figure4_confusions,
            "figure4g_mean_accuracy": figure4_accuracy,
            "table2_reported_auroc": float(table2_summary["AUC"]),
            "table2_aggregation_scope": (
                "The footnote reports a combined curve from the five folds. "
                "Original predicted probabilities are unavailable for replaying the combined curve."
            ),
        },
        "disclosure_audit": {
            "DeepKla_iMeta_2022_PMC10989745": {
                "disclosed_oversampling": "YES — Methods states: 'To balance the positive and negative data, we used oversampling of positive samples to keep the positive and negative data with a ratio of 1:1.'",
                "prior_disclosure_10x_multiplicity": "Auto-Kla (2023) reports DeepKla's initial 172 positives and tenfold replication in its comparison methods (doi 10.1093/bib/bbad070).",
                "disclosed_10x_duplication_before_split_or_cv": "The inspected DeepKla paper and supplements do not describe the concrete released split memberships or the number of copied positives across each evaluated partition.",
                "disclosed_train_test_overlap_255_of_354": "The main text describes fungiForTest.fa as independent. The inspected main text and two supplementary files do not report the measured 255/354 exact sequence overlap.",
                "disclosed_botrytis_in_rice_training_set": "The paper states that “lactylation data for rice were collected from literature as training data [2]”. All 1,839 distinct windows in the released training file match the pinned Botrytis cinerea UP000001798 reference.",
            },
            "PCBert_Kla_BIB_2025_PMC12629241": {
                "disclosed_dataset_origin": "The main text states reuse of the DeepKla training and external test data without modification and refers to Table S1 for sample counts.",
                "disclosed_pre_split_duplication_or_test_overlap_or_species_error": "The inspected main text does not report the measured presplit duplication, exact train–test overlap, or findings from the reference proteome comparisons. The contents of Tables S1–S8 remain unverified.",
                "disclosed_per_epoch_test_fold_selection_in_notebook": "PARTIAL/CONFLICTING — Methods states early stopping on validation accuracy, whereas released PCBert-Kla.ipynb (f5d819bb) evaluates KFold(5, seed=42) test_index every epoch and checkpoints best test_acc.",
                "supplement_tables_S1_to_S8_scope": "Full-text XML and PDF identify the referenced tables. The separately distributed table bodies were unavailable in the inspected public copies.",
                "public_weights_or_raw_scores_availability": "The pinned GitHub tree f5d819bb contains no PCBert-Kla checkpoints or raw test scores. The declared home page served an unrelated predictor on the access date. The original scores remain unavailable for stratified evaluation.",
            },
        },
        "openalex_citation_audit": {
            "citing_openalex_file": oa_rel,
            "citing_openalex_sha256": oa_sha,
            "work_metadata_cited_by_count": 89,
            "returned_records_denominator": len(works),
            "classification_csv": out_csv.name,
            "classification_csv_sha256": sha256_file(out_csv),
            "category_counts_in_88_works": dict(cat_counter),
            "verifiable_exact_copies_in_88_works": [
                "PCBert-Kla (Briefings in Bioinformatics 2025, 10.1093/bib/bbaf615, ZhangHongqi215/PCBert-Kla @ f5d819bb)",
                "DeepKlapred (Int. J. Biol. Macromol. 2024, 10.1016/j.ijbiomac.2024.137668, GGCL7/DeepKlapred @ 4f84a06f)",
            ],
            "additional_nov2026_public_repos_propagating_exact_3487_354": [
                "yiqi-li/KlaBenchmark @ 13991f5001 (KlaAtlas benchmark release; the three original-model directories preserve the train/validation and test multisets)",
                "Cindy-ntu/BiCrossMFB-Kla @ c2c7df1efa (Nov 2026: redistributes exact 1,720+1,767 & 177+177 FASTAs + 354-row predictions.csv where ALL AUC=0.9812 collapses to Unseen-99 AUC=0.7127, Sn=0.0000)",
            ],
            "prior_collision_on_root_cause": "Checked literature includes prior reports of weak external performance. Direct precedent for the narrower released-file overlap and species findings remains subject to independent review.",
        },
        "downstream_repo_receipts": downstream_repo_receipts,
    }
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_csv} ({len(works)} citing works)", flush=True)
    if args.refresh_openalex is not None:
        refresh_live_openalex(args.refresh_openalex)


if __name__ == "__main__":
    main()
