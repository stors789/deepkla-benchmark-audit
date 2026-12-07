#!/usr/bin/env python3
"""Check window- and protein-interval overlap on UP000001798 and server score formatting."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

REPO_ROOT = Path(__file__).resolve().parents[1]


def fasta_rows(path: Path) -> list[tuple[str, int]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [(lines[i + 1], int(lines[i][1:])) for i in range(0, len(lines), 2)]


def reference_proteins(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        accession = None
        parts: list[str] = []
        for line in stream:
            if line.startswith(">"):
                if accession is not None:
                    yield accession, "".join(parts)
                accession = line[1:].split()[0]
                parts = []
            else:
                parts.append(line.strip())
        if accession is not None:
            yield accession, "".join(parts)


def center_matches(sequence: str, known: set[str]):
    center = sequence.find("K", 25)
    while 0 <= center < len(sequence) - 25:
        window = sequence[center - 25 : center + 26]
        if window in known:
            yield window, center
        center = sequence.find("K", center + 1)


def score_metrics(scored: list[tuple[int, float]]) -> dict[str, float]:
    positives = [value for label, value in scored if label == 1]
    negatives = [value for label, value in scored if label == 0]
    auc = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    groups = Counter((score, label) for label, score in scored)
    tp = fp = 0
    precision_sum = 0.0
    for score in sorted({score for score, _ in groups}, reverse=True):
        group_pos = groups[score, 1]
        tp += group_pos
        fp += groups[score, 0]
        precision_sum += group_pos * tp / (tp + fp)
    return {
        "auroc": auc / (len(positives) * len(negatives)),
        "average_precision": precision_sum / len(positives),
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
        "--scores-csv",
        type=Path,
        default=REPO_ROOT / "results/deepkla_native_test_scores_both_checkpoints.csv",
        help="Per-window test score CSV from audit_native_checkpoints.py.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "replay_out/protein_interval_overlap.json",
        help="Output JSON path (default: replay_out/protein_interval_overlap.json).",
    )
    args = parser.parse_args()
    sources = args.data_dir

    train = fasta_rows(sources / "deep_train.fa")
    test = fasta_rows(sources / "deep_test.fa")
    train_windows = {seq for seq, _ in train}
    test_windows = {seq for seq, _ in test}
    train_positive = {seq for seq, label in train if label == 1}
    test_positive = {seq for seq, label in test if label == 1}
    absent = [(seq, label) for seq, label in test if seq not in train_windows]
    absent_windows = {seq for seq, _ in absent}
    union = train_windows | absent_windows
    assert all(len(seq) == 51 and seq[25] == "K" for seq in union)

    sites = set()
    protein_shared = set()
    overlapping = set()
    placement_counts: Counter = Counter()
    overlapping_placements: Counter = Counter()
    nearest_center_gaps: list[int] = []
    reference_ids: dict[str, set[str]] = defaultdict(set)
    shared_lengths: dict[str, list[int]] = defaultdict(list)
    protein_train = set()
    protein_test = set()
    protein_train_positive = set()
    protein_test_positive = set()

    for accession, protein in reference_proteins(sources / "proteomes/UP000001798_botrytis.fasta.gz"):
        matches = list(center_matches(protein, union))
        train_centers = [i for window, i in matches if window in train_windows]
        if train_centers:
            protein_train.add(accession)
        if any(window in test_windows for window, _ in matches):
            protein_test.add(accession)
        if any(window in train_positive for window, _ in matches):
            protein_train_positive.add(accession)
        if any(window in test_positive for window, _ in matches):
            protein_test_positive.add(accession)
        for window, center in matches:
            if window in absent_windows:
                sites.add(window)
                reference_ids[window].add(accession)
                placement_counts[window] += 1
                if train_centers:
                    protein_shared.add(window)
                    gap = min(abs(center - i) for i in train_centers)
                    nearest_center_gaps.append(gap)
                    if gap <= 50:
                        overlapping.add(window)
                        overlapping_placements[window] += 1
                        shared_lengths[window].append(51 - gap)

    with args.scores_csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(row["sequence"], int(row["true_label"])) for row in rows] == test
    raw = [(int(row["true_label"]), float(row["webserver_51bp_rusuan_test_score"])) for row in rows]
    displayed = [(label, float("%.2f" % (score * 100))) for label, score in raw]
    counts = Counter(label for _, label in absent)
    overlap_counts = Counter(label for seq, label in absent if seq in overlapping)
    label_ranges = {}
    for name, label in (("positive", 1), ("negative", 0)):
        windows = [seq for seq, current in absent if current == label]
        lengths = [length for seq in windows for length in shared_lengths[seq]]
        label_ranges[name] = {
            "rows_with_unique_reference_protein": sum(len(reference_ids[seq]) == 1 for seq in windows),
            "rows_overlapping_at_every_placement": sum(
                placement_counts[seq] > 0 and overlapping_placements[seq] == placement_counts[seq]
                for seq in windows
            ),
            "shared_residue_min": min(lengths, default=None),
            "shared_residue_median": median(lengths) if lengths else None,
            "shared_residue_max": max(lengths, default=None),
        }

    result = {
        "schema": "deepkla_audit_protein_interval_overlap_v1",
        "reference": "UniProt UP000001798 pinned proteome (release 2026_04)",
        "reference_protein_counts": {
            "training": len(protein_train),
            "test": len(protein_test),
            "test_also_in_training": len(protein_test & protein_train),
            "training_positive": len(protein_train_positive),
            "test_positive": len(protein_test_positive),
            "test_positive_also_in_training_positive": len(protein_test_positive & protein_train_positive),
            "residual_test": len(set().union(*reference_ids.values())),
        },
        "absent_window_counts": {"positive": counts[1], "negative": counts[0]},
        "absent_window_rows_with_reference_match": sum(seq in sites for seq, _ in absent),
        "absent_window_rows_sharing_reference_protein": sum(seq in protein_shared for seq, _ in absent),
        "absent_window_rows_with_overlapping_interval": {
            "positive": overlap_counts[1],
            "negative": overlap_counts[0],
        },
        "reference_placements_of_distinct_absent_windows": sum(placement_counts.values()),
        "overlapping_reference_placements": sum(overlapping_placements.values()),
        "absent_window_rows_overlapping_at_every_placement": sum(
            placement_counts[seq] > 0 and overlapping_placements[seq] == placement_counts[seq]
            for seq in (seq for seq, _ in absent)
        ),
        "largest_nearest_training_center_gap": max(nearest_center_gaps, default=None),
        "shared_interval_lengths_by_label": label_ranges,
        "raw_server_scores": score_metrics(raw),
        "server_displayed_percent_to_2_decimals": score_metrics(displayed),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
