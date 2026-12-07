#!/usr/bin/env python3
"""Reference proteome provenance audit against UniProt release 2026_04.

Maps every unique 51-residue window in upTrain.fa and fungiForTest.fa against:
  - Rice (Oryza sativa subsp. japonica): UP000059680 (48,896 proteins)
  - Botrytis cinerea (strain B05.10):   UP000001798 (13,036 proteins)

Separates exact 51-aa substring matches, multi-protein ambiguity, terminal-span
exact matches, near-exact internal matches (<= 5 mismatches), and unmatched windows.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_window_fasta(path: Path) -> List[Tuple[str, int]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [(lines[i + 1], int(lines[i][1:].strip())) for i in range(0, len(lines), 2)]


def load_proteome_gz(path: Path) -> List[Tuple[str, str, str]]:
    """Return list of (accession, header, sequence)."""
    prots: List[Tuple[str, str, str]] = []
    acc = ""
    hdr = ""
    chunks: List[str] = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            if ln.startswith(">"):
                if acc:
                    prots.append((acc, hdr, "".join(chunks)))
                hdr = ln[1:]
                parts = hdr.split("|")
                acc = parts[1] if len(parts) >= 2 else hdr.split()[0]
                chunks = []
            else:
                chunks.append(ln)
    if acc:
        prots.append((acc, hdr, "".join(chunks)))
    return prots


def build_kmer_index(prots: List[Tuple[str, str, str]]) -> Dict[str, List[int]]:
    """Index every 11-mer centered on lysine 'K' (offset 5) across all reference proteins."""
    idx: Dict[str, List[int]] = defaultdict(list)
    for pi, (_, _, seq) in enumerate(prots):
        seq_len = len(seq)
        pos = seq.find("K", 5)
        while pos != -1 and pos + 6 <= seq_len:
            idx[seq[pos - 5 : pos + 6]].append(pi)
            pos = seq.find("K", pos + 1)
    return {kmer: sorted(set(pis)) for kmer, pis in idx.items()}


def match_window_in_proteome(
    win: str,
    prots: List[Tuple[str, str, str]],
    kmer_idx: Dict[str, List[int]],
) -> Dict[str, Any]:
    """Search exact 51-aa match first; fall back to terminal-span or <=5-mismatch internal hits."""
    center11 = win[20:31]
    cand_pis = kmer_idx.get(center11, [])

    exact_hits: List[Dict[str, Any]] = []
    for pi in cand_pis:
        acc, _, seq = prots[pi]
        start = seq.find(win)
        while start != -1:
            exact_hits.append({
                "acc": acc,
                "k_pos_1based": start + 26,
                "prot_len": len(seq),
            })
            start = seq.find(win, start + 1)

    if exact_hits:
        unique_accs = sorted({h["acc"] for h in exact_hits})
        return {
            "match_type": "exact_51",
            "n_hits": len(exact_hits),
            "n_proteins": len(unique_accs),
            "accessions": unique_accs[:10],
            "sample_hit": exact_hits[0],
        }

    core31 = win[10:41]
    core21 = win[15:36]
    term_hits: List[Dict[str, Any]] = []
    core_internal_hits: List[Dict[str, Any]] = []

    for pi in cand_pis:
        acc, _, seq = prots[pi]
        pos = seq.find(center11)
        while pos != -1:
            k_pos0 = pos + 5
            left_avail = min(25, k_pos0)
            right_avail = min(25, len(seq) - 1 - k_pos0)
            win_ov = win[25 - left_avail : 25 + right_avail + 1]
            seq_ov = seq[k_pos0 - left_avail : k_pos0 + right_avail + 1]
            if (left_avail < 25 or right_avail < 25) and win_ov == seq_ov and len(win_ov) >= 15:
                term_hits.append({
                    "acc": acc,
                    "k_pos_1based": k_pos0 + 1,
                    "prot_len": len(seq),
                    "overlap_len": len(win_ov),
                    "left_avail": left_avail,
                    "right_avail": right_avail,
                    "near_terminus": "N" if left_avail < 25 else "C",
                })
            elif len(win_ov) == 51:
                mismatches = sum(1 for a, b in zip(win_ov, seq_ov) if a != b)
                if mismatches <= 5:
                    core_internal_hits.append({
                        "acc": acc,
                        "k_pos_1based": k_pos0 + 1,
                        "prot_len": len(seq),
                        "mismatches_in_51": mismatches,
                        "core31_exact": core31 in seq,
                        "core21_exact": core21 in seq,
                    })
            pos = seq.find(center11, pos + 1)

    if term_hits:
        term_hits.sort(key=lambda h: -h["overlap_len"])
        unique_accs = sorted({h["acc"] for h in term_hits})
        return {
            "match_type": "terminal_span_exact",
            "n_hits": len(term_hits),
            "n_proteins": len(unique_accs),
            "accessions": unique_accs[:10],
            "sample_hit": term_hits[0],
        }

    if core_internal_hits:
        core_internal_hits.sort(key=lambda h: h["mismatches_in_51"])
        unique_accs = sorted({h["acc"] for h in core_internal_hits})
        return {
            "match_type": "near_exact_internal_le5mm",
            "n_hits": len(core_internal_hits),
            "n_proteins": len(unique_accs),
            "accessions": unique_accs[:10],
            "sample_hit": core_internal_hits[0],
        }

    return {
        "match_type": "unmatched",
        "n_hits": 0,
        "n_proteins": 0,
        "accessions": [],
        "sample_hit": None,
    }


def classify_pair(r: Dict[str, Any], b: Dict[str, Any]) -> str:
    rm, bm = r["match_type"], b["match_type"]
    if rm == "exact_51" and bm == "exact_51":
        return "dual_species_exact_51"
    if rm == "exact_51":
        return "rice_only_exact_51"
    if bm == "exact_51":
        return "botrytis_only_exact_51"
    if rm == "terminal_span_exact" and bm == "terminal_span_exact":
        return "dual_species_terminal_span"
    if rm == "terminal_span_exact":
        return "rice_only_terminal_span"
    if bm == "terminal_span_exact":
        return "botrytis_only_terminal_span"
    if rm == "near_exact_internal_le5mm" and bm == "near_exact_internal_le5mm":
        return "dual_species_near_exact_le5mm"
    if rm == "near_exact_internal_le5mm":
        return "rice_only_near_exact_le5mm"
    if bm == "near_exact_internal_le5mm":
        return "botrytis_only_near_exact_le5mm"
    return "unmatched_both"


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
        help="Output directory for window mapping CSV and JSON summary (default: replay_out).",
    )
    args = parser.parse_args()
    sources = args.data_dir
    prot_dir = sources / "proteomes"
    rice_fa = prot_dir / "UP000059680_rice.fasta.gz"
    bot_fa = prot_dir / "UP000001798_botrytis.fasta.gz"
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "proteome_provenance.json"
    out_csv = out_dir / "proteome_window_mapping.csv"

    rice_prots = load_proteome_gz(rice_fa)
    bot_prots = load_proteome_gz(bot_fa)
    rice_idx = build_kmer_index(rice_prots)
    bot_idx = build_kmer_index(bot_prots)

    train_rows = parse_window_fasta(sources / "deep_train.fa")
    test_rows = parse_window_fasta(sources / "deep_test.fa")

    train_pos_set = {s for s, y in train_rows if y == 1}
    train_neg_set = {s for s, y in train_rows if y == 0}
    train_all_set = train_pos_set | train_neg_set
    all_unique = sorted(train_all_set | {s for s, _ in test_rows})

    win_results: Dict[str, Dict[str, Any]] = {}
    for w in all_unique:
        rm = match_window_in_proteome(w, rice_prots, rice_idx)
        bm = match_window_in_proteome(w, bot_prots, bot_idx)
        win_results[w] = {
            "sequence": w,
            "classification": classify_pair(rm, bm),
            "rice": rm,
            "botrytis": bm,
            "in_train_pos": w in train_pos_set,
            "in_train_neg": w in train_neg_set,
        }

    def summarize_seqs(items: List[Tuple[str, int]]) -> Dict[str, Any]:
        cls_counts = Counter(win_results[s]["classification"] for s, _ in items)
        return {
            "n_rows": len(items),
            "n_unique": len({s for s, _ in items}),
            "classification_counts": dict(cls_counts),
            "exact_51_rice": sum(1 for s, _ in items if win_results[s]["rice"]["match_type"] == "exact_51"),
            "exact_51_botrytis": sum(1 for s, _ in items if win_results[s]["botrytis"]["match_type"] == "exact_51"),
            "exact_51_dual_species": sum(1 for s, _ in items if win_results[s]["classification"] == "dual_species_exact_51"),
            "any_hit_rice": sum(1 for s, _ in items if win_results[s]["rice"]["match_type"] != "unmatched"),
            "any_hit_botrytis": sum(1 for s, _ in items if win_results[s]["botrytis"]["match_type"] != "unmatched"),
            "multi_protein_ambiguous_rice": sum(1 for s, _ in items if win_results[s]["rice"]["n_proteins"] > 1),
            "multi_protein_ambiguous_botrytis": sum(1 for s, _ in items if win_results[s]["botrytis"]["n_proteins"] > 1),
        }

    train_pos_uniq = sorted([(s, 1) for s in train_pos_set])
    train_neg_uniq = sorted([(s, 0) for s in train_neg_set])
    test_pos_all = [(s, y) for s, y in test_rows if y == 1]
    test_neg_all = [(s, y) for s, y in test_rows if y == 0]
    test_pos_ov = [(s, y) for s, y in test_pos_all if s in train_all_set]
    test_pos_unseen = [(s, y) for s, y in test_pos_all if s not in train_all_set]
    test_neg_ov = [(s, y) for s, y in test_neg_all if s in train_all_set]
    test_neg_unseen = [(s, y) for s, y in test_neg_all if s not in train_all_set]

    cohorts = {
        "train_pos_unique_172": summarize_seqs(train_pos_uniq),
        "train_neg_unique_1667": summarize_seqs(train_neg_uniq),
        "test_all_354": summarize_seqs(test_rows),
        "test_pos_all_177": summarize_seqs(test_pos_all),
        "test_pos_overlap_170": summarize_seqs(test_pos_ov),
        "test_pos_unseen_7": summarize_seqs(test_pos_unseen),
        "test_neg_all_177": summarize_seqs(test_neg_all),
        "test_neg_overlap_85": summarize_seqs(test_neg_ov),
        "test_neg_unseen_92": summarize_seqs(test_neg_unseen),
    }

    unseen7_details = [
        {"test_row_idx": i, **win_results[s]}
        for i, (s, y) in enumerate(test_rows)
        if y == 1 and s not in train_all_set
    ]
    unmatched_test = [
        {"test_row_idx": i, "label": y, "in_train": s in train_all_set, **win_results[s]}
        for i, (s, y) in enumerate(test_rows)
        if win_results[s]["classification"] == "unmatched_both"
    ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "sequence", "in_train_pos", "in_train_neg", "in_test_pos", "in_test_neg",
            "classification",
            "rice_match_type", "rice_n_proteins", "rice_sample_acc", "rice_sample_k_pos",
            "botrytis_match_type", "botrytis_n_proteins", "botrytis_sample_acc", "botrytis_sample_k_pos",
        ])
        test_pos_set = {s for s, _ in test_pos_all}
        test_neg_set = {s for s, _ in test_neg_all}
        for seq in all_unique:
            r = win_results[seq]
            rh = r["rice"]["sample_hit"] or {}
            bh = r["botrytis"]["sample_hit"] or {}
            w.writerow([
                seq, int(r["in_train_pos"]), int(r["in_train_neg"]),
                int(seq in test_pos_set), int(seq in test_neg_set),
                r["classification"],
                r["rice"]["match_type"], r["rice"]["n_proteins"], rh.get("acc", ""), rh.get("k_pos_1based", ""),
                r["botrytis"]["match_type"], r["botrytis"]["n_proteins"], bh.get("acc", ""), bh.get("k_pos_1based", ""),
            ])

    out = {
        "schema": "deepkla_audit_proteome_provenance_v1",
        "uniprot_release": "2026_04 (04-November-2026)",
        "proteomes": {
            "rice": {
                "proteome_id": "UP000059680",
                "organism": "Oryza sativa subsp. japonica (Rice)",
                "file": "data/raw/proteomes/UP000059680_rice.fasta.gz",
                "sha256": sha256_file(rice_fa),
                "n_proteins": len(rice_prots),
                "url": "https://rest.uniprot.org/uniprotkb/stream?query=proteome:UP000059680&format=fasta&compressed=true",
            },
            "botrytis": {
                "proteome_id": "UP000001798",
                "organism": "Botrytis cinerea (strain B05.10)",
                "file": "data/raw/proteomes/UP000001798_botrytis.fasta.gz",
                "sha256": sha256_file(bot_fa),
                "n_proteins": len(bot_prots),
                "url": "https://rest.uniprot.org/uniprotkb/stream?query=proteome:UP000001798&format=fasta&compressed=true",
            },
        },
        "window_mapping_csv": out_csv.name,
        "window_mapping_csv_sha256": sha256_file(out_csv),
        "cohorts": cohorts,
        "unseen_7_test_positives": unseen7_details,
        "n_unmatched_test_rows": len(unmatched_test),
        "sample_unmatched_test_rows": unmatched_test[:15],
    }
    out_json.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_json} and {out_csv} ({len(all_unique)} unique windows)", flush=True)


if __name__ == "__main__":
    main()
