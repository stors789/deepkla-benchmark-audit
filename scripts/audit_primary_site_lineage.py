#!/usr/bin/env python3
"""Reconcile released DeepKla benchmark windows with published proteomics site tables."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from openpyxl import load_workbook

from audit_protein_interval_overlap import fasta_rows

REPO_ROOT = Path(__file__).resolve().parents[1]
GAO = "gao2020_table1.xlsx"
RICE = "jf1c00760_si_001.xlsx"


def load_reference(path: Path):
    proteins: dict[str, str] = {}
    genes: dict[str, list[str]] = defaultdict(list)
    accession = None
    parts: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith(">"):
                if accession:
                    proteins[accession] = "".join(parts)
                accession = line.split("|")[1]
                parts = []
                gene = re.search(r"\bGN=(\S+)", line)
                if gene:
                    genes[gene.group(1).casefold()].append(accession)
            else:
                parts.append(line.strip())
    if accession:
        proteins[accession] = "".join(parts)
    return proteins, genes


MAPPING_MODE_RANK = {
    "direct_accession": 0,
    "uniprot_secondary_accession": 1,
    "unique_reference_gene": 2,
}


def get_sites(path: Path, sheet: str, header_rows: int):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        table = book[sheet]
        rows = table.iter_rows(min_row=header_rows + 1, max_col=5, values_only=True)
        return [
            (row_num, str(ac), int(pos), "" if gene is None else str(gene))
            for row_num, (ac, pos, aa, _, gene) in enumerate(rows, start=header_rows + 1)
            if ac and aa == "K"
        ]
    finally:
        book.close()


def resolve_windows(rows, proteins, genes, aliases, *, allow_gene_match: bool = False):
    records = []
    methods: Counter = Counter()
    for row_num, ac, position, gene in rows:
        if ac in proteins:
            resolved, method = ac, "direct_accession"
        elif ac in aliases:
            resolved, method = aliases[ac], "uniprot_secondary_accession"
        elif allow_gene_match and len(genes[gene.casefold()]) == 1:
            (resolved,) = genes[gene.casefold()]
            method = "unique_reference_gene"
        else:
            continue
        protein = proteins[resolved]
        center = position - 1
        if 25 <= center < len(protein) - 25 and protein[center] == "K":
            window = protein[center - 25 : center + 26]
            records.append((window, row_num, ac, gene, resolved, position, method))
            methods[method] += 1
    return records, methods


def write_training_positive_lineage_tsv(
    out_path: Path,
    train_pos_counts: Counter,
    test_pos_set: set[str],
    test_neg_set: set[str],
    fungal_records: list[tuple[str, int, str, str, str, int, str]],
    fungus_proteins: dict[str, str],
) -> None:
    """Write deterministic 172-row lineage table for unique released training-positive windows.

    If multiple Gao worksheet rows ever resolve to the same 51-aa window, rows are kept as
    intact tuples and sorted deterministically by (mapping_mode_rank, gao_table1_row_1based,
    source_accession, resolved_uniprot_accession, lysine_pos_1based) so fields are never
    cross-paired; gao_matching_row_count records the total candidate count (1 for all 172).
    """
    by_window: dict[str, list[tuple[str, int, str, str, str, int, str]]] = defaultdict(list)
    for rec in fungal_records:
        by_window[rec[0]].append(rec)

    table_rows = []
    for window, copy_count in train_pos_counts.items():
        candidates = sorted(
            by_window[window],
            key=lambda r: (MAPPING_MODE_RANK[r[6]], r[1], r[2], r[4], r[5]),
        )
        if not candidates:
            raise ValueError(f"Training-positive window absent from recovered Gao rows: {window}")
        _, row_num, src_acc, src_gene, res_acc, lys_pos, mode = candidates[0]
        assert mode in MAPPING_MODE_RANK
        c0 = lys_pos - 1
        assert fungus_proteins[res_acc][c0 - 25 : c0 + 26] == window
        in_tp = int(window in test_pos_set)
        in_tn = int(window in test_neg_set)
        table_rows.append({
            "window_51aa": window,
            "train_copy_count": copy_count,
            "gao_table1_row_1based": row_num,
            "source_accession": src_acc,
            "source_gene_name": src_gene,
            "resolved_uniprot_accession": res_acc,
            "lysine_pos_1based": lys_pos,
            "mapping_mode": mode,
            "gao_matching_row_count": len(candidates),
            "in_fungiForTest_fa": int(bool(in_tp or in_tn)),
            "in_test_positive": in_tp,
            "in_test_negative": in_tn,
        })

    table_rows.sort(key=lambda r: (int(r["gao_table1_row_1based"]), str(r["window_51aa"])))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "window_51aa",
        "train_copy_count",
        "gao_table1_row_1based",
        "source_accession",
        "source_gene_name",
        "resolved_uniprot_accession",
        "lysine_pos_1based",
        "mapping_mode",
        "gao_matching_row_count",
        "in_fungiForTest_fa",
        "in_test_positive",
        "in_test_negative",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(table_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPO_ROOT / "data/raw",
        help="Directory holding verified upstream inputs (default: data/raw).",
    )
    parser.add_argument(
        "--site-sources",
        type=Path,
        default=None,
        help="Optional override directory for site XLSX and UniProt alias JSON files.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "replay_out/primary_site_lineage.json",
        help="Output JSON path (default: replay_out/primary_site_lineage.json).",
    )
    parser.add_argument(
        "--lineage-tsv",
        type=Path,
        default=None,
        help="Output TSV path for the 172 unique training-positive windows (default: <out dir>/training_positive_site_lineage_172.tsv).",
    )
    args = parser.parse_args()
    sources = args.data_dir
    site_dir = args.site_sources or (sources / "primary_site_lineage")

    gao = site_dir / GAO
    rice = site_dir / RICE
    aliases = {}
    input_files = [gao, rice]
    for retired in ("A0A384J5P0", "A0A384JSE7"):
        file = site_dir / f"uniprot_{retired}.json"
        evidence = json.loads(file.read_text(encoding="utf-8"))
        assert retired in evidence["secondaryAccessions"]
        aliases[retired] = evidence["primaryAccession"]
        input_files.append(file)

    training = fasta_rows(sources / "deep_train.fa")
    testing = fasta_rows(sources / "deep_test.fa")
    train_pos_counts = Counter(seq for seq, label in training if label == 1)
    train_pos = set(train_pos_counts)
    test_pos = [seq for seq, label in testing if label == 1]
    test_neg_set = {seq for seq, label in testing if label == 0}
    conflicting = set(test_pos) & test_neg_set
    fungus_proteins, fungus_genes = load_reference(sources / "proteomes/UP000001798_botrytis.fasta.gz")
    rice_proteins, rice_genes = load_reference(sources / "proteomes/UP000059680_rice.fasta.gz")
    fungus_rows = get_sites(gao, "ident sites", 1)
    rice_rows = get_sites(rice, "Table S1", 17)
    fungus_records, fungal_methods = resolve_windows(
        fungus_rows, fungus_proteins, fungus_genes, aliases, allow_gene_match=True
    )
    rice_records, rice_methods = resolve_windows(rice_rows, rice_proteins, rice_genes, {})
    fungus_windows = [rec[0] for rec in fungus_records]
    rice_windows = [rec[0] for rec in rice_records]
    fungus_set = set(fungus_windows)
    rice_set = set(rice_windows)

    report = {
        "schema": "deepkla_audit_primary_site_lineage_v1",
        "sources": {
            GAO: "https://pmc-oa-opendata.s3.amazonaws.com/PMC7649125.1/Table_1.XLSX",
            RICE: "https://doi.org/10.1021/acs.jafc.1c00760.s001",
            f"{RICE}_acs_figshare_mirror": "https://ndownloader.figshare.com/files/28857807",
            "retired_accessions": {
                retired: f"https://rest.uniprot.org/uniprotkb/{retired}.json"
                for retired in aliases
            },
        },
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files},
        "fungal_sites": {
            "published_rows": len(fungus_rows),
            "full_windows_recovered": len(fungus_windows),
            "mapping_methods": dict(fungal_methods),
            "released_distinct_train_positive_matches": len(train_pos & fungus_set),
            "released_distinct_train_positives": len(train_pos),
            "released_test_positive_row_matches": sum(seq in fungus_set for seq in test_pos),
            "released_test_positive_rows": len(test_pos),
            "contradictory_test_windows_also_in_published_positives": len(conflicting & fungus_set),
            "contradictory_test_windows": len(conflicting),
        },
        "rice_sites": {
            "published_rows": len(rice_rows),
            "full_windows_recovered": len(rice_windows),
            "mapping_methods": dict(rice_methods),
            "released_distinct_positive_matches": len((train_pos | set(test_pos)) & rice_set),
        },
        "scope": (
            "The site tables establish matches to the released benchmark windows in the pinned "
            "references. The historical training inputs and original run records remain unresolved."
        ),
    }
    lineage_tsv = args.lineage_tsv or (args.out.parent / "training_positive_site_lineage_172.tsv")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_training_positive_lineage_tsv(
        lineage_tsv,
        train_pos_counts,
        set(test_pos),
        test_neg_set,
        fungus_records,
        fungus_proteins,
    )
    print(f"Wrote {args.out} and {lineage_tsv}")


if __name__ == "__main__":
    main()
