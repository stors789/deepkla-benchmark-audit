#!/usr/bin/env python3
"""Reconcile released DeepKla benchmark windows with published proteomics site tables."""

from __future__ import annotations

import argparse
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


def get_sites(path: Path, sheet: str, header_rows: int):
    book = load_workbook(path, read_only=True, data_only=True)
    try:
        table = book[sheet]
        rows = table.iter_rows(min_row=header_rows + 1, max_col=5, values_only=True)
        return [(ac, int(pos), gene) for ac, pos, aa, _, gene in rows if ac and aa == "K"]
    finally:
        book.close()


def resolve_windows(rows, proteins, genes, aliases, *, allow_gene_match: bool = False):
    windows = []
    methods: Counter = Counter()
    for ac, position, gene in rows:
        if ac in proteins:
            resolved, method = ac, "direct_accession"
        elif ac in aliases:
            resolved, method = aliases[ac], "uniprot_secondary_accession"
        elif allow_gene_match and len(genes[str(gene).casefold()]) == 1:
            (resolved,) = genes[str(gene).casefold()]
            method = "unique_reference_gene"
        else:
            continue
        protein = proteins[resolved]
        center = position - 1
        if 25 <= center < len(protein) - 25 and protein[center] == "K":
            windows.append(protein[center - 25 : center + 26])
            methods[method] += 1
    return windows, methods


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
    train_pos = {seq for seq, label in training if label == 1}
    test_pos = [seq for seq, label in testing if label == 1]
    conflicting = set(test_pos) & {seq for seq, label in testing if label == 0}
    fungus_proteins, fungus_genes = load_reference(sources / "proteomes/UP000001798_botrytis.fasta.gz")
    rice_proteins, rice_genes = load_reference(sources / "proteomes/UP000059680_rice.fasta.gz")
    fungus_rows = get_sites(gao, "ident sites", 1)
    rice_rows = get_sites(rice, "Table S1", 17)
    fungus_windows, fungal_methods = resolve_windows(
        fungus_rows, fungus_proteins, fungus_genes, aliases, allow_gene_match=True
    )
    rice_windows, rice_methods = resolve_windows(rice_rows, rice_proteins, rice_genes, {})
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
