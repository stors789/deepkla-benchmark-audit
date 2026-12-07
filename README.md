# DeepKla Benchmark Audit

Reproducibility repository for the *iMeta* Correspondence:

> **Fungal site provenance and training overlap in the released DeepKla benchmark**
> Zihao Peng\* and Zhuoye Li\* (2026)

This repository audits the publicly distributed sequence files, split logic, released model checkpoints, reference-proteome provenance, primary proteomics site-table lineage, and downstream propagation of the DeepKla lysine lactylation benchmark. All third-party datasets, model checkpoints, proteomics spreadsheets, and publisher documents remain untracked and are fetched transiently against exact SHA-256 digests recorded in [data/MANIFEST.sha256](data/MANIFEST.sha256).

## Pinned upstream repositories

| Repository | Pinned short SHA | Full commit SHA | Audited artifacts |
| --- | --- | --- | --- |
| `linDing-group/DeepKla` | `d9f0f5ef987c` | `d9f0f5ef987cd65f1562f1ba312e5608ddd44f9e` | `upTrain.fa`, `fungiForTest.fa`, `51bp_rusuan.h5`, `SEL_CNN_BiGRU_Attention.py` |
| `ZhangHongqi215/PCBert-Kla` | `f5d819bb065d` | `f5d819bb065d11295acc2cdb6bbfd0729527dd2e` | `data/train.csv`, `data/test.csv`, `data/feature_{train,test}.csv`, `PCBert-Kla.ipynb` |
| `GGCL7/DeepKlapred` | `4f84a06fd0ef` | `4f84a06fd0efeddf806051d1073056413585e6bc` | `Data/{train,test}.txt`, `Data/Expanded dataset/{train,test}.txt` |
| `yiqi-li/KlaBenchmark` | `13991f5001a9` | `13991f5001a9bc380d501255dde75ab6bf001795` | `original_model_dataset/{train,val,test}.tsv` |
| `Cindy-ntu/BiCrossMFB-Kla` | `c2c7df1efa05` | `c2c7df1efa05f57e48b2f281219e1f36bcd5b523` | `data/{train,test}_{positive,negative}.fasta`, `predictions.csv` |

Additional external references audited in [data/MANIFEST.sha256](data/MANIFEST.sha256):
- UniProt release `2026_04` (2026-11-04) reference proteomes: *Botrytis cinerea* B05.10 (`UP000001798`) and *Oryza sativa* subsp. *japonica* (`UP000059680`), plus retired accession records `A0A384J5P0` and `A0A384JSE7`.
- Published fungal site table (Gao et al., 2020; DOI: `10.3389/fmicb.2020.594743`): PMC Open Access S3 `Table_1.XLSX`.
- Published rice site table (Meng et al., 2021; DOI: `10.1021/acs.jafc.1c00760.s001`): because direct DOI redirects may return HTTP 403 to automated clients, [data/MANIFEST.sha256](data/MANIFEST.sha256) also pins the identical XLSX hosted under official ACS Figshare item `14991723` (`https://ndownloader.figshare.com/files/28857807`).
- Historical DeepKla web-server archives (`http://lin-group.cn/server/DeepKla/predict/code.rar` and `http://lin-group.cn/server/DeepKla/data/data.rar`). HTTPS fails on `lin-group.cn`, so both downloads are gated by mandatory SHA-256 verification prior to extraction.

## Environment and numerical dependency pinning

All outputs were verified on single-threaded CPU under **Python 3.13.11** (Linux x86_64) with the pinned packages in [requirements.txt](requirements.txt):

```bash
conda create -n deepkla-audit python=3.13.11 -y
conda activate deepkla-audit
pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
```

Why dependency versions matter here:
- **Modern runtime (`scikit-learn==1.9.1`, `numpy==2.5.5`, `matplotlib==3.11.2`)**: used for exact `StratifiedKFold`, `KFold`, AUROC/AP computation, and Figure 1 rendering. (`KFold(n_splits=5, shuffle=True, random_state=42)` yields identical external fold lookup outputs on `scikit-learn` 1.8.0 and 1.9.1.)
- **Splitter-era reference (`scikit-learn==0.20.4`)**: DeepKla's Keras 2.0.6/2.1.2 era predated `StratifiedKFold`'s modern shuffling behavior. Rather than requiring an unsupported Python 3.6/3.7 runtime, `scripts/audit_datasets_and_splits.py` implements `legacy_stratified_folds()` matching `scikit-learn==0.20.4`'s class-wise `KFold` algorithm (reference implementation pinned in `data/MANIFEST.sha256`). Both splitter eras are checked side by side; see [docs/Supplementary_Note.md](docs/Supplementary_Note.md).
- **Checkpoint replay precision (`h5py==3.16.0`, `scipy==1.18.1`)**: Keras 2.0.6/2.1.2 HDF5 weights are evaluated directly in NumPy with float32 convolutional/GRU layers and float64 attention normalization, context accumulation, and output projection.
- **Typography (`Arial` TrueType)**: `scripts/render_core_evidence.py` embeds TrueType `Arial` (`pdf.fonttype = 42`, `ps.fonttype = 42`) and verifies that Matplotlib does not fall back to `DejaVu Sans`. On Linux systems without `Arial` installed globally, place or symlink `arial*.ttf` under `~/.local/share/fonts/`.
- **RAR extraction (`bsdtar`, `unrar`, or `7z`)**: only needed for the optional full upstream replay that extracts `51bp_rusuan_test.h5` from the SHA-256-verified historical `webserver_code.rar`.

## Quick start: clean-directory fetch, verify, replay, and Figure 1 redraw

Checked-in golden tables and figures reside in `results/`. Generated replay files are written to a separate directory (`replay_out/`) so comparisons test a genuine fresh replay without modifying tracked files.

Run from the root of a clean extraction:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Verify checked-in golden outputs against their recorded checksums
sha256sum -c results/CHECKSUMS.sha256

# Fetch and SHA-256-verify the four pinned public sequence files into data/raw/
python scripts/fetch_figure_inputs.py

# Independently verify the fetched sequence files against data/MANIFEST.sha256
grep -E 'data/raw/(deep_train\.fa|deep_test\.fa|pcb_train\.csv|pcb_test\.csv)$' data/MANIFEST.sha256 | sha256sum -c -

# Replay the stratified tables and redraw Figure 1 (PNG + PDF) and the 50 x 60 mm TOC graphic (PNG + PDF)
python scripts/render_core_evidence.py --data-dir data/raw --results-dir results --out-dir replay_out

# Confirm byte-for-byte identity of both primary TSV tables against checked-in golden files
cmp results/core_evidence_table.tsv replay_out/core_evidence_table.tsv
cmp results/pcbertkla_external_fold_lookup.tsv replay_out/pcbertkla_external_fold_lookup.tsv
```

Expected exit status for both `cmp` commands is `0` with no output. `replay_out/` will contain `core_evidence_table.tsv`, `pcbertkla_external_fold_lookup.tsv`, `core_evidence_figure.png` (`180 x 64` mm, 600 dpi), `core_evidence_figure.pdf`, `imeta_graphical_toc.png` (`50 x 60` mm, 600 dpi), and `imeta_graphical_toc.pdf`.

## Full six-script upstream audit replay (zero manual inputs)

Every direct upstream file, including `PMC12629241` full-text XML from Europe PMC (`https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12629241/fullTextXML`), the ACS Figshare mirror of Meng et al. 2021 (`https://ndownloader.figshare.com/files/28857807`), both UniProt `2026_04` proteomes, both historical HTTP `lin-group.cn` RAR archives, safe in-memory extraction of `51bp_rusuan_test.h5` (verified against `efa2b16c5acaa9d01888b1dbc4f36c97655e2b6a3695e04285691c0c5c08093b`), and live semantic verification of the pinned `PCBert-Kla` Git tree (`f5d819bb065d`) against `data/pcbertkla_f5d819bb_tree_projection.json`, runs automatically from a clean extraction:

```bash
python scripts/fetch_figure_inputs.py --group all --include-weights --timeout 60

python scripts/audit_datasets_and_splits.py --data-dir data/raw --out-dir replay_full
python scripts/audit_native_checkpoints.py --data-dir data/raw --out-dir replay_full
python scripts/audit_proteome_provenance.py --data-dir data/raw --out-dir replay_full
python scripts/audit_disclosures_and_citations.py --data-dir data/raw --out-dir replay_full
python scripts/audit_protein_interval_overlap.py \
  --data-dir data/raw \
  --scores-csv replay_full/deepkla_native_test_scores_both_checkpoints.csv \
  --out replay_full/protein_interval_overlap.json
python scripts/audit_primary_site_lineage.py \
  --data-dir data/raw \
  --out replay_full/primary_site_lineage.json
python scripts/render_core_evidence.py --data-dir data/raw --results-dir replay_full --out-dir replay_full
```

Dynamic-endpoint notes:
- **OpenAlex citing snapshot (`cites:W4220742882`, 2026-12-03)**: live OpenAlex citation counts advance over time. When the raw JSON snapshot (`8b2ac961...`) is absent in a fresh checkout, `audit_disclosures_and_citations.py` deterministically reclassifies the 88 works from the tracked normalized public bibliographic columns in `results/deepkla_88_citing_works_classification.csv`. Pass `--refresh-openalex replay_full/openalex_live_drift.json` to inspect current live OpenAlex counts without altering the frozen 88-work cohort.
- **PCBert-Kla Git tree (`f5d819bb065d`)**: raw GitHub API response formatting can vary across requests; `fetch_figure_inputs.py` verifies exact semantic equality of `(type, path, sha)` for all 9 entries against `data/pcbertkla_f5d819bb_tree_projection.json` (pass `--skip-tree-api` if GitHub API rate limits apply).
- **UniProt release `2026_04`**: stream endpoints return the active release; once UniProt advances past `2026_04`, obtain archived `2026_04` FASTAs from UniProt FTP to match the exact digests.

Remove `data/raw/` when finished if you do not wish to retain transient third-party downloads locally.

## Repository contents

### Entrypoints (`scripts/`)
1. `scripts/fetch_figure_inputs.py` — Downloads and SHA-256-verifies pinned upstream inputs (`--group figure`, `github`, or `all`).
2. `scripts/render_core_evidence.py` — Recomputes `core_evidence_table.tsv` and `pcbertkla_external_fold_lookup.tsv` and renders Figure 1 (PNG/PDF) and the graphical TOC (PNG).
3. `scripts/audit_datasets_and_splits.py` — Verifies DeepKla/PCBert-Kla row identity, duplicate histograms, train–test exact overlap, lookup baselines, modern and legacy (`0.20.4`) stratified CV splits, and PCBert-Kla Table 1 threshold metrics and feature blobs.
4. `scripts/audit_native_checkpoints.py` — Pure-NumPy Keras 2.0.6/2.1.2 forward-pass replay of the GitHub and web-server HDF5 checkpoints, stratified bootstrap CIs, label-conflict exclusion checks, two-decimal rounding sensitivity, and fold-4 singleton-negative checks.
5. `scripts/audit_proteome_provenance.py` — Exact 51-aa and fallback mapping of all unique training and test windows against UniProt `2026_04` rice (`UP000059680`) and *B. cinerea* (`UP000001798`) proteomes.
6. `scripts/audit_disclosures_and_citations.py` — Disclosure separation, downstream repository byte/multiset/prediction verification, PCBert-Kla Figure 4 vs Table 2 reconciliation, and 88-work OpenAlex citation classification.
7. `scripts/audit_protein_interval_overlap.py` — Reference-protein overlap and residue-sharing check across all 124 placements of the 98 distinct residual test windows on `UP000001798`, plus exact raw/displayed score metric check.
8. `scripts/audit_primary_site_lineage.py` — Direct accession, UniProt secondary accession (`A0A384J5P0`, `A0A384JSE7`), and unique reference-gene reconciliation against published fungal (Gao et al., 2020) and rice (Meng et al., 2021) site tables.

### Tracked golden outputs (`results/`)
- `core_evidence_figure.png`, `core_evidence_figure.pdf` — Figure 1 (`180 x 64` mm double-column; PNG at 600 dpi; TrueType Arial embedded in PDF).
- `imeta_graphical_toc.png`, `imeta_graphical_toc.pdf` — Graphical table of contents (`50 x 60` mm; PNG at 600 dpi; TrueType Arial embedded in PDF).
- `core_evidence_table.tsv` — Stratified AUROC and detection counts (`score > 0.5`) across all 354, 255 exact-match, and 99 residual rows.
- `pcbertkla_external_fold_lookup.tsv` — Per-fold external test overlap and training-label lookup AUROC across the five `KFold(n_splits=5, shuffle=True, random_state=42)` subsets.
- `deepkla_native_test_scores_both_checkpoints.csv` — Per-row test scores for both released DeepKla checkpoints (354 rows).
- `deepkla_native_train_scores_both_checkpoints.csv` — Per-row numeric training scores for both released DeepKla checkpoints (3,487 rows).
- `proteome_window_mapping.csv` — Window-by-window UniProt `2026_04` mapping across all 1,937 unique 51-aa windows.
- `deepkla_88_citing_works_classification.csv` — Classification of the 88 returned OpenAlex citing records (`cites:W4220742882`).
- `datasets_and_splits.json` / `datasets_and_splits.md` — Primary dataset, overlap, and splitter-version replay record.
- `native_checkpoints.json` / `native_checkpoints.md` — Released checkpoint replay record, rounding sensitivity, and fold-4 singleton-negative counts.
- `proteome_provenance.json` — Cohort-level UniProt `2026_04` provenance summary.
- `disclosures_and_citations.json` — Disclosure audit, downstream repository checksums, and citation snapshot summary.
- `protein_interval_overlap.json` — Protein-level and residue-interval overlap summary on `UP000001798`.
- `primary_site_lineage.json` — Fungal and rice proteomics site-table reconciliation summary.
- `CHECKSUMS.sha256` — SHA-256 ledger for all tracked golden files in `results/`.

### Documentation (`docs/`)
- [docs/Supplementary_Note.md](docs/Supplementary_Note.md) — Secondary technical specifications covering stratified splitter-version sensitivity, checkpoint replay operators, and rounding precision.

## Redistribution policy

This repository contains original audit scripts, derived summary tables, per-window model predictions, SHA-256 manifests, and figures authored by us. It intentionally excludes third-party publisher PDFs, article XMLs, supplementary spreadsheets, raw FASTA/CSV datasets, `.rar` archives, and `.h5` model weight files whose redistribution licenses are separate from this repository's MIT license.

## Citation and license

Released under the [MIT License](LICENSE) (Copyright (c) 2026 Zihao Peng and Zhuoye Li). Planned canonical repository URL: `https://github.com/stors789/deepkla-benchmark-audit`.
