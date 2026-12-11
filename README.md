# DeepKla Benchmark Audit

Reproducibility repository for the lysine lactylation benchmark provenance and overlap audit:

> **Fungal site provenance and train–test overlap in the released DeepKla benchmark**
> Zihao Peng\* and Zhuoye Li\* (2026)

This repository audits the publicly distributed sequence files, split logic, released model checkpoints, reference-proteome provenance, primary proteomics site-table lineage, and downstream propagation of the DeepKla lysine lactylation benchmark, including the seeded five-fold internal/external split audit and lookup bounds for `PCBert-Kla` (*Briefings in Bioinformatics* 2025; `scripts/audit_datasets_and_splits.py` and `results/pcbertkla_external_fold_lookup.tsv`). All third-party datasets, model checkpoints, proteomics spreadsheets, and publisher documents remain untracked and are fetched transiently against exact SHA-256 digests recorded in [data/MANIFEST.sha256](data/MANIFEST.sha256).

## Pinned upstream repositories

| Repository | Pinned short SHA | Full commit SHA | Audited artifacts |
| --- | --- | --- | --- |
| `linDing-group/DeepKla` | `d9f0f5ef987c` | `d9f0f5ef987cd65f1562f1ba312e5608ddd44f9e` | `upTrain.fa`, `fungiForTest.fa`, `51bp_rusuan.h5`, `SEL_CNN_BiGRU_Attention.py` |
| `ZhangHongqi215/PCBert-Kla` | `f5d819bb065d` | `f5d819bb065d11295acc2cdb6bbfd0729527dd2e` | `data/train.csv`, `data/test.csv`, `data/feature_{train,test}.csv`, `PCBert-Kla.ipynb` |
| `GGCL7/DeepKlapred` | `4f84a06fd0ef` | `4f84a06fd0efeddf806051d1073056413585e6bc` | `Data/{train,test}.txt`, `Data/Expanded dataset/{train,test}.txt` |
| `yiqi-li/KlaBenchmark` | `13991f5001a9` | `13991f5001a9bc380d501255dde75ab6bf001795` | `original_model_dataset/{train,val,test}.tsv` |
| `Cindy-ntu/BiCrossMFB-Kla` | `c2c7df1efa05` | `c2c7df1efa05f57e48b2f281219e1f36bcd5b523` | `data/{train,test}_{positive,negative}.fasta`, `predictions.csv` |

Historical DeepKla commit check: in `linDing-group/DeepKla`, both `DeepKla/data/upTrain.fa` and `DeepKla/data/fungiForTest.fa` are added in commit `f7ea286443c2a150c41ea0f361b6976d7c3407d8` (Git commit timestamp `2021-12-11T08:34:42Z`, 26 days before the published received date `2022-01-06`) and remain byte-identical at `d9f0f5ef987c` (`2022-01-22T20:19:54Z`) and inside the historical web-server archive `data.rar`. Separately, the repository checkpoint `DeepKla/predict/51bp_rusuan.h5` is added in `f7ea286443c2` and remains byte-identical at `d9f0f5ef987c`; the historical web-server archive `code.rar` distributes the distinct checkpoint `51bp_rusuan_test.h5` (while `data.rar` contains only the two FASTA files).

Upstream training-script comparison (`SEL_CNN_BiGRU_Attention.py`): direct diff of the pinned GitHub script (`d9f0f5ef987c`, SHA-256 `61d0a9e65895bbcb0c9e7941ae48a1c33b9b8c3d3b413b8850e64e101c4f6ffc`, 365 lines) and the archived web-server copy inside `code.rar` (SHA-256 `f15cd4618f7004fd81de994ff7118d6499bac0fc01b76e66063e775acd682149`, 366 lines) shows both shuffle all 3,487 rows with `numpy.random.seed(113)` and split 80/20 (`test_split=0.2`, L306) into a 2,789-row `X_train` pool and a 698-row `X_test` array that is only padded (L308) and shape-printed (L310), never fitted or evaluated. Within the 2,789-row pool, `model.fit` (L332) passes `EarlyStopping(monitor='val_loss', ...)` (L326–L329) as its only callback. Only three lines differ between the two copies: L3 (`import cPickle` vs `import pickle as cPickle`), L283 (`model_save = '51bp_rusuan.h5'` vs `model_save = '51bp_rusuan_test.h5'`), and L335 (absent on GitHub, which retains only commented `#model.save_weights(model_save,overwrite=True)` at L334 with no active save call, versus active `model.save(model_save)` inside the fold loop at L335 in `code.rar`). Historical script invocation and checkpoint provenance are not inferred.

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
- **NumPy operator reconstruction (`h5py==3.16.0`, `scipy==1.18.1`)**: Keras 2.0.6/2.1.2 HDF5 weights are evaluated via NumPy operator reconstruction with float32 convolutional/GRU layers and float64 attention normalization, context accumulation, and output projection.
- **Typography (`Arial` TrueType)**: `scripts/render_core_evidence.py` embeds TrueType `Arial` (`pdf.fonttype = 42`, `ps.fonttype = 42`) and verifies that Matplotlib does not fall back to `DejaVu Sans`. On Linux systems without `Arial` installed globally, place or symlink `arial*.ttf` under `~/.local/share/fonts/`.
- **RAR extraction (`bsdtar`, `unrar`, or `7z`)**: only needed for the optional full upstream replay that extracts `51bp_rusuan_test.h5` from the SHA-256-verified historical `webserver_code.rar`.

## Quick start: clean-directory fetch, verify, replay, and figure redraw

Checked-in golden tables and figures are in `results/`. Generated replay files are written to a separate directory (`replay_out/`) so comparisons test a genuine fresh replay without modifying tracked files.

Run from the root of a clean extraction:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# Verify checked-in golden outputs against their recorded checksums
sha256sum -c results/CHECKSUMS.sha256

# Fetch and SHA-256-verify the four pinned public sequence files into data/raw/
python -B scripts/fetch_figure_inputs.py

# Independently verify the fetched sequence files against data/MANIFEST.sha256
grep -E 'data/raw/(deep_train\.fa|deep_test\.fa|pcb_train\.csv|pcb_test\.csv)$' data/MANIFEST.sha256 | sha256sum -c -

# Replay the stratified tables and redraw Figure 1 (PNG + PDF) and the 50 x 60 mm TOC graphic (PNG + PDF)
python -B scripts/render_core_evidence.py --data-dir data/raw --results-dir results --out-dir replay_out

# Confirm byte-for-byte identity of both primary TSV tables against checked-in golden files
cmp results/core_evidence_table.tsv replay_out/core_evidence_table.tsv
cmp results/pcbertkla_external_fold_lookup.tsv replay_out/pcbertkla_external_fold_lookup.tsv
```

Expected exit status for both `cmp` commands is `0` with no output. `replay_out/` will contain `core_evidence_table.tsv`, `pcbertkla_external_fold_lookup.tsv`, `core_evidence_figure.png` (`180 x 68` mm, 600 dpi), `core_evidence_figure.pdf`, `imeta_graphical_toc.png` (`50 x 60` mm, 600 dpi), and `imeta_graphical_toc.pdf`.

## Full six-script upstream audit replay (zero manual inputs)

Every direct upstream file, including `PMC12629241` full-text XML from Europe PMC (`https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12629241/fullTextXML`), the ACS Figshare mirror of Meng et al. 2021 (`https://ndownloader.figshare.com/files/28857807`), both UniProt `2026_04` proteomes, both historical HTTP `lin-group.cn` RAR archives, safe in-memory extraction of `51bp_rusuan_test.h5` (verified against `efa2b16c5acaa9d01888b1dbc4f36c97655e2b6a3695e04285691c0c5c08093b`), and live semantic verification of the pinned `PCBert-Kla` Git tree (`f5d819bb065d`) against `data/pcbertkla_f5d819bb_tree_projection.json`, runs automatically from a clean extraction:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python -B scripts/fetch_figure_inputs.py --group all --include-weights --timeout 90

python -B scripts/audit_datasets_and_splits.py --data-dir data/raw --out-dir replay_full
python -B scripts/audit_native_checkpoints.py --data-dir data/raw --out-dir replay_full
python -B scripts/audit_proteome_provenance.py --data-dir data/raw --out-dir replay_full
python -B scripts/audit_disclosures_and_citations.py --data-dir data/raw --out-dir replay_full
python -B scripts/audit_protein_interval_overlap.py \
  --data-dir data/raw \
  --scores-csv replay_full/deepkla_native_test_scores_both_checkpoints.csv \
  --out replay_full/protein_interval_overlap.json \
  --placements-tsv replay_full/residual_test_window_placements_124.tsv
python -B scripts/audit_primary_site_lineage.py \
  --data-dir data/raw \
  --out replay_full/primary_site_lineage.json \
  --lineage-tsv replay_full/training_positive_site_lineage_172.tsv
python -B scripts/render_core_evidence.py --data-dir data/raw --results-dir replay_full --out-dir replay_full

# Confirm byte-for-byte identity of all four TSV tables against checked-in golden outputs
cmp results/core_evidence_table.tsv replay_full/core_evidence_table.tsv
cmp results/pcbertkla_external_fold_lookup.tsv replay_full/pcbertkla_external_fold_lookup.tsv
cmp results/training_positive_site_lineage_172.tsv replay_full/training_positive_site_lineage_172.tsv
cmp results/residual_test_window_placements_124.tsv replay_full/residual_test_window_placements_124.tsv
```

When `--lineage-tsv` or `--placements-tsv` is omitted, each script writes the corresponding TSV alongside `--out`.

Dynamic-endpoint notes:
- **Resuming interrupted transfers**: `fetch_figure_inputs.py` verifies any existing file under `data/raw/` against its exact SHA-256 in `data/MANIFEST.sha256` (`verified-local`) before downloading, and uses atomic temp-file writes so partial transfers are never kept. If `rest.uniprot.org` or Europe PMC raises a transient TLS reset, `IncompleteRead`, or timeout, rerun the same `fetch_figure_inputs.py` command (optionally raising `--retries` or `--timeout`) to reuse already verified files and fetch only remaining items without weakening digest checks.
- **OpenAlex citing snapshot (`cites:W4220742882`, 2026-12-03)**: live OpenAlex citation counts advance over time. When the raw JSON snapshot (`8b2ac961...`) is absent in a fresh checkout, `audit_disclosures_and_citations.py` deterministically reclassifies the 88 works from the tracked normalized public bibliographic columns in `results/deepkla_88_citing_works_classification.csv`. Pass `--refresh-openalex replay_full/openalex_live_drift.json` to inspect current live OpenAlex counts without altering the frozen 88-work cohort.
- **PCBert-Kla Git tree (`f5d819bb065d`)**: raw GitHub API response formatting can vary across requests; `fetch_figure_inputs.py` verifies exact semantic equality of `(type, path, sha)` for all 9 entries against `data/pcbertkla_f5d819bb_tree_projection.json` (pass `--skip-tree-api` if GitHub API rate limits apply).
- **UniProt release `2026_04`**: stream endpoints return the active release; once UniProt advances past `2026_04`, obtain archived `2026_04` FASTAs from UniProt FTP to match the exact digests.

Remove `data/raw/` when finished if you do not wish to retain transient third-party downloads locally.

## Coordinate and tie-breaking conventions for row-level TSV tables

- **`results/training_positive_site_lineage_172.tsv`**: 172 rows, one per unique positive 51-aa window in `upTrain.fa`, ordered by `(gao_table1_row_1based, window_51aa)`. `gao_table1_row_1based` gives the physical 1-based Excel worksheet row in Gao et al. (2020) `Table_1.XLSX`, sheet `ident sites` (row 1 is the header). `lysine_pos_1based` is the 1-based central lysine coordinate in `resolved_uniprot_accession` (`UP000001798`). `mapping_mode` takes values strictly in `{direct_accession, uniprot_secondary_accession, unique_reference_gene}` (169, 2, and 1 rows, respectively). If multiple worksheet rows ever resolved to one window, candidate tuples are retained intact and deduplicated deterministically by `(mapping_mode_rank, gao_table1_row_1based, source_accession, resolved_uniprot_accession, lysine_pos_1based)`; in this release `gao_matching_row_count` is `1` for all 172 rows. Presence in `fungiForTest.fa` is recorded via binary flags `in_fungiForTest_fa` (170), `in_test_positive` (170), and `in_test_negative` (4 overlap label-conflict windows).
- **`results/residual_test_window_placements_124.tsv`**: 124 rows representing every distinct `(window_51aa, uniprot_accession, test_start_1based)` placement of the 98 unique residual test windows (99 test rows) across 67 proteins in UniProt `2026_04` `UP000001798`, ordered by `(first test_row_idx_0based, uniprot_accession, test_start_1based)`. All residue coordinates (`test_start_1based`, `test_center_k_1based`, `test_end_1based`, `nearest_train_start_1based`, `nearest_train_center_k_1based`, `nearest_train_end_1based`) are 1-based inclusive (`end - start + 1 = 51`). Duplicate residual test rows are paired without silent omission: `test_row_idx_0based`, `test_record_num_1based`, and `released_labels` are semicolon-delimited parallel vectors ordered ascending by index (for the single duplicate residual window on `A0A384K4A5`: `169;263`, `170;264`, and `1;0`, `test_row_count = 2`). When multiple same-protein training windows tie at the minimum `center_distance_aa` (4 of 124 placements), scalar `nearest_train_*` columns select the smallest 1-based center coordinate and `tied_nearest_train_intervals_1based` preserves every equidistant `start-end` interval in ascending order (`nearest_train_tie_count` records the multiplicity). `shared_residues_aa` equals `max(0, 51 - center_distance_aa)` (17–50 aa across all 124 placements; 32–39 aa across the 7 residual positives).

## Table S1 parity

The 11-row Table S1 inventory in [docs/Supplementary_Note.md](docs/Supplementary_Note.md) matches row-for-row the Table S1 included in the accompanying submission `Supplementary Information` (`.md` and `.docx`), covering `data/MANIFEST.sha256`, the eight previously tracked primary result files (noting that Figure 1b plots stratified AUROC with 95% class-stratified bootstrap confidence intervals), `results/training_positive_site_lineage_172.tsv`, and `results/residual_test_window_placements_124.tsv`.

## Repository contents

### Entrypoints (`scripts/`)
1. `scripts/fetch_figure_inputs.py` — Downloads and SHA-256-verifies pinned upstream inputs (`--group figure`, `github`, or `all`).
2. `scripts/render_core_evidence.py` — Recomputes `core_evidence_table.tsv` (including 10,000-draw class-stratified bootstrap 95% CIs, seed `20261203`, and degenerate `fixed_by_construction` residual lookup interval) and `pcbertkla_external_fold_lookup.tsv`, and renders Figure 1 (`180 x 68` mm, PNG/PDF) and the graphical TOC (`50 x 60` mm, PNG/PDF, single-space Arial spans via unhinted FreeType advances).
3. `scripts/audit_datasets_and_splits.py` — Verifies DeepKla/PCBert-Kla row identity, duplicate histograms, train–test exact overlap, lookup baselines, unused `X_test` 698-row partition overlap check, modern and legacy (`0.20.4`) stratified CV splits, and PCBert-Kla Table 1 threshold metrics and feature blobs.
4. `scripts/audit_native_checkpoints.py` — NumPy operator reconstruction of the GitHub and web-server HDF5 checkpoints, stratified bootstrap CIs, three-way discordant test label sensitivity (point estimates), two-decimal rounding sensitivity, and fold-4 singleton-negative checks.
5. `scripts/audit_proteome_provenance.py` — Exact 51-aa and fallback mapping of all unique training and test windows against UniProt `2026_04` rice (`UP000059680`) and *B. cinerea* (`UP000001798`) proteomes.
6. `scripts/audit_disclosures_and_citations.py` — Disclosure separation, downstream repository byte/multiset/prediction verification, PCBert-Kla Figure 4 vs Table 2 reconciliation, and 88-work OpenAlex citation classification.
7. `scripts/audit_protein_interval_overlap.py` — Reference-protein overlap and residue-sharing check across all 124 placements of the 98 distinct residual test windows on `UP000001798` (emitting `protein_interval_overlap.json`, including nearest training-window released labels for the seven residual positives, and `residual_test_window_placements_124.tsv`), plus exact raw/displayed score metric check.
8. `scripts/audit_primary_site_lineage.py` — Direct accession, UniProt secondary accession (`A0A384J5P0`, `A0A384JSE7`), and unique reference-gene reconciliation against published fungal (Gao et al., 2020) and rice (Meng et al., 2021) site tables (emitting both `primary_site_lineage.json` and `training_positive_site_lineage_172.tsv`).

### Tracked golden outputs (`results/`)
- `core_evidence_figure.png`, `core_evidence_figure.pdf` — Figure 1 (`180 x 68` mm double-column; PNG at 600 dpi; TrueType Arial embedded in PDF).
- `imeta_graphical_toc.png`, `imeta_graphical_toc.pdf` — Graphical table of contents (`50 x 60` mm; provenance strip and same-protein 51-aa overlap schematic; PNG at 600 dpi; TrueType Arial embedded in PDF).
- `core_evidence_table.tsv` — Stratified AUROC and 95% class-stratified bootstrap confidence intervals (10,000 draws, seed `20261203`; `fixed_by_construction` for constant `0.5` residual lookup) plotted in Figure 1b, plus positive detection counts at scores > 0.5.
- `pcbertkla_external_fold_lookup.tsv` — Per-fold external test overlap and training-label lookup AUROC across the five `KFold(n_splits=5, shuffle=True, random_state=42)` subsets.
- `training_positive_site_lineage_172.tsv` — Per-window reconciliation of all 172 unique positive 51-aa windows in `upTrain.fa` to Gao et al. (2020) Table 1 physical rows, accessions, resolved UniProt `UP000001798` coordinates, mapping modes, and presence in `fungiForTest.fa`.
- `residual_test_window_placements_124.tsv` — All 124 distinct-window reference placements (98 unique windows, 99 test rows, 67 `UP000001798` proteins) with aligned duplicate row/label vectors, 1-based inclusive window intervals, nearest same-protein training intervals, tied equidistant intervals, center distances, and shared residue counts.
- `deepkla_native_test_scores_both_checkpoints.csv` — Per-row reconstructed probabilities and exact-overlap flags across all 354 test rows indexed by zero-based `row_idx` (no raw sequences; join to SHA-256-verified `fungiForTest.fa` by `row_idx` and `true_label`).
- `deepkla_native_train_scores_both_checkpoints.csv` — Per-row reconstructed probabilities across all 3,487 training rows indexed by zero-based `row_idx` (no raw sequences; join to SHA-256-verified `upTrain.fa` by `row_idx` and `true_label`).
- `proteome_window_mapping.csv` — Window-by-window UniProt `2026_04` mapping across all 1,937 unique 51-aa windows.
- `deepkla_88_citing_works_classification.csv` — Classification of the 88 returned OpenAlex citing records (`cites:W4220742882`).
- `datasets_and_splits.json` / `datasets_and_splits.md` — Primary dataset, overlap, and splitter-version replay record.
- `native_checkpoints.json` / `native_checkpoints.md` — Released checkpoint NumPy operator reconstruction record, rounding sensitivity, and fold-4 singleton-negative counts.
- `proteome_provenance.json` — Cohort-level UniProt `2026_04` provenance summary.
- `disclosures_and_citations.json` — Disclosure audit, downstream repository checksums, and citation snapshot summary.
- `protein_interval_overlap.json` — Protein-level and residue-interval overlap summary on `UP000001798`.
- `primary_site_lineage.json` — Fungal and rice proteomics site-table reconciliation summary.
- `CHECKSUMS.sha256` — SHA-256 ledger for all tracked golden files in `results/`.

### Documentation (`docs/`)
- [docs/Supplementary_Note.md](docs/Supplementary_Note.md) — Supplementary Notes S1–S4 covering upstream training-script comparison and splitter sensitivity, operator reconstruction and discordant-label sensitivity, rounding precision, row-level table conventions, and Table S1.

## Redistribution policy

This release tree (`v1.0.2`) and its exported clean source archives contain original audit scripts, derived summary tables, index-linked per-row checkpoint probabilities (`row_idx`, `true_label`, overlap flags, and scores without raw sequence columns), derived unique-window/coordinate mapping tables, SHA-256 manifests, and figures authored by us. In this release and its exported snapshots, third-party publisher PDFs, article XMLs, supplementary spreadsheets, raw FASTA/CSV datasets, `.rar` archives, and `.h5` model weight files are excluded so upstream datasets are fetched transiently against `data/MANIFEST.sha256` rather than redistributed as lossless row-ordered raw files. (Prior published `v1.0.0` and `v1.0.1` commits in Git history are preserved without rewriting.)

## Citation and license

Released under the [MIT License](LICENSE) (Copyright (c) 2026 Zihao Peng and Zhuoye Li). Canonical repository URL: https://github.com/stors789/deepkla-benchmark-audit (release `v1.0.2`).
