# Primary dataset, overlap, and split replay record

## 1. Cross-repository identity (`DeepKla d9f0f5ef987c` vs `PCBert-Kla f5d819bb065d`)
- Train (`3,487` rows): exact order equal = **`True`**, multiset equal = **`True`**.
- Test (`354` rows): exact order equal = **`True`**, multiset equal = **`True`**.
- Train positives: **`1,720`** rows = **`172` unique 51-aa windows × 10 exact copies each** (`pos_repeat_histogram={'10': 172}`).
- Train negatives: **`1,767`** rows = **`1667` unique windows** (`neg_repeat_histogram={'1': 1632, '2': 6, '3': 13, '4': 6, '6': 10}`).
- Terminal padding (`X`): train rows with `X` = `{'rows_containing_X': 0, 'rows_leading_X': 0, 'rows_trailing_X': 0, 'rows_internal_X_after_strip': 0}`; test rows with `X` = `{'rows_containing_X': 0, 'rows_leading_X': 0, 'rows_trailing_X': 0, 'rows_internal_X_after_strip': 0}`.

## 2. External test overlap and training-label lookup baseline
- Exact overlap: **`255 / 354` (`72.03%`)** = **`170 / 177` (`96.05%`) positives** + **`85 / 177` (`48.02%`) negatives** (label agreement: `251/255`, conflicts: `4/255`).
- Without an identical training window: **`99 / 354`** = **`7` positives + `92` negatives**.
- Five test windows each carry both labels. Zero-based row pairs in the overlap stratum are `[[1, 315], [26, 208], [42, 179], [157, 327]]`, and the absent-window pair is `[[169, 263]]`. Excluding both rows of every conflicting window leaves 247 overlap and 97 absent-window rows. Lookup AUROC on the 247 overlap rows is `1.0000`.
- Lookup baseline uses the training mean label for a match and `0.5` for an absent window.
  - All `354`: **AUROC = `0.9779756775`**, ACC = `0.968927`, F1 = `0.968661`, MCC = `0.937988`.
  - Overlap `255`: AUROC = `0.976471` (`4` label conflicts).
  - The 99 rows without an exact match have AUROC `0.500000` (constant `0.5`).
  - Accuracy is `0.968927` at `> 0.5` and `0.728814` at `>= 0.5`. Assigning the training prior to absent windows gives AUROC `0.977976`. Assigning zero gives `0.968927`.

## 3. Internal split replay
- **DeepKla `seed=113` 80/20 shuffle overlap check** (`2,789`-row `X_train` pool / `698`-row unused `X_test` slice): in both released `SEL_CNN_BiGRU_Attention.py` copies, `X_test` is only padded (`L308`) and shape-printed (`L310`), never fitted or evaluated. As a partition overlap check, **`351 / 351` (`100%`)** positive rows in `X_test` retain `4–9` exact copies in the `2,789`-row pool, and **`313 / 351` (`89.2%`)** retain `6–9` copies (`hist={'4': 18, '5': 20, '6': 48, '7': 117, '8': 106, '9': 42}`).
- **DeepKla seed-7 five-fold replay on the `2,789`-row `X_train` pool.** In both scripts, `model.fit` (`L332`) uses `EarlyStopping(monitor='val_loss', ...)` (`L326–L329`) as its only callback. All 1,369 validation positives retain exact training copies; the five folds have minimum copy counts `[3, 3, 1, 2, 2]`.
- **Splitter sensitivity.** The modern replay uses scikit-learn 1.9.1. The class-wise scikit-learn 0.20.4 algorithm also gives exact training copies for all 1,369 validation positives, with minimum counts `[2, 2, 2, 3, 2]`. [Legacy implementation](https://github.com/scikit-learn/scikit-learn/blob/0.20.4/sklearn/model_selection/_split.py#L627)
- **PCBert-Kla seed-42 replay on the released `data/train.csv`.** All 1,720 validation-positive rows have exact training copies. The reported Table 1 recall and specificity imply integer counts consistent with the six threshold metrics on each fold. The notebook refers to `data/upTrain.fasta` and `scaler_model.pkl`, both absent from the pinned release tree. The historical input identity remains unverified.
- The pinned feature CSVs are indexed by the released sequence CSV identifiers. The training positives use 172 distinct vectors repeated ten times each, and 255 test vectors match training vectors. Table 1 corroborates the block-ordered labels and splitter. The feature files provide separate evidence of what was released.
