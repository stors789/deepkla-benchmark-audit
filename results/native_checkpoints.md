# Native DeepKla checkpoint replay record

- Reconstructed test scores are in [deepkla_native_test_scores_both_checkpoints.csv](deepkla_native_test_scores_both_checkpoints.csv) (SHA-256 `0cd300983075f7a243513024d622eae505e8cbd8494247d2741108e555ea5195`). NumPy implementation of the model operators. Attention normalization, context accumulation and output projection use float64. Each distinct window is evaluated once per cohort and its score is joined back to all rows.
- Training scores for each original FASTA row are in [deepkla_native_train_scores_both_checkpoints.csv](deepkla_native_train_scores_both_checkpoints.csv) (SHA-256 `5c571a3563878a0af21fb8ea5c6142ed49129caab6ab09dc1aaa86365d976a85`).
- Removing the five opposed-label pairs gives server-checkpoint AUROC **1.0000** on 247 overlapping rows and **0.7363** on 97 exact-window-absent rows. The residual recall is **2/6**, and the residual rows still overlap training intervals on the same reference proteins.
- The released server checkpoint gives AUROC **0.961968**. Formatting probabilities as two-decimal percentages gives AUROC **0.9617766** and average precision **0.9444123**. Those values and the six threshold metrics reproduce the DeepKla row in PCBert-Kla Table 2 to four decimals. The original iMeta Figure 2 AUROC of 0.9722 remains unattributed.
- With scikit-learn 1.9.1, inferred fold 4 shares only 113/557 validation rows with scikit-learn 0.20.4. Singleton-negative counts for both versions are recorded in [native_checkpoints.json](native_checkpoints.json). The training script overwrites the same checkpoint path each fold. A completed uninterrupted run would save the last fold, whose membership depends on the splitter version.

| Checkpoint | Stratum | n (pos/neg) | AUROC | Strat Boot 95% CI | HM SE | AUPRC | ACC | Sn/Rec | Sp | MCC |
| --- | --- | :---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| WebServer `51bp_rusuan_test.h5` | Train (`3487`) | 3487 (1720/1767) | **0.986832** | `[0.9821, 0.9910]` | `±0.0020` | 0.9731 | 0.9699 | 1.0000 | 0.9406 | 0.9415 |
| WebServer `51bp_rusuan_test.h5` | Test ALL (`354`) | 354 (177/177) | **0.961968** | `[0.9389, 0.9821]` | `±0.0105` | 0.9456 | 0.9322 | 0.9718 | 0.8927 | 0.8671 |
| WebServer `51bp_rusuan_test.h5` | Test OVERLAP (`255`) | 255 (170/85) | **0.983529** | `[0.9633, 0.9988]` | `±0.0071` | 0.9894 | 0.9843 | 1.0000 | 0.9529 | 0.9649 |
| WebServer `51bp_rusuan_test.h5` | Test WITHOUT EXACT WINDOW MATCH (`99`, `7p/92n`) | 99 (7/92) | **0.646739** | `[0.4317, 0.8292]` | `±0.1166` | 0.1226 | 0.7980 | 0.2857 | 0.8370 | 0.0834 |
| GitHub `51bp_rusuan.h5` | Train (`3487`) | 3487 (1720/1767) | **0.721065** | `[0.7037, 0.7377]` | `±0.0086` | 0.6831 | 0.6679 | 0.6686 | 0.6672 | 0.3358 |
| GitHub `51bp_rusuan.h5` | Test ALL (`354`) | 354 (177/177) | **0.708369** | `[0.6526, 0.7623]` | `±0.0274` | 0.6807 | 0.6751 | 0.6610 | 0.6893 | 0.3504 |
| GitHub `51bp_rusuan.h5` | Test OVERLAP (`255`) | 255 (170/85) | **0.695917** | `[0.6244, 0.7648]` | `±0.0331` | 0.7884 | 0.6627 | 0.6647 | 0.6588 | 0.3070 |
| GitHub `51bp_rusuan.h5` | Test WITHOUT EXACT WINDOW MATCH (`99`, `7p/92n`) | 99 (7/92) | **0.693323** | `[0.5326, 0.8471]` | `±0.1144` | 0.1605 | 0.7071 | 0.5714 | 0.7174 | 0.1611 |
