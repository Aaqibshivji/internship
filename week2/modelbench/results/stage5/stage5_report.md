# ModelBench Stage 5: learning curves, recommender, limitations

## A. Learning curves

Every algorithm on 3 datasets (digits, noisy_linear, xor_8d). Hyper-parameters are fixed to the benchmark's most frequent tuned choice for that dataset (no re-tuning per size). 5-fold stratified CV; training sets of 10% to 100% of each training fold. Bands are +-1 SD over folds.

### digits

![learning curves digits](learning_curves_digits.png)

| algorithm | val@10% | val@100% | train@100% | gap | gain last step | frac within 1pt | n_train | diagnosis |
|---|---|---|---|---|---|---|---|---|
| SVM_RBF | 0.892 | 0.984 | 1.0 | 0.016 | 0.004 | 0.75 | 1437 | converged, well matched |
| MLP | 0.9 | 0.981 | 1.0 | 0.019 | 0.007 | 0.75 | 1437 | still improving |
| RandomForest | 0.914 | 0.979 | 1.0 | 0.021 | 0.006 | 0.75 | 1437 | still improving |
| HistGB | 0.862 | 0.976 | 1.0 | 0.024 | 0.009 | 0.75 | 1437 | still improving |
| KNN | 0.877 | 0.976 | 0.987 | 0.011 | 0.004 | 0.75 | 1437 | converged, well matched |
| LogReg_sklearn | 0.902 | 0.969 | 1.0 | 0.031 | 0.007 | 0.75 | 1437 | still improving |
| LogReg_scratch | 0.901 | 0.967 | 0.992 | 0.026 | 0.006 | 0.75 | 1437 | still improving |
| NaiveBayes | 0.855 | 0.914 | 0.926 | 0.011 | 0.004 | 0.35 | 1437 | high bias (underfits vs the best model: needs a more flexible model) |
| CART_scratch | 0.666 | 0.857 | 1.0 | 0.143 | 0.025 | 1.0 | 1437 | high variance, still improving (more data helps) |
| DecisionTree_sklearn | 0.694 | 0.855 | 1.0 | 0.145 | 0.009 | 0.75 | 1437 | high variance, still improving (more data helps) |

**digits.** Best final validation accuracy: SVM_RBF (0.984). Large train-validation gap (high variance) for CART_scratch, DecisionTree_sklearn. Underfitting (high bias, far behind the best model even with all data) for NaiveBayes. Still improving at the largest size: CART_scratch, DecisionTree_sklearn, HistGB, LogReg_scratch, LogReg_sklearn, MLP, RandomForest. Most data-efficient among models within 5 points of the best (smallest share of the data needed to come within 1 point of final accuracy): HistGB (75% of the data), KNN (75% of the data).

### noisy_linear

![learning curves noisy_linear](learning_curves_noisy_linear.png)

| algorithm | val@10% | val@100% | train@100% | gap | gain last step | frac within 1pt | n_train | diagnosis |
|---|---|---|---|---|---|---|---|---|
| RandomForest | 0.711 | 0.823 | 0.997 | 0.175 | -0.003 | 0.5 | 1200 | high variance, plateaued (regularise or simplify) |
| HistGB | 0.686 | 0.817 | 0.884 | 0.068 | 0.002 | 0.75 | 1200 | converged, well matched |
| MLP | 0.691 | 0.786 | 0.886 | 0.1 | -0.009 | 0.5 | 1200 | high variance, plateaued (regularise or simplify) |
| SVM_RBF | 0.72 | 0.779 | 1.0 | 0.221 | 0.01 | 0.5 | 1200 | high variance, still improving (more data helps) |
| DecisionTree_sklearn | 0.649 | 0.768 | 0.902 | 0.134 | 0.012 | 1.0 | 1200 | high variance, still improving (more data helps) |
| KNN | 0.721 | 0.766 | 1.0 | 0.234 | 0.006 | 0.75 | 1200 | high variance, still improving (more data helps) |
| CART_scratch | 0.627 | 0.764 | 0.825 | 0.061 | 0.001 | 0.75 | 1200 | high bias (underfits vs the best model: needs a more flexible model) |
| LogReg_scratch | 0.664 | 0.72 | 0.728 | 0.008 | -0.007 | 0.35 | 1200 | high bias (underfits vs the best model: needs a more flexible model) |
| LogReg_sklearn | 0.664 | 0.72 | 0.728 | 0.008 | -0.007 | 0.35 | 1200 | high bias (underfits vs the best model: needs a more flexible model) |
| NaiveBayes | 0.692 | 0.7 | 0.702 | 0.002 | -0.001 | 0.1 | 1200 | high bias (underfits vs the best model: needs a more flexible model) |

**noisy_linear.** Best final validation accuracy: RandomForest (0.823). Large train-validation gap (high variance) for DecisionTree_sklearn, KNN, MLP, RandomForest, SVM_RBF. Underfitting (high bias, far behind the best model even with all data) for CART_scratch, LogReg_scratch, LogReg_sklearn, NaiveBayes. Still improving at the largest size: DecisionTree_sklearn, KNN, SVM_RBF. Most data-efficient among models within 5 points of the best (smallest share of the data needed to come within 1 point of final accuracy): MLP (50% of the data), RandomForest (50% of the data).

### xor_8d

![learning curves xor_8d](learning_curves_xor_8d.png)

| algorithm | val@10% | val@100% | train@100% | gap | gain last step | frac within 1pt | n_train | diagnosis |
|---|---|---|---|---|---|---|---|---|
| HistGB | 0.923 | 0.991 | 1.0 | 0.009 | 0.0 | 0.35 | 800 | converged, well matched |
| RandomForest | 0.776 | 0.99 | 1.0 | 0.01 | -0.001 | 0.75 | 800 | converged, well matched |
| MLP | 0.755 | 0.971 | 0.998 | 0.027 | 0.004 | 0.75 | 800 | converged, well matched |
| DecisionTree_sklearn | 0.568 | 0.918 | 1.0 | 0.082 | 0.029 | 1.0 | 800 | high variance, still improving (more data helps) |
| CART_scratch | 0.585 | 0.913 | 1.0 | 0.087 | 0.076 | 1.0 | 800 | high variance, still improving (more data helps) |
| SVM_RBF | 0.687 | 0.839 | 1.0 | 0.161 | 0.023 | 1.0 | 800 | high variance, still improving (more data helps) |
| KNN | 0.625 | 0.795 | 1.0 | 0.205 | 0.032 | 1.0 | 800 | high variance, still improving (more data helps) |
| LogReg_scratch | 0.494 | 0.517 | 0.56 | 0.043 | 0.02 | 0.35 | 800 | high bias (underfits vs the best model: needs a more flexible model) |
| LogReg_sklearn | 0.494 | 0.517 | 0.56 | 0.043 | 0.02 | 0.35 | 800 | high bias (underfits vs the best model: needs a more flexible model) |
| NaiveBayes | 0.474 | 0.501 | 0.558 | 0.057 | 0.017 | 0.2 | 800 | high bias (underfits vs the best model: needs a more flexible model) |

**xor_8d.** Best final validation accuracy: HistGB (0.991). Large train-validation gap (high variance) for CART_scratch, DecisionTree_sklearn, KNN, SVM_RBF. Underfitting (high bias, far behind the best model even with all data) for LogReg_scratch, LogReg_sklearn, NaiveBayes. Still improving at the largest size: CART_scratch, DecisionTree_sklearn, KNN, LogReg_scratch, LogReg_sklearn, NaiveBayes, SVM_RBF. Most data-efficient among models within 5 points of the best (smallest share of the data needed to come within 1 point of final accuracy): HistGB (35% of the data), MLP (75% of the data).

**How to read this.** A large gap between the train and validation curves means variance (memorising noise); two curves that meet at a low value mean bias (the model class is too simple); a validation curve that is still rising means more data would help. Diagnosis rules: gap > 0.08 -> high variance; far (> 0.05) behind the best algorithm with a small gap -> high bias; last-step gain > 0.005 -> still improving. A last-step gain smaller than the fold-to-fold SD (the bands) is noise, so "still improving" on a flat curve near chance level means nothing. These are heuristics, not tests.

## B. Algorithm recommender

Input: number of rows, features, classes, minority-class share (and share of categorical features). The query is matched to the nearest benchmark datasets (standardised log-size, log-features, minority share, log-classes) and their accuracy ranks are averaged with distance weights. `python recommend_algorithm.py --help` or the Streamlit tab runs it on your data.

**small, balanced, 2 classes** (n=150, d=20, classes=2, minority=50%): Try **RandomForest** first (tree ensemble), then SVM_RBF and HistGB. Evidence: on the 3 most similar benchmark datasets (small_n: best was RandomForest, RandomForest ranked 1.0; breast_cancer: best was MLP, RandomForest ranked 6.0; wine: best was MLP, RandomForest ranked 2.0).

- Very small dataset: cross-validation estimates are noisy and rank differences are unreliable.

**large, many features, 10 classes** (n=1800, d=64, classes=10, minority=10%): Try **SVM_RBF** first (kernel (SVM)), then MLP and KNN. Evidence: on the 3 most similar benchmark datasets (digits: best was SVM_RBF, SVM_RBF ranked 1.0; multiclass_5: best was MLP, SVM_RBF ranked 3.0; imbalanced_70_30: best was RandomForest, SVM_RBF ranked 4.0).

- Imbalanced: the benchmark's rankings use accuracy; also check PR-AUC, calibration and the decision threshold (Stage 3).

**medium, imbalanced 70/30** (n=2000, d=12, classes=2, minority=30%): Try **RandomForest** first (tree ensemble), then HistGB and MLP. Evidence: on the 3 most similar benchmark datasets (imbalanced_70_30: best was RandomForest, RandomForest ranked 1.0; noisy_linear: best was RandomForest, RandomForest ranked 1.0; xor_8d: best was RandomForest, RandomForest ranked 1.0).

### Does it work? Leave-one-dataset-out check

For every benchmark dataset the recommender sees only the other 12 datasets and its pick is scored on the held-out one (scratch twins excluded; rank among 8 algorithms, 1 = best).

| method | mean_rank | mean_regret | in_top3 |
|---|---|---|---|
| always overall best | 4.346 | 0.026 | 0.385 |
| kNN meta-features (k=1) | 3.577 | 0.022 | 0.615 |
| kNN meta-features (k=3) | 3.538 | 0.018 | 0.615 |
| kNN meta-features (k=5) | 3.115 | 0.012 | 0.769 |
| random (expected) | 4.5 | 0.051 | 0.356 |

**Verdict:** the recommender is better than always picking the overall winner (mean rank 3.54 vs 4.35 with k=3, the default). Caveats: only 13 datasets, the held-out datasets overlap in type with the others (e.g. several simulated binary sets), and trying three values of k on the same 13 datasets is itself mildly optimistic. Treat the output as a benchmark-backed starting point, not a validated predictor.

## C. Limitations

### C1. Multiple-comparison risk

The statistics stage tested 45 algorithm pairs for each of 4 metrics, 180 tests in total. If no real differences existed and nothing were corrected, about 9.0 would still reach p < 0.05. Holm correction controls false positives *within one metric*, not across metrics, and the metrics are strongly correlated. Number of pairs significant per metric:

| metric | pairs | uncorrected_p_lt_005 | holm_significant |
|---|---|---|---|
| accuracy | 45 | 25 | 9 |
| f1_macro | 45 | 25 | 9 |
| pr_auc | 45 | 28 | 11 |
| ece | 45 | 10 | 2 |

Accuracy is the pre-declared primary metric; results for the other metrics are supporting evidence. A finding that survives Holm on accuracy *and* appears in the other metrics is much safer than one that does not.

### C2. Dataset-selection bias

The datasets are 4 small real sets plus 9 simulated sets whose structure I chose (XOR, circles, irrelevant features...). The ranking therefore describes this collection, not tabular data in general. Three checks of how fragile it is:

**(i) Bootstrap over datasets** (resample the 13 datasets with replacement; how often does each algorithm have the best average rank, and what is its 95% rank interval?):

| algorithm | p_best | avg_rank | rank_lo | rank_hi |
|---|---|---|---|---|
| RandomForest | 0.483 | 2.962 | 2.0 | 4.077 |
| MLP | 0.392 | 3.115 | 1.962 | 4.5 |
| SVM_RBF | 0.09 | 3.538 | 2.615 | 4.538 |
| HistGB | 0.033 | 3.731 | 2.615 | 4.962 |
| KNN | 0.002 | 4.615 | 3.461 | 5.885 |
| LogReg_sklearn | 0.0 | 6.885 | 5.615 | 8.077 |

**(ii) Real vs simulated subsets** (average accuracy rank):

| algorithm | all datasets | real datasets (4) | simulated datasets (9) |
|---|---|---|---|
| RandomForest | 2.96 | 3.75 | 2.61 |
| MLP | 3.12 | 3.0 | 3.17 |
| SVM_RBF | 3.54 | 3.5 | 3.56 |
| HistGB | 3.73 | 6.5 | 2.5 |
| KNN | 4.62 | 3.75 | 5.0 |
| LogReg_sklearn | 6.88 | 4.5 | 7.94 |
| LogReg_scratch | 6.96 | 4.25 | 8.17 |
| CART_scratch | 7.5 | 9.0 | 6.83 |
| DecisionTree_sklearn | 7.58 | 9.25 | 6.83 |
| NaiveBayes | 8.12 | 7.5 | 8.39 |

**(iii) Leave-one-dataset-out:** the overall winner after removing each dataset in turn is RandomForest (7x), MLP (6x).

The ranking depends on the dataset mix: HistGB has average rank 6.5 on the real datasets but 2.5 on the simulated ones. A different collection (e.g. OpenML-CC18) could reorder the middle of the table.

### C3. Other limitations

- **Few datasets, low power.** With 13 datasets the exact Wilcoxon test has a floor on p; non-significant means insufficient evidence, not equality.
- **One outer repeat.** `outer_repeats = 1` gives 5 outer folds per pair; fold-to-fold variance is not averaged out. Set it to 3+ in `config.json` for tighter estimates.
- **Fixed small tuning budget** (6 random configurations): fair in cost, not in potential. Algorithms with larger or more sensitive spaces (SVM, MLP, boosting) may be under-tuned.
- **Learning curves use fixed hyper-parameters** tuned at full size; small-sample curves could be better with re-tuning, so the apparent need for data is somewhat overstated for flexible models.
- **Recommender evidence is thin:** 13 datasets, all numeric, no categorical or missing-value data; see the leave-one-out check above.
- **Stage 3 uses simulated data** (fraud/rare-event and loan datasets) with planted structure, so those findings demonstrate the methods, not real-world effect sizes.
- **Statistical vs practical significance:** check the size of the accuracy difference, not only the p-value.
