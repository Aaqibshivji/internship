# ModelBench statistical report

Source: `results/raw_results.csv` - 13 datasets, 10 algorithms, 5 outer folds each.

## accuracy  (higher is better; 13 datasets, 10 algorithms)

Friedman chi2 = 55.45 (p = 1.00e-08); Iman-Davenport F(9,108) = 10.81 (p = 7.81e-12). **H0 rejected**: the algorithms do not all perform equally, so post-hoc tests are justified.

### Average ranks (bootstrap 95% CI over datasets)
| algorithm | avg_rank | rank_95%_CI | mean_accuracy | wins |
|---|---|---|---|---|
| RandomForest | 2.96 | [2.00, 4.08] | 0.9189 | 5 |
| MLP | 3.12 | [1.96, 4.50] | 0.9152 | 4 |
| SVM_RBF | 3.54 | [2.62, 4.54] | 0.9047 | 2 |
| HistGB | 3.73 | [2.62, 4.96] | 0.9176 | 1 |
| KNN | 4.62 | [3.46, 5.88] | 0.8846 | 2 |
| LogReg_sklearn | 6.88 | [5.62, 8.08] | 0.8040 | 0 |
| LogReg_scratch | 6.96 | [5.54, 8.31] | 0.8034 | 0 |
| CART_scratch | 7.50 | [6.73, 8.35] | 0.8605 | 0 |
| DecisionTree_sklearn | 7.58 | [6.65, 8.46] | 0.8607 | 0 |
| NaiveBayes | 8.12 | [7.19, 9.00] | 0.8348 | 0 |

### Nemenyi critical difference: CD = 3.757 (q = 3.164, alpha = 0.05)
Groups that are **not** significantly different:
- RandomForest, MLP, SVM_RBF, HistGB, KNN
- SVM_RBF, HistGB, KNN, LogReg_sklearn, LogReg_scratch
- KNN, LogReg_sklearn, LogReg_scratch, CART_scratch, DecisionTree_sklearn, NaiveBayes

### Pairwise Wilcoxon signed-rank + Holm (45 comparisons)
With N = 13 datasets the smallest possible raw p is 0.00024, so only near-unanimous wins survive Holm.

Significant pairs (Holm p < 0.05):
- RandomForest better than CART_scratch: mean difference 0.0584 (accuracy), Holm p = 0.0110
- RandomForest better than DecisionTree_sklearn: mean difference 0.0583 (accuracy), Holm p = 0.0110
- HistGB better than DecisionTree_sklearn: mean difference 0.0570 (accuracy), Holm p = 0.0210
- HistGB better than CART_scratch: mean difference 0.0571 (accuracy), Holm p = 0.0210
- SVM_RBF better than NaiveBayes: mean difference 0.0698 (accuracy), Holm p = 0.0210
- RandomForest better than NaiveBayes: mean difference 0.0841 (accuracy), Holm p = 0.0293
- MLP better than DecisionTree_sklearn: mean difference 0.0545 (accuracy), Holm p = 0.0381
- MLP better than CART_scratch: mean difference 0.0547 (accuracy), Holm p = 0.0381
- MLP better than NaiveBayes: mean difference 0.0804 (accuracy), Holm p = 0.0381

### Best algorithm (RandomForest) against each other algorithm (Holm over 9 comparisons)
*mean_diff = best minus other in raw metric units; W/T/L = datasets where the best algorithm wins/ties/loses.*

| vs | mean_diff | W/T/L (best) | raw_p | holm_p | significant |
|---|---|---|---|---|---|
| CART_scratch | +0.0584 | 13/0/0 | 0.0002 | 0.0022 | YES |
| DecisionTree_sklearn | +0.0583 | 13/0/0 | 0.0002 | 0.0022 | YES |
| HistGB | +0.0013 | 7/1/5 | 1.0000 | 1.0000 | no |
| KNN | +0.0343 | 8/1/4 | 0.1099 | 0.4395 | no |
| LogReg_scratch | +0.1155 | 11/1/1 | 0.0024 | 0.0122 | YES |
| LogReg_sklearn | +0.1149 | 12/0/1 | 0.0017 | 0.0103 | YES |
| MLP | +0.0037 | 6/0/7 | 0.8926 | 1.0000 | no |
| NaiveBayes | +0.0841 | 12/0/1 | 0.0007 | 0.0051 | YES |
| SVM_RBF | +0.0143 | 8/0/5 | 0.3054 | 0.9163 | no |

## f1_macro  (higher is better; 13 datasets, 10 algorithms)

Friedman chi2 = 55.69 (p = 8.99e-09); Iman-Davenport F(9,108) = 10.90 (p = 6.40e-12). **H0 rejected**: the algorithms do not all perform equally, so post-hoc tests are justified.

### Average ranks (bootstrap 95% CI over datasets)
| algorithm | avg_rank | rank_95%_CI | mean_f1_macro | wins |
|---|---|---|---|---|
| MLP | 2.92 | [1.92, 4.08] | 0.9141 | 4 |
| RandomForest | 2.92 | [2.00, 4.00] | 0.9175 | 4 |
| SVM_RBF | 3.54 | [2.62, 4.54] | 0.9032 | 2 |
| HistGB | 3.92 | [2.62, 5.38] | 0.9162 | 1 |
| KNN | 4.62 | [3.38, 5.92] | 0.8832 | 2 |
| LogReg_scratch | 7.08 | [5.62, 8.38] | 0.7984 | 0 |
| LogReg_sklearn | 7.08 | [5.81, 8.27] | 0.7990 | 0 |
| CART_scratch | 7.38 | [6.58, 8.27] | 0.8584 | 0 |
| DecisionTree_sklearn | 7.62 | [6.73, 8.50] | 0.8585 | 0 |
| NaiveBayes | 7.92 | [6.92, 8.85] | 0.8320 | 0 |

### Nemenyi critical difference: CD = 3.757 (q = 3.164, alpha = 0.05)
Groups that are **not** significantly different:
- MLP, RandomForest, SVM_RBF, HistGB, KNN
- SVM_RBF, HistGB, KNN, LogReg_scratch, LogReg_sklearn
- HistGB, KNN, LogReg_scratch, LogReg_sklearn, CART_scratch, DecisionTree_sklearn
- KNN, LogReg_scratch, LogReg_sklearn, CART_scratch, DecisionTree_sklearn, NaiveBayes

### Pairwise Wilcoxon signed-rank + Holm (45 comparisons)
With N = 13 datasets the smallest possible raw p is 0.00024, so only near-unanimous wins survive Holm.

Significant pairs (Holm p < 0.05):
- RandomForest better than CART_scratch: mean difference 0.0592 (f1_macro), Holm p = 0.0110
- RandomForest better than DecisionTree_sklearn: mean difference 0.0590 (f1_macro), Holm p = 0.0110
- MLP better than NaiveBayes: mean difference 0.0821 (f1_macro), Holm p = 0.0110
- HistGB better than CART_scratch: mean difference 0.0578 (f1_macro), Holm p = 0.0205
- HistGB better than DecisionTree_sklearn: mean difference 0.0577 (f1_macro), Holm p = 0.0205
- MLP better than CART_scratch: mean difference 0.0558 (f1_macro), Holm p = 0.0293
- MLP better than DecisionTree_sklearn: mean difference 0.0556 (f1_macro), Holm p = 0.0293
- RandomForest better than NaiveBayes: mean difference 0.0855 (f1_macro), Holm p = 0.0293
- SVM_RBF better than NaiveBayes: mean difference 0.0712 (f1_macro), Holm p = 0.0293

### Best algorithm (MLP) against each other algorithm (Holm over 9 comparisons)
*mean_diff = best minus other in raw metric units; W/T/L = datasets where the best algorithm wins/ties/loses.*

| vs | mean_diff | W/T/L (best) | raw_p | holm_p | significant |
|---|---|---|---|---|---|
| CART_scratch | +0.0558 | 12/0/1 | 0.0007 | 0.0059 | YES |
| DecisionTree_sklearn | +0.0556 | 12/0/1 | 0.0007 | 0.0059 | YES |
| HistGB | -0.0020 | 8/0/5 | 0.8394 | 1.0000 | no |
| KNN | +0.0310 | 10/0/3 | 0.0327 | 0.1309 | no |
| LogReg_scratch | +0.1158 | 11/0/2 | 0.0061 | 0.0305 | YES |
| LogReg_sklearn | +0.1151 | 11/0/2 | 0.0046 | 0.0278 | YES |
| NaiveBayes | +0.0821 | 13/0/0 | 0.0002 | 0.0022 | YES |
| RandomForest | -0.0034 | 7/0/6 | 0.8926 | 1.0000 | no |
| SVM_RBF | +0.0109 | 8/0/5 | 0.3757 | 1.0000 | no |

## pr_auc  (higher is better; 13 datasets, 10 algorithms)

Friedman chi2 = 64.17 (p = 2.10e-10); Iman-Davenport F(9,108) = 14.57 (p = 3.35e-15). **H0 rejected**: the algorithms do not all perform equally, so post-hoc tests are justified.

### Average ranks (bootstrap 95% CI over datasets)
| algorithm | avg_rank | rank_95%_CI | mean_pr_auc | wins |
|---|---|---|---|---|
| MLP | 2.12 | [1.38, 3.00] | 0.9503 | 7 |
| RandomForest | 3.31 | [2.15, 4.54] | 0.9496 | 3 |
| HistGB | 3.54 | [2.62, 4.54] | 0.9488 | 1 |
| SVM_RBF | 3.73 | [2.85, 4.69] | 0.9414 | 2 |
| KNN | 5.92 | [5.08, 6.85] | 0.9149 | 0 |
| LogReg_sklearn | 6.00 | [4.69, 7.31] | 0.8434 | 0 |
| LogReg_scratch | 6.46 | [4.92, 7.81] | 0.8415 | 1 |
| NaiveBayes | 6.77 | [5.62, 7.85] | 0.8806 | 0 |
| CART_scratch | 8.35 | [7.62, 9.08] | 0.8516 | 0 |
| DecisionTree_sklearn | 8.81 | [7.88, 9.58] | 0.8473 | 0 |

### Nemenyi critical difference: CD = 3.757 (q = 3.164, alpha = 0.05)
Groups that are **not** significantly different:
- MLP, RandomForest, HistGB, SVM_RBF
- RandomForest, HistGB, SVM_RBF, KNN, LogReg_sklearn, LogReg_scratch, NaiveBayes
- KNN, LogReg_sklearn, LogReg_scratch, NaiveBayes, CART_scratch, DecisionTree_sklearn

### Pairwise Wilcoxon signed-rank + Holm (45 comparisons)
With N = 13 datasets the smallest possible raw p is 0.00024, so only near-unanimous wins survive Holm.

Significant pairs (Holm p < 0.05):
- HistGB better than CART_scratch: mean difference 0.0972 (pr_auc), Holm p = 0.0110
- MLP better than CART_scratch: mean difference 0.0987 (pr_auc), Holm p = 0.0110
- RandomForest better than CART_scratch: mean difference 0.0979 (pr_auc), Holm p = 0.0110
- SVM_RBF better than CART_scratch: mean difference 0.0898 (pr_auc), Holm p = 0.0110
- HistGB better than DecisionTree_sklearn: mean difference 0.1015 (pr_auc), Holm p = 0.0110
- MLP better than DecisionTree_sklearn: mean difference 0.1030 (pr_auc), Holm p = 0.0110
- RandomForest better than DecisionTree_sklearn: mean difference 0.1022 (pr_auc), Holm p = 0.0110
- SVM_RBF better than DecisionTree_sklearn: mean difference 0.0941 (pr_auc), Holm p = 0.0110
- MLP better than KNN: mean difference 0.0355 (pr_auc), Holm p = 0.0110
- MLP better than NaiveBayes: mean difference 0.0698 (pr_auc), Holm p = 0.0110
- HistGB better than LogReg_scratch: mean difference 0.1073 (pr_auc), Holm p = 0.0427

### Best algorithm (MLP) against each other algorithm (Holm over 9 comparisons)
*mean_diff = best minus other in raw metric units; W/T/L = datasets where the best algorithm wins/ties/loses.*

| vs | mean_diff | W/T/L (best) | raw_p | holm_p | significant |
|---|---|---|---|---|---|
| CART_scratch | +0.0987 | 13/0/0 | 0.0002 | 0.0022 | YES |
| DecisionTree_sklearn | +0.1030 | 13/0/0 | 0.0002 | 0.0022 | YES |
| HistGB | +0.0015 | 10/0/3 | 0.2734 | 0.5469 | no |
| KNN | +0.0355 | 13/0/0 | 0.0002 | 0.0022 | YES |
| LogReg_scratch | +0.1088 | 11/0/2 | 0.0024 | 0.0122 | YES |
| LogReg_sklearn | +0.1070 | 12/0/1 | 0.0024 | 0.0122 | YES |
| NaiveBayes | +0.0698 | 13/0/0 | 0.0002 | 0.0022 | YES |
| RandomForest | +0.0008 | 8/0/5 | 0.8394 | 0.8394 | no |
| SVM_RBF | +0.0089 | 9/1/3 | 0.1763 | 0.5288 | no |

## ece  (lower is better; 13 datasets, 10 algorithms)

Friedman chi2 = 22.58 (p = 7.22e-03); Iman-Davenport F(9,108) = 2.87 (p = 4.49e-03). **H0 rejected**: the algorithms do not all perform equally, so post-hoc tests are justified.

### Average ranks (bootstrap 95% CI over datasets)
| algorithm | avg_rank | rank_95%_CI | mean_ece | wins |
|---|---|---|---|---|
| HistGB | 3.31 | [2.46, 4.15] | 0.0482 | 2 |
| MLP | 3.85 | [2.31, 5.54] | 0.0554 | 5 |
| SVM_RBF | 4.00 | [2.54, 5.62] | 0.0515 | 3 |
| LogReg_sklearn | 5.46 | [3.85, 7.00] | 0.0616 | 1 |
| NaiveBayes | 5.62 | [3.92, 7.31] | 0.0850 | 1 |
| KNN | 6.00 | [4.69, 7.31] | 0.0763 | 0 |
| LogReg_scratch | 6.38 | [4.92, 7.85] | 0.0734 | 0 |
| RandomForest | 6.62 | [5.31, 7.85] | 0.0915 | 0 |
| DecisionTree_sklearn | 6.85 | [5.38, 8.15] | 0.0882 | 1 |
| CART_scratch | 6.92 | [5.77, 8.00] | 0.0865 | 0 |

### Nemenyi critical difference: CD = 3.757 (q = 3.164, alpha = 0.05)
Groups that are **not** significantly different:
- HistGB, MLP, SVM_RBF, LogReg_sklearn, NaiveBayes, KNN, LogReg_scratch, RandomForest, DecisionTree_sklearn, CART_scratch

### Pairwise Wilcoxon signed-rank + Holm (45 comparisons)
With N = 13 datasets the smallest possible raw p is 0.00024, so only near-unanimous wins survive Holm.

Significant pairs (Holm p < 0.05):
- HistGB better than KNN: mean difference 0.0281 (ece), Holm p = 0.0220
- HistGB better than CART_scratch: mean difference 0.0383 (ece), Holm p = 0.0322

### Best algorithm (HistGB) against each other algorithm (Holm over 9 comparisons)
*mean_diff = best minus other in raw metric units (negative = best has the LOWER, i.e. better, value); W/T/L = datasets where the best algorithm wins/ties/loses.*

| vs | mean_diff | W/T/L (best) | raw_p | holm_p | significant |
|---|---|---|---|---|---|
| CART_scratch | -0.0383 | 12/0/1 | 0.0007 | 0.0059 | YES |
| DecisionTree_sklearn | -0.0400 | 11/0/2 | 0.0017 | 0.0120 | YES |
| KNN | -0.0281 | 12/0/1 | 0.0005 | 0.0044 | YES |
| LogReg_scratch | -0.0253 | 10/0/3 | 0.0061 | 0.0366 | YES |
| LogReg_sklearn | -0.0134 | 9/0/4 | 0.0942 | 0.2827 | no |
| MLP | -0.0072 | 6/0/7 | 0.4973 | 0.9946 | no |
| NaiveBayes | -0.0368 | 8/0/5 | 0.0574 | 0.2295 | no |
| RandomForest | -0.0433 | 11/0/2 | 0.0134 | 0.0671 | no |
| SVM_RBF | -0.0034 | 8/0/5 | 0.8394 | 0.9946 | no |

## Limitations (read before quoting any result)
- **Multiple comparisons.** Each metric involves k(k-1)/2 pairwise tests. Holm controls the family-wise error rate within one
  metric, but analysing several metrics multiplies the number of opportunities for a false positive. Treat the primary metric
  (accuracy) as confirmatory and the others as supporting evidence.
- **Dataset selection bias.** Conclusions apply to *these* datasets only (a curated mix of 4 real and 9 simulated sets). Rankings can
  change on other collections (e.g. OpenML-CC18); the simulated sets were designed with known structure (XOR, circles...) which
  favours flexible models. The tests also treat datasets as independent draws from a population of problems, which they are not.
- **Few datasets, low power.** With N datasets the exact Wilcoxon test cannot give p smaller than 2/2^N, and Holm multiplies it by
  up to k(k-1)/2. Non-significant does **not** mean equal - only that the evidence is insufficient.
- **Nested CV estimates are noisy.** Per-dataset scores average a small number of outer folds; the rank tests ignore fold variance
  (see summary_by_dataset.csv for per-dataset 95% t-intervals).
- **Fixed tuning budget.** All algorithms got the same number of random-search configurations. That is fair in cost, not in
  potential: algorithms with larger or more sensitive search spaces (SVM, MLP, boosting) may be disadvantaged.
- **Statistical vs practical significance.** Check the mean difference as well as the p-value.
