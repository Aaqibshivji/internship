# ModelBench Stage 3: imbalance, calibration, thresholds, slices, fairness

## A. Imbalance, thresholds and calibration

Cost matrix: missed positive = **50**, false alarm = **1**. Cost-optimal threshold for a *calibrated* probability: 1/(1+50) = **0.0196**. Split: train 50% | calibration 15% | validation 15% | test 20%, stratified; 5 seeds, mean ± std on the test part. Resampling touches the training part only, calibrators use the calibration part only, thresholds are chosen on validation only.

### fraud_1_in_100  (n=60,000, positives=628, imbalance 1:95)

**Four imbalance strategies** (cost is per 1,000 test cases; 'best thr' = threshold chosen on validation):

| strategy | pr_auc | roc_auc | cost_at_0_5 | cost_at_best_thr | best_thr | recall | precision |
|---|---|---|---|---|---|---|---|
| baseline | 0.714 ± 0.037 | 0.959 ± 0.014 | 247.567 ± 27.320 | 101.233 ± 14.256 | 0.041 ± 0.008 | 0.854 ± 0.025 | 0.273 ± 0.043 |
| class_weight | 0.549 ± 0.051 | 0.960 ± 0.013 | 127.833 ± 15.408 | 113.650 ± 18.193 | 0.682 ± 0.030 | 0.856 ± 0.034 | 0.194 ± 0.024 |
| smote | 0.556 ± 0.050 | 0.960 ± 0.013 | 117.267 ± 16.436 | 114.967 ± 15.039 | 0.682 ± 0.078 | 0.848 ± 0.033 | 0.214 ± 0.051 |
| undersample | 0.551 ± 0.042 | 0.959 ± 0.011 | 134.850 ± 14.282 | 113.033 ± 15.037 | 0.664 ± 0.022 | 0.865 ± 0.022 | 0.178 ± 0.017 |


Best PR-AUC: **baseline**. Lowest expected cost at its validated threshold: **baseline**. Threshold moving alone cut the baseline's cost by a factor of **2.4** (0.5 -> validated threshold).

![cost curves](imbalance_fraud_1_in_100.png)

**Calibration before/after** (Brier and equal-mass-bin ECE of the positive-class probability; 'theory thr' = cost at the 1/(1+FN/FP) rule, which is only right if probabilities are calibrated):

| model | method | brier | ece | pr_auc | cost_at_theory_thr | cost_at_best_thr |
|---|---|---|---|---|---|---|
| LogReg | raw | 0.0048 ± 0.0003 | 0.0011 ± 0.0004 | 0.7140 ± 0.0370 | 118.4333 ± 17.1783 | 101.2333 ± 14.2555 |
| LogReg | platt | 0.0048 ± 0.0003 | 0.0013 ± 0.0007 | 0.7140 ± 0.0370 | 117.3333 ± 15.4477 | 101.2333 ± 14.2555 |
| LogReg | isotonic | 0.0048 ± 0.0003 | 0.0014 ± 0.0008 | 0.6775 ± 0.0229 | 104.2833 ± 14.0511 | 104.0000 ± 14.0543 |
| LogReg+SMOTE | raw | 0.0486 ± 0.0030 | 0.1026 ± 0.0064 | 0.5562 ± 0.0501 | 495.5167 ± 38.7866 | 114.9667 ± 15.0390 |
| LogReg+SMOTE | platt | 0.0063 ± 0.0005 | 0.0016 ± 0.0003 | 0.5562 ± 0.0501 | 111.0667 ± 12.7745 | 114.9667 ± 15.0390 |
| LogReg+SMOTE | isotonic | 0.0064 ± 0.0005 | 0.0016 ± 0.0007 | 0.5255 ± 0.0487 | 113.4167 ± 16.1347 | 114.0333 ± 16.9990 |
| RandomForest | raw | 0.0044 ± 0.0003 | 0.0030 ± 0.0003 | 0.8515 ± 0.0290 | 92.1667 ± 12.7822 | 64.1833 ± 16.0868 |
| RandomForest | platt | 0.0034 ± 0.0001 | 0.0010 ± 0.0002 | 0.8515 ± 0.0290 | 72.2667 ± 6.1233 | 64.1833 ± 16.0868 |
| RandomForest | isotonic | 0.0033 ± 0.0003 | 0.0009 ± 0.0001 | 0.8240 ± 0.0299 | 63.6833 ± 15.1343 | 62.4167 ± 14.3315 |
| NaiveBayes | raw | 0.0202 ± 0.0014 | 0.0289 ± 0.0031 | 0.1783 ± 0.0228 | 288.2333 ± 13.8385 | 241.4000 ± 18.5690 |
| NaiveBayes | platt | 0.0095 ± 0.0002 | 0.0024 ± 0.0010 | 0.1783 ± 0.0228 | 244.7833 ± 19.7197 | 241.4000 ± 18.5690 |
| NaiveBayes | isotonic | 0.0095 ± 0.0002 | 0.0019 ± 0.0006 | 0.1455 ± 0.0210 | 251.0000 ± 12.1221 | 245.2833 ± 22.6912 |


ECE raw -> Platt -> isotonic: LogReg: 0.0011 -> 0.0013 -> 0.0014; LogReg+SMOTE: 0.1026 -> 0.0016 -> 0.0016; NaiveBayes: 0.0289 -> 0.0024 -> 0.0019; RandomForest: 0.0030 -> 0.0010 -> 0.0009.

### rare_event_1_in_55  (n=60,000, positives=1,137, imbalance 1:52)

**Four imbalance strategies** (cost is per 1,000 test cases; 'best thr' = threshold chosen on validation):

| strategy | pr_auc | roc_auc | cost_at_0_5 | cost_at_best_thr | best_thr | recall | precision |
|---|---|---|---|---|---|---|---|
| baseline | 0.611 ± 0.025 | 0.908 ± 0.011 | 595.367 ± 21.640 | 278.567 ± 13.696 | 0.038 ± 0.017 | 0.782 ± 0.041 | 0.186 ± 0.065 |
| class_weight | 0.499 ± 0.042 | 0.922 ± 0.008 | 270.233 ± 23.100 | 270.650 ± 25.662 | 0.536 ± 0.033 | 0.826 ± 0.038 | 0.130 ± 0.015 |
| smote | 0.490 ± 0.041 | 0.922 ± 0.008 | 270.400 ± 19.160 | 268.733 ± 15.030 | 0.534 ± 0.028 | 0.825 ± 0.030 | 0.133 ± 0.011 |
| undersample | 0.489 ± 0.047 | 0.921 ± 0.010 | 273.983 ± 14.669 | 273.100 ± 16.402 | 0.582 ± 0.053 | 0.809 ± 0.036 | 0.146 ± 0.027 |


Best PR-AUC: **baseline**. Lowest expected cost at its validated threshold: **smote**. Threshold moving alone cut the baseline's cost by a factor of **2.1** (0.5 -> validated threshold).

![cost curves](imbalance_rare_event_1_in_55.png)

**Calibration before/after** (Brier and equal-mass-bin ECE of the positive-class probability; 'theory thr' = cost at the 1/(1+FN/FP) rule, which is only right if probabilities are calibrated):

| model | method | brier | ece | pr_auc | cost_at_theory_thr | cost_at_best_thr |
|---|---|---|---|---|---|---|
| LogReg | raw | 0.0108 ± 0.0004 | 0.0030 ± 0.0007 | 0.6110 ± 0.0249 | 286.8833 ± 12.5820 | 278.5667 ± 13.6955 |
| LogReg | platt | 0.0108 ± 0.0004 | 0.0028 ± 0.0008 | 0.6110 ± 0.0249 | 287.5333 ± 10.1966 | 278.5667 ± 13.6955 |
| LogReg | isotonic | 0.0107 ± 0.0005 | 0.0020 ± 0.0005 | 0.5770 ± 0.0284 | 279.6833 ± 22.8863 | 277.0667 ± 16.5507 |
| LogReg+SMOTE | raw | 0.0896 ± 0.0042 | 0.1881 ± 0.0106 | 0.4897 ± 0.0407 | 822.8167 ± 26.3428 | 268.7333 ± 15.0301 |
| LogReg+SMOTE | platt | 0.0127 ± 0.0006 | 0.0020 ± 0.0007 | 0.4897 ± 0.0407 | 270.5667 ± 15.6697 | 268.7333 ± 15.0301 |
| LogReg+SMOTE | isotonic | 0.0128 ± 0.0006 | 0.0022 ± 0.0005 | 0.4532 ± 0.0387 | 276.0167 ± 14.2592 | 275.7500 ± 15.0498 |
| RandomForest | raw | 0.0063 ± 0.0001 | 0.0044 ± 0.0005 | 0.8711 ± 0.0153 | 146.7667 ± 13.8174 | 117.9000 ± 23.3710 |
| RandomForest | platt | 0.0053 ± 0.0002 | 0.0017 ± 0.0006 | 0.8711 ± 0.0153 | 117.6667 ± 18.2221 | 117.9000 ± 23.3710 |
| RandomForest | isotonic | 0.0052 ± 0.0001 | 0.0015 ± 0.0003 | 0.8512 ± 0.0188 | 112.5000 ± 24.2881 | 112.6167 ± 25.2689 |
| NaiveBayes | raw | 0.0123 ± 0.0005 | 0.0021 ± 0.0005 | 0.5321 ± 0.0234 | 243.6000 ± 17.6319 | 251.9000 ± 28.0027 |
| NaiveBayes | platt | 0.0124 ± 0.0005 | 0.0022 ± 0.0009 | 0.5321 ± 0.0234 | 240.3000 ± 22.8265 | 251.9000 ± 28.0027 |
| NaiveBayes | isotonic | 0.0125 ± 0.0005 | 0.0018 ± 0.0004 | 0.4940 ± 0.0259 | 241.4667 ± 23.3728 | 240.1833 ± 24.2651 |


ECE raw -> Platt -> isotonic: LogReg: 0.0030 -> 0.0028 -> 0.0020; LogReg+SMOTE: 0.1881 -> 0.0020 -> 0.0022; NaiveBayes: 0.0021 -> 0.0022 -> 0.0018; RandomForest: 0.0044 -> 0.0017 -> 0.0015.

## B. Slice-based error analysis (loan-default model: logistic regression)

Loan data: 20,000 rows, default rate 14.0%. Split: train 50% | **discovery (validation) 25%** | **replication (test) 25%**. Overall test log-loss 0.3625, AUC 0.729. Slices are 1- and 2-feature subgroups (numeric features in quartiles); ranked by the 95%-CI lower bound of the log-loss excess over the rest; min support 150 rows; BH-corrected.

Tested 418 slices. The 3 worst *distinct* slices:

| slice | rows | error rate | error rest | logloss | logloss rest | excess (disc.) | q (BH) | excess (TEST) | p (TEST) |
|---|---|---|---|---|---|---|---|---|---|
| age <=32 AND income <=2.856e+04 | 314 | 0.4936 | 0.1148 | 0.7956 | 0.3309 | 0.4646 | 0.0000 | 0.4528 | 0.0000 |
| credit_years <=3.9 AND late_payments >1 | 635 | 0.2961 | 0.1157 | 0.5669 | 0.3300 | 0.2369 | 0.0000 | 0.1796 | 0.0000 |
| debt_ratio >0.4613 AND purpose business | 175 | 0.2743 | 0.1337 | 0.5362 | 0.3537 | 0.1824 | 0.0000 | 0.2063 | 0.0000 |


**Fix experiments** (trained on train only, scored on the untouched test part; lower is better):

| fix | overall logloss | slice 1 logloss | slice 2 logloss | slice 3 logloss |
|---|---|---|---|---|
| baseline logistic regression | 0.3625 | 0.7893 | 0.5171 | 0.5610 |
| + slice indicator features | 0.3504 | 0.6541 | 0.5024 | 0.5330 |
| upweight slice rows x3 | 0.3696 | 0.7047 | 0.5082 | 0.5754 |
| gradient boosting | 0.3459 | 0.6844 | 0.4635 | 0.4814 |


- Slice 1 (age <=32 AND income <=2.856e+04): best fix = **+ slice indicator features**, log-loss 0.789 -> 0.654 (+17%) -> FIXABLE.
- Slice 2 (credit_years <=3.9 AND late_payments >1): best fix = **gradient boosting**, log-loss 0.517 -> 0.463 (+10%) -> FIXABLE.
- Slice 3 (debt_ratio >0.4613 AND purpose business): best fix = **gradient boosting**, log-loss 0.561 -> 0.481 (+14%) -> FIXABLE.

*Caveat:* a high-loss slice is not automatically fixable. When a slice's true default rate is near 50% or its labels are noisy, even a perfect model has high log-loss there. Compare to the best achievable (gradient boosting) before promising a fix.

*Ground truth of the simulation (revealed after the analysis):* planted weaknesses were (1) young AND low income (an interaction a linear model cannot express), (2) business loans with a large loan-to-income ratio, (3) region E, which has extra label noise. Compare them with the discovered slices: a weakness that is small or noisy may not rank in the top 3, which is realistic.

![slices](slices.png)

## C. Fairness check (Fairlearn)

Positive prediction = *flagged high-risk (loan denied)*. `sex` and `age_band` are **not** model features; income, credit history and age are proxies. Baseline = one global threshold maximising balanced accuracy on validation; mitigators are fitted on validation; all numbers on test. Difference = max over groups minus min over groups (0 = perfectly fair on that criterion).

### Sensitive attribute: `sex`

Gaps and accuracy:

| method | demographic_parity_diff | equalized_odds_diff | accuracy | balanced_accuracy |
|---|---|---|---|---|
| baseline (one global threshold) | 0.0582 | 0.1279 | 0.6750 | 0.6895 |
| ThresholdOptimizer: equalized odds | 0.0015 | 0.0171 | 0.7494 | 0.6836 |
| ThresholdOptimizer: demographic parity | 0.0158 | 0.0437 | 0.7522 | 0.6948 |


Per-group metrics, baseline model:

| sex | selection_rate | TPR | FPR | accuracy | precision |
|---|---|---|---|---|---|
| female | 0.4129 | 0.7668 | 0.3478 | 0.6700 | 0.2885 |
| male | 0.3547 | 0.6390 | 0.3143 | 0.6799 | 0.2242 |


Equalized-odds difference 0.128 -> 0.017 with ThresholdOptimizer, at a balanced-accuracy change of -0.006. Mitigation redistributes errors between groups; it does not remove the proxy effect, needs the sensitive attribute at prediction time (often not allowed), and its randomised decisions can themselves be contested. Treat it as a measurement and a trade-off, not a certificate of fairness.

### Sensitive attribute: `age_band`

Gaps and accuracy:

| method | demographic_parity_diff | equalized_odds_diff | accuracy | balanced_accuracy |
|---|---|---|---|---|
| baseline (one global threshold) | 0.4180 | 0.3662 | 0.6750 | 0.6895 |
| ThresholdOptimizer: equalized odds | 0.0222 | 0.0914 | 0.5964 | 0.5887 |
| ThresholdOptimizer: demographic parity | 0.0404 | 0.1535 | 0.6070 | 0.6398 |


Per-group metrics, baseline model:

| age_band | selection_rate | TPR | FPR | accuracy | precision |
|---|---|---|---|---|---|
| 30-49 | 0.3230 | 0.5696 | 0.2939 | 0.6917 | 0.1859 |
| 50+ | 0.2688 | 0.5426 | 0.2426 | 0.7386 | 0.1765 |
| <30 | 0.6868 | 0.9088 | 0.5925 | 0.5569 | 0.3944 |


Equalized-odds difference 0.366 -> 0.091 with ThresholdOptimizer, at a balanced-accuracy change of -0.101. Mitigation redistributes errors between groups; it does not remove the proxy effect, needs the sensitive attribute at prediction time (often not allowed), and its randomised decisions can themselves be contested. Treat it as a measurement and a trade-off, not a certificate of fairness.
