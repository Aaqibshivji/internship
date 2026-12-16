# Benchmark and stream evaluation report

## 1. Segmentation
K-Means, k=5, chosen from 50 bootstrap samples of 4,000 rows: mean ARI 0.995, silhouette 0.463.
k=3 was slightly more stable (0.999) with a lower silhouette (0.452). Segment details are in the segment profile document.

## 2. Detector benchmark (5 labelled ADBench datasets)
| Detector | Mean PR-AUC | Mean precision at k | Mean rank |
|---|---|---|---|
| Isolation Forest | 0.502 | 0.492 | 1.4 |
| Robust z-score | 0.548 | 0.500 | 2.6 |
| One-Class SVM | 0.383 | 0.412 | 3.2 |
| kNN distance | 0.301 | 0.318 | 3.4 |
| LOF | 0.120 | 0.168 | 5.0 |
| PCA reconstruction | 0.138 | 0.150 | 5.4 |

95% bootstrap intervals are in `benchmark_results.csv`.

## 3. Transaction stream: global vs segment-aware (validation PR-AUC)
| Method | Global | Per segment |
|---|---|---|
| Robust z-score | 0.446 | 0.881 |
| Isolation Forest | 0.170 | 0.370 |
| kNN | 0.517 | 0.865 |
| One-Class SVM | 0.507 | 0.857 |

**Production detector: per-segment robust z-score.** It had the highest validation PR-AUC and gives direct feature explanations.
Test set: PR-AUC 0.877, precision at k 0.81.

## 4. Alert fatigue (assumed 10,000 events per day)
| Threshold quantile | Alerts per day | False alarms per 1,000 | Episodes caught | Mean delay (events) |
|---|---|---|---|---|
| 0.99 | 281 | 10.9 | 60/60 | 1.2 |
| 0.995 (default) | 209 | 4.6 | 60/60 | 1.4 |
| 0.999 | 150 | 0.7 | 59/60 | 2.0 |

## 5. Streaming model and drift (Half-Space Trees)
Without drift: PR-AUC 0.946, all 30 episodes caught.

| Detector | False alarms per 1,000, before and after drift | Episodes caught after drift | Event recall after drift |
|---|---|---|---|
| Static | 28.7 to 261.9 | 14/14 | 1.000 |
| Adaptive | 10.1 to 10.8 | 14/14 | 0.839 |

## 6. Limitations
- Data is simulated, and the injected anomalies are fairly extreme, each in one feature.
- The simulator is built around segment habits, which favours per-segment detection.
- The drift threshold quantile (0.97) was chosen after comparing results against labels.
- The drift experiment uses Half-Space Trees. The production scorer does not adapt and would need periodic retraining.
- API alerts and threshold changes are held in memory and reset on restart.
