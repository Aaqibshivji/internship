# ModelBench: a statistically rigorous algorithm comparison suite
app:https://internship-c7p3dmpdcovhmvuq7eblfm.streamlit.app/
Fair comparison of classical ML algorithms across many datasets, with conclusions backed by statistics
(Week 2 project, Code Room Hub ML internship). **All 5 stages done (runner, statistics, imbalance/calibration/slices/fairness, leaderboard/MLflow/Docker/CI, learning curves/recommender/limitations).**

## Quick start
```bash
pip install -r requirements.txt
python -m pytest -q                 # verification tests (from-scratch models vs scikit-learn, metrics, runner)
python run_benchmark.py --quick     # 3 small datasets, fast sanity run (~1 min)
python run_benchmark.py             # full benchmark from config.json; resumable - re-run to continue
```
Results: `results/raw_results.csv` (one row per outer fold) and `results/run_metadata.json` (config + versions).

## Method
| Item | Choice |
|---|---|
| Algorithms (10) | LogReg (sklearn), **LogReg (from scratch)**, **CART (from scratch)**, Decision Tree (sklearn), KNN, SVM-RBF, Naive Bayes, Random Forest, HistGradientBoosting, MLP |
| Datasets (13) | 4 real (iris, wine, breast cancer, digits) + 9 simulated with known structure (linear, noisy, moons, circles, irrelevant features, imbalance, multiclass, XOR, tiny-n) |
| Evaluation | **Nested CV**: outer `RepeatedStratifiedKFold` for the estimate, inner stratified k-fold inside the outer-train part for tuning. Identical outer splits for every algorithm (paired comparison). |
| Tuning budget | The same number of random-search configurations (`budget` in `config.json`) for every algorithm |
| Search spaces | Per dataset: e.g. KNN's k is capped by training size, SVM gamma scales with 1/n_features |
| Metrics | accuracy, macro-F1, PR-AUC, log-loss, top-label ECE, tuning time, refit time, inference ms per 1000 rows |
| Reproducibility | fixed seeds, config in `config.json`, library versions saved with every run |

## Stage 2 and 3 commands
```bash
python analyze_results.py            # statistics -> results/stats/stats_report.md (+ CD diagrams)
python run_stage3.py --quick         # ~1 min sanity run
python run_stage3.py                 # full run (~2-5 min) -> results/stage3/stage3_report.md
```
Stage 3 uses two simulated rare-event datasets (1:95 and 1:52), a cost matrix (FN=50, FP=1, changeable with
`--cost-fn/--cost-fp`), four imbalance strategies, Platt/isotonic calibration on held-out data, a loan-default
dataset for slice analysis, and a Fairlearn check on `sex` and `age_band`.

## Stage 4 commands
```bash
streamlit run app.py                                   # leaderboard: filters by dataset, metric, algorithm
python log_to_mlflow.py                                # log results to MLflow (sqlite:///mlflow.db)
mlflow ui --backend-store-uri sqlite:///mlflow.db      # open http://127.0.0.1:5000
docker build -t modelbench . && docker run -p 8501:8501 modelbench   # then open http://localhost:8501
```
CI (`.github/workflows/ci.yml`) runs the tests, a quick benchmark smoke run and a Docker build on every push.

## Stage 5 commands
```bash
python run_stage5.py --quick         # ~1 min sanity run
python run_stage5.py                 # learning curves (3 datasets) + recommender check + limitations -> results/stage5/stage5_report.md
python recommend_algorithm.py --n 5000 --d 20 --classes 2 --minority 0.05     # which algorithm to try first
python recommend_algorithm.py --csv mydata.csv --target label                 # from your own file
```
The Streamlit app has a **Recommender** tab and a **Learning curves & limitations** tab.

## Layout
```
config.json            experiment configuration
run_benchmark.py       command-line entry point
modelbench/            datasets.py scratch.py algorithms.py metrics.py runner.py stats.py
                       analysis_data.py imbalance.py slices.py fairness.py stage3.py
                       learning.py recommend.py sensitivity.py stage5.py
tests/                 pytest verification tests
results/               raw_results.csv, run_metadata.json   (generated)
```

## Roadmap
- [x] Stage 1: nested-CV runner, from-scratch algorithms, metrics, tests
- [x] Stage 2: statistics (Friedman, Nemenyi/Wilcoxon-Holm, bootstrap CIs, critical-difference diagram)
- [x] Stage 3: imbalance / calibration / threshold analyses, slice analysis, Fairlearn check
- [x] Stage 4: Streamlit leaderboard, MLflow tracking, Dockerfile, GitHub Actions
- [x] Stage 5: learning curves, algorithm recommender, limitations section
