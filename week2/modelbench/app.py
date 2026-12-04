"""ModelBench leaderboard.   streamlit run app.py"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from modelbench import leaderboard as lb
from modelbench.datasets import load_datasets
from modelbench.recommend import benchmark_meta, recommend

ROOT = Path(__file__).resolve().parent
FILES = lb.available_files(ROOT)

st.set_page_config(page_title="ModelBench leaderboard", page_icon="📊", layout="wide")


@st.cache_data
def load(path, mtime):
    return lb.load_raw(path)


st.title("ModelBench leaderboard")
st.caption("Statistically rigorous comparison of classical ML algorithms: nested CV, fixed tuning budget, "
           "rank-based significance tests.")

if not FILES["raw"].exists():
    st.error("results/raw_results.csv not found. Run `python run_benchmark.py` first.")
    st.stop()

raw = load(str(FILES["raw"]), FILES["raw"].stat().st_mtime)
all_ds, all_alg = sorted(raw.dataset.unique()), sorted(raw.algorithm.unique())

with st.sidebar:
    st.header("Filters")
    metric = st.selectbox("Metric", lb.METRICS, format_func=lambda m: lb.LABELS[m])
    datasets = st.multiselect("Datasets", all_ds, default=all_ds)
    algorithms = st.multiselect("Algorithms", all_alg, default=all_alg)
    st.caption(("Higher" if lb.higher_is_better(metric) else "Lower") + " is better for this metric.")

if not datasets or not algorithms:
    st.warning("Select at least one dataset and one algorithm.")
    st.stop()

tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs(["Leaderboard", "By dataset", "Statistics", "Imbalance / calibration / slices / fairness",
                                                    "Run info", "Recommender", "Learning curves & limitations"])

with tab1:
    board = lb.leaderboard(raw, metric, datasets, algorithms)
    st.subheader(f"{lb.LABELS[metric]}: ranking over {len(datasets)} dataset(s)")
    st.dataframe(board.round(4), hide_index=True, use_container_width=True)
    chart = alt.Chart(board).mark_bar().encode(
        x=alt.X("avg_rank:Q", title="average rank (1 = best)"), y=alt.Y("algorithm:N", sort="x"),
        tooltip=["algorithm", "avg_rank", "mean_score", "wins"])
    st.altair_chart(chart, use_container_width=True)
    st.caption("Average rank = mean over datasets of the algorithm's rank on that dataset (ties share ranks). "
               "A lower average rank is better regardless of the metric direction. Whether rank gaps are significant is on the Statistics tab.")

with tab2:
    st.subheader("Mean score per dataset and algorithm")
    P = lb.dataset_means(raw, metric, datasets, algorithms)
    st.dataframe(P.round(4), use_container_width=True)
    ds = st.selectbox("Dataset for 95% confidence intervals (over outer folds)", datasets)
    ci = lb.fold_ci(raw, ds, metric, algorithms)
    base = alt.Chart(ci)
    st.altair_chart(base.mark_bar().encode(x=alt.X("mean:Q", title=lb.LABELS[metric]), y=alt.Y("algorithm:N", sort=None)) +
                    base.mark_errorbar().encode(x="low:Q", x2="high:Q", y=alt.Y("algorithm:N", sort=None)),
                    use_container_width=True)
    st.dataframe(ci.round(4), hide_index=True, use_container_width=True)

with tab3:
    rep = FILES["stats"] / "stats_report.md"
    if not rep.exists():
        st.info("Run `python analyze_results.py` to generate the statistics.")
    else:
        text = rep.read_text(encoding="utf-8")
        sec = lb.report_section(text, metric)
        if sec:
            st.markdown(sec)
        else:
            st.info(f"No statistical report for '{metric}' (generated for accuracy, f1_macro, pr_auc and ece).")
        cd = FILES["stats"] / f"cd_diagram_{metric}.png"
        if cd.exists():
            st.image(str(cd), caption="Critical-difference diagram: algorithms joined by a bar are NOT significantly different (Nemenyi, alpha=0.05)")
        hm = FILES["stats"] / f"rank_heatmap_{metric}.png"
        if hm.exists():
            st.image(str(hm), caption="Rank of each algorithm on each dataset")
        with st.expander("Limitations (read before quoting results)"):
            i = text.find("## Limitations")
            st.markdown(text[i:] if i >= 0 else "See stats_report.md")

with tab4:
    rep3 = FILES["stage3"] / "stage3_report.md"
    if not rep3.exists():
        st.info("Run `python run_stage3.py` to generate these analyses.")
    else:
        for kind, content in lb.split_markdown_images(rep3.read_text(encoding="utf-8")):
            if kind == "text":
                st.markdown(content)
            elif (FILES["stage3"] / content).exists():
                st.image(str(FILES["stage3"] / content))

with tab5:
    if FILES["meta"].exists():
        st.json(json.loads(FILES["meta"].read_text()))
    st.write(f"{len(raw):,} result rows | {raw.dataset.nunique()} datasets | {raw.algorithm.nunique()} algorithms")
    st.download_button("Download raw results (CSV)", raw.to_csv(index=False), "raw_results.csv", "text/csv")

with tab6:
    st.subheader("Which algorithm should I try first?")
    st.caption("Matches your dataset to the nearest benchmark datasets and averages their ranks (see Stage 5 report for how well this works).")

    @st.cache_data
    def _meta():
        return benchmark_meta(load_datasets())

    c1, c2, c3 = st.columns(3)
    n_rows = c1.number_input("Rows", min_value=20, max_value=10_000_000, value=1000, step=100)
    n_feat = c1.number_input("Features", min_value=1, max_value=100_000, value=20, step=1)
    n_cls = c2.number_input("Classes", min_value=2, max_value=100, value=2, step=1)
    minority = c2.slider("Share of the rarest class", 0.001, 0.5, 0.5)
    cat = c3.slider("Share of categorical features", 0.0, 1.0, 0.0)
    k = c3.slider("Neighbouring datasets (k)", 1, 7, 3)
    rec = recommend(raw, _meta(), dict(n_samples=int(n_rows), n_features=int(n_feat), n_classes=int(n_cls),
                                       minority_share=float(minority), pct_categorical=float(cat)), k=int(k))
    st.markdown(rec["text"])
    for note in rec["notes"]:
        st.warning(note)
    st.dataframe(rec["table"].round(3), hide_index=True, use_container_width=True)
    st.dataframe(rec["neighbours"].round(3), hide_index=True, use_container_width=True)

with tab7:
    rep5 = FILES["stage5"] / "stage5_report.md"
    if not rep5.exists():
        st.info("Run `python run_stage5.py` to generate the learning curves, recommender check and limitations.")
    else:
        for kind, content in lb.split_markdown_images(rep5.read_text(encoding="utf-8")):
            if kind == "text":
                st.markdown(content)
            elif (FILES["stage5"] / content).exists():
                st.image(str(FILES["stage5"] / content))
