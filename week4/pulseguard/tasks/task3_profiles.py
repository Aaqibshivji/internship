"""Task 3: profile, name and statistically test the K-Means (k=5) segments."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from sklearn.cluster import KMeans

from task2_stability import FEATURES, SEED, preprocess

ACTIONS = {
    "Night Owls": "Schedule app notifications and offers for late evening.",
    "Big-Basket Shoppers": "Offer premium bundles, instalments and priority service.",
    "Frequent Online Buyers": "Enrol in a loyalty or free-delivery subscription.",
    "Lapsing Customers": "Run a win-back campaign with a time-limited discount.",
    "Everyday Regulars": "Cross-sell and use basket-size rewards to raise spend.",
}


def name_segments(med):
    """Name each cluster by the trait that sets it apart (med = medians per cluster)."""
    names, left = {}, med.copy()
    for name, col in [("Night Owls", "night_share"),
                      ("Big-Basket Shoppers", "avg_basket"),
                      ("Frequent Online Buyers", "txn_per_month"),
                      ("Lapsing Customers", "days_since_last")]:
        c = left[col].idxmax()
        names[c] = name
        left = left.drop(c)
    names[left.index[0]] = "Everyday Regulars"
    return names


def main():
    df = pd.read_csv("customers.csv")
    df["cluster"] = KMeans(5, n_init=10, random_state=SEED).fit_predict(preprocess(df))
    med = df.groupby("cluster")[FEATURES].median()
    names = name_segments(med)
    df["segment"] = df.cluster.map(names)
    df.to_csv("customers_segmented.csv", index=False)

    profile = df.groupby("segment")[FEATURES].median().round(2)
    profile.insert(0, "customers", df.segment.value_counts())
    profile.insert(1, "share_%", (100 * profile.customers / len(df)).round(1))

    tests = []
    for f in FEATURES:
        groups = {s: g[f].to_numpy() for s, g in df.groupby("segment")}
        H, p = kruskal(*groups.values())
        eps2 = H / (len(df) - 1)  # effect size, 0 to 1
        pairs = []
        for a, b in combinations(groups, 2):
            U, pp = mannwhitneyu(groups[a], groups[b])
            delta = abs(2 * U / (len(groups[a]) * len(groups[b])) - 1)  # Cliff's delta
            pairs.append((min(pp * 60, 1), delta))  # Bonferroni: 10 pairs x 6 features
        tests.append({"feature": f, "H": round(H), "p": f"{p:.1e}",
                      "epsilon_sq": round(eps2, 3),
                      "significant_pairs": f"{sum(q < 0.05 for q, _ in pairs)}/10",
                      "largest_delta": round(max(d for _, d in pairs), 3)})
    tests = pd.DataFrame(tests)

    def table(t):
        rows = [list(t.columns), ["---"] * len(t.columns)] + t.astype(str).values.tolist()
        return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in rows)

    report = ["# Segment Profiles", "",
              "Data: 120,000 simulated customers. Values are segment medians.", "",
              table(profile.reset_index()), "", "## Recommended actions", ""]
    report += [f"- **{s}:** {ACTIONS[s]}" for s in profile.index]
    report += ["", "## Do the segments differ?", "",
               "Kruskal-Wallis per feature, then pairwise Mann-Whitney with Bonferroni correction.",
               "", table(tests), "",
               "Limitation: the segments were built from these same features, so small p-values "
               "are expected. Effect sizes (epsilon squared, Cliff's delta) are more informative.", ""]
    with open("segment_profiles.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(report))
    print(profile.T.to_string())
    print()
    print(tests.to_string(index=False))


if __name__ == "__main__":
    main()
