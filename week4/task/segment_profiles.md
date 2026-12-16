# Segment Profiles

Data: 120,000 simulated customers. Values are segment medians.

| segment | customers | share_% | monthly_spend | txn_per_month | avg_basket | days_since_last | online_share | night_share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Big-Basket Shoppers | 14422 | 12.0 | 1074.58 | 6.0 | 179.33 | 19.99 | 0.55 | 0.07 |
| Everyday Regulars | 41330 | 34.4 | 202.92 | 8.03 | 25.27 | 9.92 | 0.25 | 0.05 |
| Frequent Online Buyers | 21721 | 18.1 | 498.84 | 25.09 | 20.01 | 3.99 | 0.85 | 0.15 |
| Lapsing Customers | 30454 | 25.4 | 88.92 | 3.03 | 29.4 | 44.64 | 0.3 | 0.08 |
| Night Owls | 12073 | 10.1 | 422.44 | 12.02 | 35.18 | 7.9 | 0.8 | 0.6 |

## Recommended actions

- **Big-Basket Shoppers:** Offer premium bundles, instalments and priority service.
- **Everyday Regulars:** Cross-sell and use basket-size rewards to raise spend.
- **Frequent Online Buyers:** Enrol in a loyalty or free-delivery subscription.
- **Lapsing Customers:** Run a win-back campaign with a time-limited discount.
- **Night Owls:** Schedule app notifications and offers for late evening.

## Do the segments differ?

Kruskal-Wallis per feature, then pairwise Mann-Whitney with Bonferroni correction.

| feature | H | p | epsilon_sq | significant_pairs | largest_delta |
| --- | --- | --- | --- | --- | --- |
| monthly_spend | 87682 | 0.0e+00 | 0.731 | 10/10 | 1.0 |
| txn_per_month | 95801 | 0.0e+00 | 0.798 | 10/10 | 1.0 |
| avg_basket | 53284 | 0.0e+00 | 0.444 | 10/10 | 1.0 |
| days_since_last | 89257 | 0.0e+00 | 0.744 | 10/10 | 0.999 |
| online_share | 87618 | 0.0e+00 | 0.73 | 10/10 | 0.999 |
| night_share | 50594 | 0.0e+00 | 0.422 | 10/10 | 1.0 |

Limitation: the segments were built from these same features, so small p-values are expected. Effect sizes (epsilon squared, Cliff's delta) are more informative.
