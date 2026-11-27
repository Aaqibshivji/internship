# Dataset Profile: reference

## 1. Dataset Overview

- File: `reference.csv`
- Rows: 20,000
- Columns: 8
- Duplicate rows: 0
- Memory usage: 1.63 MB

## 2. Column Information

| Column | Data Type | Missing | Missing % | Unique |
|---|---|---:|---:|---:|
| age | int64 | 0 | 0.00% | 63 |
| income | float64 | 0 | 0.00% | 17762 |
| tenure_months | float64 | 0 | 0.00% | 72 |
| num_orders | int64 | 0 | 0.00% | 16 |
| avg_basket | float64 | 0 | 0.00% | 7359 |
| country | str | 0 | 0.00% | 5 |
| device | str | 0 | 0.00% | 3 |
| plan | str | 0 | 0.00% | 3 |

## 3. Numerical Summary

|       |       age |   income |   tenure_months |   num_orders |   avg_basket |
|:------|----------:|---------:|----------------:|-------------:|-------------:|
| count | 20000     |  20000   |       20000     |    20000     |    20000     |
| mean  |    40.015 |  55307.1 |          27.318 |        4.01  |       39.644 |
| std   |    11.589 |  29682.6 |          17.81  |        2.005 |       26.102 |
| min   |    18     |   6534   |           1     |        0     |        2.81  |
| 25%   |    32     |  35007   |          13     |        3     |       22.18  |
| 50%   |    40     |  48616.5 |          23.5   |        4     |       33.09  |
| 75%   |    48     |  67985.8 |          37     |        5     |       49.612 |
| max   |    80     | 443821   |          72     |       16     |      371.4   |

## 4. Categorical Summary

### country

| country        |   count |
|:---------------|--------:|
| Pakistan       |    6138 |
| India          |    4908 |
| United States  |    4047 |
| United Kingdom |    2894 |
| Germany        |    2013 |

### device

| device   |   count |
|:---------|--------:|
| mobile   |   11109 |
| desktop  |    6905 |
| tablet   |    1986 |

### plan

| plan     |   count |
|:---------|--------:|
| basic    |    9907 |
| standard |    6061 |
| premium  |    4032 |

## 5. Data Quality Summary

- Total missing values: 0
- Overall missing percentage: 0.00%
- Duplicate rows: 0

## 6. Notes

This report provides an initial statistical profile. It does not replace domain-specific validation or a data contract.