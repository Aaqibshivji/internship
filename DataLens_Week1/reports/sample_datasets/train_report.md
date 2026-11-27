# Dataset Profile: train

## 1. Dataset Overview

- File: `train.csv`
- Rows: 10,695
- Columns: 13
- Duplicate rows: 0
- Memory usage: 1.49 MB

## 2. Column Information

| Column | Data Type | Missing | Missing % | Unique |
|---|---|---:|---:|---:|
| record_id | int64 | 0 | 0.00% | 10695 |
| customer_id | int64 | 0 | 0.00% | 9400 |
| tenure_months | int64 | 0 | 0.00% | 72 |
| monthly_charges | float64 | 0 | 0.00% | 5574 |
| support_tickets_90d | int64 | 0 | 0.00% | 9 |
| avg_session_minutes | float64 | 0 | 0.00% | 814 |
| plan | str | 0 | 0.00% | 3 |
| country | str | 0 | 0.00% | 6 |
| payment_method | str | 0 | 0.00% | 3 |
| signup_date | str | 0 | 0.00% | 72 |
| final_invoice_sent | int64 | 0 | 0.00% | 2 |
| last_activity_date | str | 0 | 0.00% | 150 |
| churned | int64 | 0 | 0.00% | 2 |

## 3. Numerical Summary

|       |   record_id |   customer_id |   tenure_months |   monthly_charges |   support_tickets_90d |   avg_session_minutes |   final_invoice_sent |   churned |
|:------|------------:|--------------:|----------------:|------------------:|----------------------:|----------------------:|---------------------:|----------:|
| count |    10695    |      10695    |       10695     |         10695     |             10695     |             10695     |            10695     | 10695     |
| mean  |     7234.59 |       5970.55 |          27.502 |            70.204 |                 1.601 |                44.893 |                0.383 |     0.378 |
| std   |     4162.5  |       3469.14 |          18.051 |            21.823 |                 1.267 |                15.043 |                0.486 |     0.485 |
| min   |        3    |          1    |           1     |            15     |                 0     |                 2     |                0     |     0     |
| 25%   |     3636    |       2945.5  |          13     |            55.255 |                 1     |                34.9   |                0     |     0     |
| 50%   |     7238    |       5975    |          23     |            70.04  |                 1     |                44.7   |                0     |     0     |
| 75%   |    10841.5  |       8982    |          38     |            85     |                 2     |                55     |                1     |     1     |
| max   |    14400    |      12000    |          72     |           140     |                 8     |               105.4   |                1     |     1     |

## 4. Categorical Summary

### plan

| plan     |   count |
|:---------|--------:|
| basic    |    4791 |
| standard |    3782 |
| premium  |    2122 |

### country

| country        |   count |
|:---------------|--------:|
| Canada         |    1856 |
| Pakistan       |    1798 |
| Germany        |    1779 |
| United Kingdom |    1773 |
| United States  |    1760 |
| India          |    1729 |

### payment_method

| payment_method   |   count |
|:-----------------|--------:|
| card             |    5830 |
| bank_transfer    |    2648 |
| wallet           |    2217 |

### signup_date

| signup_date   |   count |
|:--------------|--------:|
| 2019-06-30    |     434 |
| 2024-06-30    |     309 |
| 2023-12-30    |     285 |
| 2023-08-30    |     284 |
| 2024-05-30    |     282 |
| 2024-02-29    |     278 |
| 2023-11-30    |     276 |
| 2024-08-30    |     266 |
| 2024-03-30    |     265 |
| 2024-04-30    |     263 |

### last_activity_date

| last_activity_date   |   count |
|:---------------------|--------:|
| 2025-06-12           |     133 |
| 2025-06-29           |     128 |
| 2025-06-05           |     125 |
| 2025-06-25           |     124 |
| 2025-06-04           |     121 |
| 2025-06-27           |     121 |
| 2025-06-11           |     121 |
| 2025-06-01           |     121 |
| 2025-06-17           |     120 |
| 2025-06-16           |     116 |

## 5. Data Quality Summary

- Total missing values: 0
- Overall missing percentage: 0.00%
- Duplicate rows: 0

## 6. Notes

This report provides an initial statistical profile. It does not replace domain-specific validation or a data contract.