# Dataset Profile: test

## 1. Dataset Overview

- File: `test.csv`
- Rows: 3,705
- Columns: 13
- Duplicate rows: 0
- Memory usage: 0.52 MB

## 2. Column Information

| Column | Data Type | Missing | Missing % | Unique |
|---|---|---:|---:|---:|
| record_id | int64 | 0 | 0.00% | 3705 |
| customer_id | int64 | 0 | 0.00% | 3542 |
| tenure_months | int64 | 0 | 0.00% | 72 |
| monthly_charges | float64 | 0 | 0.00% | 2851 |
| support_tickets_90d | int64 | 0 | 0.00% | 9 |
| avg_session_minutes | float64 | 0 | 0.00% | 698 |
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
| count |     3705    |       3705    |        3705     |          3705     |              3705     |              3705     |             3705     |  3705     |
| mean  |     7102.11 |       6043.91 |          27.63  |            70.239 |                 1.614 |                45.037 |                0.385 |     0.377 |
| std   |     4140.32 |       3460.41 |          17.938 |            22.254 |                 1.28  |                15.069 |                0.487 |     0.485 |
| min   |        1    |          1    |           1     |            15     |                 0     |                 2     |                0     |     0     |
| 25%   |     3515    |       3142    |          14     |            54.77  |                 1     |                35     |                0     |     0     |
| 50%   |     7066    |       5948    |          24     |            70.51  |                 1     |                44.6   |                0     |     0     |
| 75%   |    10639    |       9052    |          37     |            85.24  |                 2     |                55.5   |                1     |     1     |
| max   |    14399    |      11998    |          72     |           140     |                 8     |                94.4   |                1     |     1     |

## 4. Categorical Summary

### plan

| plan     |   count |
|:---------|--------:|
| basic    |    1703 |
| standard |    1289 |
| premium  |     713 |

### country

| country        |   count |
|:---------------|--------:|
| Canada         |     645 |
| United Kingdom |     641 |
| India          |     622 |
| United States  |     609 |
| Germany        |     599 |
| Pakistan       |     589 |

### payment_method

| payment_method   |   count |
|:-----------------|--------:|
| card             |    2040 |
| bank_transfer    |     949 |
| wallet           |     716 |

### signup_date

| signup_date   |   count |
|:--------------|--------:|
| 2019-06-30    |     142 |
| 2023-12-30    |     101 |
| 2023-10-30    |     101 |
| 2023-11-30    |      98 |
| 2024-03-30    |      96 |
| 2024-06-30    |      94 |
| 2024-04-30    |      93 |
| 2023-05-30    |      91 |
| 2024-09-30    |      90 |
| 2024-08-30    |      90 |

### last_activity_date

| last_activity_date   |   count |
|:---------------------|--------:|
| 2025-06-26           |      67 |
| 2025-06-17           |      50 |
| 2025-06-05           |      47 |
| 2025-06-24           |      45 |
| 2025-06-20           |      42 |
| 2025-06-27           |      42 |
| 2025-06-07           |      42 |
| 2025-07-14           |      42 |
| 2025-06-14           |      41 |
| 2025-06-04           |      41 |

## 5. Data Quality Summary

- Total missing values: 0
- Overall missing percentage: 0.00%
- Duplicate rows: 0

## 6. Notes

This report provides an initial statistical profile. It does not replace domain-specific validation or a data contract.