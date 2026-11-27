# Data contract

48 checks over 3 tables. `error` checks fail the pipeline; `warn` checks are reported only.

| # | Table.column | Check | Kind | Severity | Rule |
|---|---|---|---|---|---|
| 1 | customers.customer_id | `not_null` | completeness | error | customer_id is never missing |
| 2 | customers.customer_id | `is_number` | type | error | customer_id is numeric (no strings) |
| 3 | customers.customer_id | `unique` | uniqueness | error | customer_id is unique (primary key) |
| 4 | customers.customer_id | `positive` | range | error | customer_id >= 1 |
| 5 | customers.name | `clean_text` | format | error | name is non-empty with no leading/trailing spaces |
| 6 | customers.email | `valid_format` | format | error | email looks like name@domain.tld |
| 7 | customers.email | `unique` | uniqueness | error | email is unique per customer |
| 8 | customers.email | `null_rate` | completeness | error | at most 10% of emails missing |
| 9 | customers.age | `is_number` | type | error | age is numeric (no strings like 'twenty') |
| 10 | customers.age | `range_18_100` | range | error | age between 18 and 100 |
| 11 | customers.age | `null_rate` | completeness | error | at most 10% of ages missing |
| 12 | customers.country | `allowed_values` | domain | error | country is one of ['United States', 'United Kingdom', 'Pakistan', 'Germany', 'India', 'Canada'] |
| 13 | customers.segment | `allowed_values` | domain | error | segment is one of ['bronze', 'silver', 'gold'] |
| 14 | customers.signup_date | `iso_format` | format | error | signup_date is a real YYYY-MM-DD date |
| 15 | customers.signup_date | `business_window` | business | error | signup between 2020-01-01 and the reference date (no future signups) |
| 16 | customers.signup_date | `null_rate` | completeness | error | at most 5% of signup dates missing |
| 17 | orders.order_id | `not_null` | completeness | error | order_id is never missing |
| 18 | orders.order_id | `unique` | uniqueness | error | order_id is unique (primary key) |
| 19 | orders.customer_id | `exists_in_customers` | referential | error | every order's customer_id exists in customers |
| 20 | orders.product_category | `allowed_values` | domain | error | category is one of ['Electronics', 'Fashion', 'Home', 'Toys', 'Grocery'] |
| 21 | orders.product_category | `exists_in_products` | referential | error | order category exists in products.category |
| 22 | orders.quantity | `is_number` | type | error | quantity is numeric |
| 23 | orders.quantity | `integer_valued` | type | error | quantity is a whole number |
| 24 | orders.quantity | `range_1_100` | range | error | quantity between 1 and 100 |
| 25 | orders.quantity | `null_rate` | completeness | error | at most 10% of quantities missing |
| 26 | orders.unit_price | `is_number` | type | error | unit_price is numeric |
| 27 | orders.unit_price | `range_0_10000` | range | error | unit_price > 0 and <= 10,000 |
| 28 | orders.unit_price | `null_rate` | completeness | error | at most 10% of prices missing |
| 29 | orders.status | `allowed_values` | domain | error | status is one of ['pending', 'shipped', 'delivered', 'cancelled'] |
| 30 | orders.order_date | `iso_format` | format | error | order_date is a real YYYY-MM-DD date |
| 31 | orders.order_date | `business_window` | business | error | orders between 2023-01-01 and the reference date (no future orders) |
| 32 | orders.order_date | `null_rate` | completeness | error | at most 5% of order dates missing |
| 33 | orders.quantity | `line_total_max` | business | error | quantity x unit_price <= 50,000 per order line |
| 34 | orders.order_date | `not_before_signup` | business | warn | order is not dated before the customer signed up (WARNING only) |
| 35 | products.product_id | `not_null` | completeness | error | product_id is never missing |
| 36 | products.product_id | `unique` | uniqueness | error | product_id is unique (primary key) |
| 37 | products.product_id | `pattern` | format | error | product_id looks like P0000 |
| 38 | products.product_name | `clean_text` | format | error | product_name is non-empty with no stray spaces |
| 39 | products.category | `allowed_values` | domain | error | category is one of ['Electronics', 'Fashion', 'Home', 'Toys', 'Grocery'] |
| 40 | products.price | `is_number` | type | error | price is numeric (no '$' strings) |
| 41 | products.price | `range_0_10000` | range | error | price > 0 and <= 10,000 |
| 42 | products.price | `null_rate` | completeness | error | at most 10% of prices missing |
| 43 | products.stock | `integer_valued` | type | error | stock is a whole number |
| 44 | products.stock | `non_negative` | range | error | stock >= 0 |
| 45 | products.rating | `range_1_5` | range | error | rating between 1 and 5 |
| 46 | products.rating | `one_decimal` | format | error | rating has at most one decimal place |
| 47 | products.rating | `null_rate` | completeness | error | at most 10% of ratings missing |
| 48 | products.weight_kg | `range_0_50` | range | error | weight > 0 and <= 50 kg |
