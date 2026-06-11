# Data Dictionary

## Key Design Choice

- **`delinquency_flag`** = 1 if max DPD ≥ 30 → captures any 30+ day late payment
- **`default_flag`** = 1 if max DPD ≥ 90 → captures severe credit loss events
- These are **separate** metrics: delinquency rate (48.76%) >> default rate (9.70%)

## 1. customers.csv (25,000 records)

| Column | Type | Description |
|--------|------|-------------|
| `customer_id` | str | Unique customer identifier (CUST_000001) |
| `age` | int | Age 21–60 |
| `gender` | str | Male / Female |
| `geography` | str | City (15 Indian cities) |
| `region` | str | North/South/East/West/Central |
| `employment_type` | str | Salaried, Self-employed, Freelancer, Gig-worker, Business-owner |
| `monthly_income` | float | Monthly income proxy (INR) |
| `existing_customer` | int | Prior relationship (0/1) |
| `credit_score` | int | 300–900 composite score |
| `credit_grade` | str | A(750+) B(680-749) C(610-679) D(530-609) E(<530) |
| `bureau_history_months` | int | Bureau history length |
| `thin_file` | int | Bureau < 6 months (0/1) |
| `customer_since` | str | YYYY-MM-DD |

## 2. loans.csv (30,000 records)

| Column | Type | Description |
|--------|------|-------------|
| `loan_id` | str | LOAN_000001 |
| `customer_id` | str | FK to customers |
| `product_type` | str | Personal Loan / BNPL / SME Working Capital |
| `loan_amount` | float | Disbursed amount (INR) |
| `interest_rate` | float | Annual rate (%) |
| `tenure_months` | int | Loan tenure |
| `emi_amount` | float | Monthly EMI (INR) |
| `origination_date` | str | YYYY-MM-DD |
| `credit_grade` | str | Customer grade at origination |
| `origination_risk_grade` | str | Loan-level risk grade |
| `loan_status` | str | Active / Closed / Default |
| `default_flag` | int | Max DPD ≥ 90 (0/1) |

## 3. repayments.csv (~545K records)

| Column | Type | Description |
|--------|------|-------------|
| `repayment_id` | str | REP_0000001 |
| `loan_id` | str | FK to loans |
| `emi_number` | int | Installment number |
| `due_date` | str | YYYY-MM-DD |
| `payment_date` | str | Actual payment date (null if missed) |
| `amount_due` | float | Scheduled EMI (INR) |
| `amount_paid` | float | Actual amount paid |
| `dpd` | int | Days past due (0 = on time) |
| `payment_status` | str | On-Time / Late / Partial / Missed |

## 4. behavioral_signals.csv (30,000 records)

| Column | Type | Description |
|--------|------|-------------|
| `loan_id` | str | FK to loans |
| `avg_monthly_balance` | float | Avg bank balance (INR) |
| `cash_flow_volatility` | float | Balance CV (0–1) |
| `cash_flow_consistency` | float | Income regularity (0–1) |
| `spending_shock_flag` | int | Sudden expenditure spike (0/1) |
| `digital_engagement_score` | float | App usage (0–1) |

## 5. acquisition_channels.csv (30,000 records)

| Column | Type | Description |
|--------|------|-------------|
| `loan_id` | str | FK to loans |
| `acquisition_channel` | str | Referral / Direct App / Organic Search / Social Media / Aggregator / Paid Digital / DSA/Agent |
| `cac` | int | Customer acquisition cost (INR) |
| `approval_turnaround_hours` | int | Hours to approval |

## 6. final_modeling_dataset.csv (30,000 rows, 65 columns)

All columns from tables 1–5 merged, plus engineered features:

| Column | Description |
|--------|-------------|
| `dpd` | Alias for max_dpd |
| `max_dpd` | Max DPD across all EMIs |
| `avg_dpd` | Mean DPD |
| `repayment_ratio` | Total paid / total due (0–1) |
| `partial_payment_ratio` | % of EMIs with partial payment |
| `delinquency_flag` | **max_dpd ≥ 30** (0/1) — 48.76% rate |
| `payment_discipline_score` | % on-time EMIs |
| `cf_volatility_score` | Composite CF risk (0.6 × volatility + 0.4 × (1-consistency)) |
| `income_to_emi` | monthly_income / emi_amount |
| `credit_risk_score` | Composite risk score 0–1 |
| `total_interest_income` | (EMI × tenure) − loan amount |
| `expected_loss` | loan_amount × (1 − repayment_ratio) |
| `customer_value_proxy` | CLV estimate (INR) |
| `clv_proxy` | Alias for customer_value_proxy |
| `net_revenue` | Interest income − expected loss − CAC |
| `risk_adjusted_margin` | (Interest income − expected loss) / loan amount |
| `cac_payback_months` | CAC / monthly revenue |
| `early_warning_score` | **Leak-free** EWS (0–5): sum of 5 binary signals |
| `warning_category` | Green (0–1) / Amber (2–3) / Red (4–5) |
| `segment_name` | 7-segment classification (exhaustive, sums to 30,000) |

### EWS Signals (leak-free — no delinquency_flag or default_flag)

| Signal | Triggered When |
|--------|---------------|
| `ews_partial` | partial_payment_ratio > 10% |
| `ews_volatility` | cf_volatility_score > 0.45 |
| `ews_shock` | spending_shock_flag = 1 |
| `ews_leverage` | income_to_emi < 3× |
| `ews_low_discipline` | payment_discipline_score < 70% |

### Segments (exhaustive — sums to 30,000)

| Segment | Count | Default Rate | Strategy |
|---------|-------|-------------|----------|
| Prime Profitable | 1,072 | 0.19% | GROW |
| Growth Stable | 2,692 | 0.82% | GROW |
| Thin-file Watchlist | 5,057 | 7.18% | HOLD |
| Other / Standard Portfolio | 9,546 | 8.37% | HOLD |
| High-risk Acquired | 5,646 | 7.97% | TIGHTEN |
| Volatile Cashflow SME | 1,840 | 26.20% | TIGHTEN |
| BNPL Early Stress | 4,147 | 19.07% | EXIT |
