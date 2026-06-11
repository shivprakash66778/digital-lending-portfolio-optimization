# Digital Lending: Portfolio Optimization

**IIT Guwahati — Consulting & Analytics Club — Summer Projects '26**

## Problem Statement

How can a digital lending institution leverage end-to-end customer and transaction data to strengthen credit risk assessment, enable early detection of delinquencies, optimize pricing and product strategies, and drive sustainable, risk-adjusted portfolio growth?

## Repository Structure

```
digital-lending-portfolio-optimization/
├── data/                          # 6 CSVs (pre-generated)
├── notebooks/                     # Jupyter notebook
├── src/
│   ├── generate_synthetic_data.py # Dataset generation
│   └── analysis_pipeline.py       # Full analysis pipeline
├── outputs/
│   ├── charts/                    # 14 PNG charts
│   ├── segment_summary.csv
│   ├── policy_impact_summary.csv
│   └── leadership_kpi_summary.csv
├── reports/
│   ├── Credit_Policy_Report.docx
│   └── Presentation_Deck.pptx
├── README.md
├── DATA_DICTIONARY.md
└── requirements.txt
```

## How to Run

```bash
pip install -r requirements.txt
python src/generate_synthetic_data.py    # ~45s
python src/analysis_pipeline.py           # ~90s
jupyter notebook notebooks/digital_lending_portfolio_analysis.ipynb
```

## Dataset Design

| Table | Records | Description |
|-------|---------|-------------|
| `customers.csv` | 25,000 | Geography, income, employment, credit score/grade |
| `loans.csv` | 30,000 | Product type, amount, tenure, interest rate, risk grade |
| `repayments.csv` | ~545K | EMI-level DPD, payment status |
| `behavioral_signals.csv` | 30,000 | Cash flow volatility, spending shock flag |
| `acquisition_channels.csv` | 30,000 | Channel, CAC, approval turnaround hours |
| `final_modeling_dataset.csv` | 30,000 | Merged + 25 engineered features (65 columns total) |

**Key design choice — delinquency ≠ default:**
- `delinquency_flag` = 1 if max DPD ≥ 30 (30+ DPD ever) → 48.76% of portfolio
- `default_flag` = 1 if max DPD ≥ 90 (90+ DPD ever) → 9.70% of portfolio

## Methodology

1. **Feature Engineering** — 25 engineered features including DPD buckets, repayment ratio, CF volatility score, credit risk score, CLV proxy, risk-adjusted margin, early warning score
2. **7-Segment Exhaustive Segmentation** — Every loan assigned to exactly one segment (total = 30,000 ✓)
3. **Leak-Free EWS Framework** — 5 signals (partial payments, CF volatility, spending shock, leverage, low discipline) — does NOT use delinquency_flag or default_flag
4. **Interpretable Modeling** — LR (AUC=0.882) + RF (AUC=0.952) using only leading indicators, no outcome leakage
5. **Policy Simulation** — 5 interventions with quantified before/after impact

## Key Findings

| Metric | Value |
|--------|-------|
| Portfolio default rate (90+ DPD) | **9.70%** (A=1.0% → E=11.5%) |
| Portfolio delinquency rate (30+ DPD) | **48.76%** |
| EWS Green / Amber / Red | 57.1% / 39.3% / 3.6% |
| Green default rate | 4.36% |
| Amber default rate | 16.46% |
| Red default rate | 20.46% |
| DSA CAC vs Referral CAC | ₹1,650 vs ₹288 (5.7×) |
| Model AUC (RF, leak-free) | 0.952 |

## Policy Recommendations & Projected Impact

| # | Policy | Impact |
|---|--------|--------|
| 1 | Reject negative-RAM high-risk applications | -16.4% default rate |
| 2 | +200bps repricing for Grade C/D | +1.45pp RAM |
| 3 | 30% tenure shortening for volatile CF | Lower LGD |
| 4 | Redirect 30% DSA budget → Referral | ~₹2.7Cr CAC savings |
| 5 | Amber proactive intervention | Arrests migration to Red |

| Metric | Baseline | Post-Policy | Change |
|--------|----------|-------------|--------|
| Default Rate (90+ DPD) | 9.70% | 8.10% | **-16.4%** |
| Delinquency Rate (30+ DPD) | 48.76% | 48.16% | -1.2% |
| Risk-Adjusted Margin | 8.54% | 9.99% | **+1.45pp** |
| Net Portfolio Value | ₹52.8Cr | ₹59.4Cr | **+₹6.6Cr** |
| Approval Rate | 100% | 97.4% | -2.6% |

## Tech Stack

`pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `jupyter`, `nbformat`

## Assumptions & Limitations

- Fully synthetic data; real bureau data would give different model AUC
- RF AUC (0.952) reflects clean synthetic structure — expect ~0.75–0.85 on real data
- Interest income simplified: (EMI × tenure) − loan amount
- No survival analysis or time-to-default modeling
- Policy impact estimated analytically; A/B test results would differ

---
*Built for IIT Guwahati Consulting & Analytics Club Summer Projects '26*
