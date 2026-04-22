# Rethinking the E-commerce Trust Gap

**What 110,000 Olist marketplace orders reveal about reviews, pricing, and customer trust.**

🔗 **Live dashboard:** <STREAMLIT_URL>  
📓 **Notebook:** [`notebooks/01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb)

---

## Executive Summary

- **Two-thirds of Olist's GMV (R$ 8.8M) flows through products with ≤4 prior reviews** — the "at-risk" trust zone.
- Counter to the common "no reviews → no trust → bad outcomes" thesis, **first buyers rate products slightly more generously** than later buyers (13.83% vs 15.10% bad-review rate, 95% CIs non-overlapping).
- Charm pricing (.99/.90 endings) independently **reduces odds of a bad review by ~11%** (p = 0.0007), but does **not** specifically compensate for missing trust signals.
- K-Means segmentation reveals four distinct buyer profiles. **2.7% of customers (High-Ticket segment) drive 20.6% of revenue** — a 7.6× Pareto concentration.
- Gradient boosting model (AUC = 0.65) identifies **prior average rating** as the single strongest predictor of bad reviews — 5× more important than any other feature.
- Closing the trust gap by 1 percentage point is estimated at **R$ 334K – R$ 1.34M annualized revenue lift** across conservative to optimistic assumptions.

## Business Problem

Marketplaces commonly assume a "trust gap": products without reviews struggle to convert and retain customers. This project tests that assumption on real Olist data and delivers a segmentation + revenue model for targeted intervention.

## Data & Methodology

- **Source:** [Olist Brazilian E-commerce Dataset (Kaggle)](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). 9 relational tables, ~100k orders, 2016-2018.
- **Scope:** 110,840 delivered order items from 96,478 unique customers across ~3,100 sellers.
- **Core engineered feature — `prior_review_count`:** Count of reviews each product had at the moment of each order, reconstructed chronologically (a time-aware trust signal).
- **Statistical methods:** chi-square independence test, Wilson 95% confidence intervals, logistic regression with interaction terms (controlling for category + price), K-Means clustering on standardized behavioral features, HistGradientBoostingClassifier for bad-review prediction.
- **Limitation:** Dataset captures post-purchase reviews only. No browse-funnel data — "trust impact" is proxied via observed post-purchase outcomes.

## Key Findings

### 1. The trust gap is real — and backwards
First buyers show a *lower* bad-review rate than later buyers (1.3pp delta, statistically significant). Likely mechanism: first-buyer selection (enthusiasts, brand fans) + seller honeymoon effort on new listings.

### 2. Charm pricing works — uniformly
Prices ending in .99 / .90 reduce odds of a bad review by ~11% across all trust levels. No interaction — charm pricing is a generalized fair-price signal, not a trust compensator.

### 3. Four clean customer segments
| Segment | % Customers | % Revenue | Avg Spend |
|---|---|---|---|
| Pioneer Buyers | 28% | 23% | R$ 114 |
| Rational Shoppers | 31% | 28% | R$ 125 |
| Deal-Sensitive Majority | 39% | 28% | R$ 100 |
| **High-Ticket Customers** | **2.7%** | **20.6%** | **R$ 1,044** |

### 4. Prior review *quality* beats review *count*
Gradient boosting feature importance: the average rating of prior reviews is 5× more important than review volume or any other feature.

### 5. Trust gap monetized
| Scenario | Low cost (R$500) | Mid (R$1,000) | High (R$2,000) |
|---|---|---|---|
| Conservative (−0.5pp) | R$ 167K | R$ 334K | R$ 669K |
| **Realistic (−1.0pp)** | R$ 334K | **R$ 669K** | R$ 1.34M |
| Optimistic (−2.0pp) | R$ 669K | R$ 1.34M | R$ 2