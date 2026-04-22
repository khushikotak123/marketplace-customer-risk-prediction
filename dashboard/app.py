import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(
    page_title="E-commerce Trust Gap",
    page_icon="🛒",
    layout="wide"
)

@st.cache_data
def load_data():
    master = pd.read_parquet('data/processed/master.parquet')
    segments = pd.read_parquet('data/processed/customer_segments.parquet')
    return master, segments

master, segments = load_data()

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", [
    "1. The Problem",
    "2. Trust & Satisfaction",
    "3. Customer Segments",
    "4. Impact & Recommendations"
])
st.sidebar.markdown("---")
st.sidebar.markdown("**Data:** Olist (Brazil) — 110k delivered orders, 2016-2018")
st.sidebar.markdown("**Currency:** Brazilian Reais (R$)")

# =========================
# Page 1: The Problem
# =========================
if page == "1. The Problem":
    st.title("Rethinking the E-commerce Trust Gap")
    st.subheader("What 110,000 Olist marketplace orders reveal about reviews, pricing, and customer trust")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Orders analyzed", f"{master['order_id'].nunique():,}")
    col2.metric("Unique products", f"{master['product_id'].nunique():,}")
    col3.metric("Unique customers", f"{master['customer_id'].nunique():,}")
    col4.metric("Total GMV", f"R$ {master['price'].sum()/1e6:.1f}M")

    st.markdown("---")
    st.markdown("## The setup")
    st.markdown("""
    Most marketplaces assume a **trust gap**: products without reviews struggle to sell because buyers fear the unknown.
    This project tests that assumption on real Olist data by reconstructing what every buyer saw at their moment of purchase.
    """)

    st.markdown("## Where does order volume sit on the trust spectrum?")
    trust_order = ['0_reviews (no trust)', '1-4_reviews (low trust)',
                   '5-19_reviews (moderate)', '20+_reviews (high trust)']
    trust_counts = master['trust_bucket'].value_counts(normalize=True).reindex(trust_order) * 100
    fig = px.bar(
        x=trust_counts.index, y=trust_counts.values,
        labels={'x': 'Trust level at purchase', 'y': '% of orders'},
        title='60% of orders happen with ≤4 prior reviews',
        color=trust_counts.index,
        color_discrete_sequence=['#d62728', '#ff7f0e', '#ffbb78', '#2ca02c']
    )
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.info("**Key insight:** Two-thirds of Olist GMV flows through low-trust products. This is the 'at-risk' revenue we need to understand.")

# =========================
# Page 2: Trust & Satisfaction
# =========================
elif page == "2. Trust & Satisfaction":
    st.title("Does missing trust hurt customer satisfaction?")
    st.markdown("Hypothesis: low-trust purchases → more regret. Let's check.")

    reviewed = master[master['review_score'].notna()].copy()
    reviewed['is_bad'] = (reviewed['review_score'] <= 2).astype(int)

    trust_order = ['0_reviews (no trust)', '1-4_reviews (low trust)',
                   '5-19_reviews (moderate)', '20+_reviews (high trust)']

    col1, col2 = st.columns(2)
    with col1:
        avg_score = reviewed.groupby('trust_bucket')['review_score'].mean().reindex(trust_order)
        fig = px.bar(x=avg_score.index, y=avg_score.values,
                     labels={'x': '', 'y': 'Avg review score'},
                     title='Average review score by trust level',
                     color=avg_score.index,
                     color_discrete_sequence=['#d62728', '#ff7f0e', '#ffbb78', '#2ca02c'])
        fig.update_yaxes(range=[0, 5])
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        bad_rate = reviewed.groupby('trust_bucket')['is_bad'].mean().reindex(trust_order) * 100
        fig = px.bar(x=bad_rate.index, y=bad_rate.values,
                     labels={'x': '', 'y': 'Bad review rate (%)'},
                     title='% of 1-2 star reviews by trust level',
                     color=bad_rate.index,
                     color_discrete_sequence=['#d62728', '#ff7f0e', '#ffbb78', '#2ca02c'])
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.warning("""
    **Counter-intuitive finding:** Products with **zero** prior reviews have the *lowest* bad-review rate (13.83%).
    The pattern is the opposite of what the trust-gap hypothesis predicts. Likely explanation:
    a first-buyer 'honeymoon' effect — first buyers are often enthusiasts who rate more generously.
    """)

    st.markdown("### Statistical rigor")
    st.markdown("""
    - Chi-square test: p < 0.0001 (difference is statistically significant)
    - Effect size: ~1.3 percentage points (small but real)
    - 95% CI for 0-review bucket (13.46% - 14.21%) does not overlap with any other bucket
    """)

# =========================
# Page 3: Segments
# =========================
elif page == "3. Customer Segments":
    st.title("Who are Olist's customers?")
    st.markdown("K-Means clustering on standardized behavioral features produced four distinct segments:")

    seg_summary = segments.groupby('segment_name').agg(
        n_customers=('customer_id', 'count'),
        total_revenue=('total_spend', 'sum'),
        avg_spend=('total_spend', 'mean'),
        avg_zero_trust=('pct_zero_trust', 'mean'),
        avg_charm=('pct_charm', 'mean'),
        avg_review=('avg_review_score', 'mean')
    ).reset_index()
    seg_summary['pct_customers'] = seg_summary['n_customers'] / seg_summary['n_customers'].sum() * 100
    seg_summary['pct_revenue'] = seg_summary['total_revenue'] / seg_summary['total_revenue'].sum() * 100

    col1, col2 = st.columns(2)
    with col1:
        fig = px.pie(seg_summary, values='n_customers', names='segment_name',
                     title='Customer share by segment')
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.pie(seg_summary, values='total_revenue', names='segment_name',
                     title='Revenue share by segment')
        st.plotly_chart(fig, use_container_width=True)

    st.error("""
    **Pareto finding:** High-Ticket Customers are just **2.7% of customers** but drive
    **20.6% of revenue** — a **7.6× concentration**.
    Any initiative affecting this group has outsized impact.
    """)

    st.markdown("### Segment profiles")
    display_cols = ['segment_name', 'pct_customers', 'pct_revenue',
                    'avg_spend', 'avg_zero_trust', 'avg_charm', 'avg_review']
    display_df = seg_summary[display_cols].round(2).rename(columns={
        'segment_name': 'Segment', 'pct_customers': '% Customers',
        'pct_revenue': '% Revenue', 'avg_spend': 'Avg spend (R$)',
        'avg_zero_trust': '% zero-trust buys', 'avg_charm': '% charm-priced',
        'avg_review': 'Avg review given'
    })
    st.dataframe(display_df, use_container_width=True)

# =========================
# Page 4: Impact & Recommendations
# =========================
else:
    st.title("What's the trust gap worth — and what to do?")

    st.markdown("## Revenue concentration by trust level")
    rev_by_trust = master.groupby('trust_bucket')['price'].sum()
    trust_order = ['0_reviews (no trust)', '1-4_reviews (low trust)',
                   '5-19_reviews (moderate)', '20+_reviews (high trust)']
    rev_by_trust = rev_by_trust.reindex(trust_order)
    fig = px.bar(x=rev_by_trust.index, y=rev_by_trust.values/1e6,
                 labels={'x': 'Trust level', 'y': 'GMV (R$ Millions)'},
                 title='Two-thirds of GMV (R$ 8.8M) is in the at-risk trust zone',
                 color=rev_by_trust.index,
                 color_discrete_sequence=['#d62728', '#ff7f0e', '#ffbb78', '#2ca02c'])
    fig.update_layout(showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("## Interactive sensitivity model")
    st.markdown("Adjust the sliders to see how your assumptions map to projected revenue lift.")

    col1, col2 = st.columns(2)
    with col1:
        pp_reduction = st.slider(
            "Reduction in bad-review rate (percentage points)",
            0.1, 3.0, 1.0, step=0.1
        ) / 100
    with col2:
        cost_per_bad = st.slider(
            "Cost per prevented bad review (R$)",
            100, 3000, 1000, step=100
        )

    at_risk_orders = master[master['trust_bucket'].isin([
        '0_reviews (no trust)', '1-4_reviews (low trust)'
    ])].shape[0]
    n_bad_prevented = at_risk_orders * pp_reduction
    revenue_lift = n_bad_prevented * cost_per_bad
    annualized = revenue_lift / 2  # data spans ~2 years

    col1, col2, col3 = st.columns(3)
    col1.metric("At-risk orders", f"{at_risk_orders:,}")
    col2.metric("Bad reviews prevented", f"{int(n_bad_prevented):,}")
    col3.metric("Annualized revenue lift", f"R$ {annualized:,.0f}")

    st.markdown("---")
    st.markdown("## Recommendations by segment")
    st.markdown("""
    - **Pioneer Buyers (28%):** Early-access badges, thank-you gestures on 0-review purchases. Reward the seeding behavior.
    - **Rational Shoppers (31%):** Invest in review quality (verified badges, post-delivery prompts). Discount campaigns are wasted — they ignore charm pricing.
    - **Deal-Sensitive Majority (39%):** A/B test bundles and charm-priced promos — largest upside segment.
    - **High-Ticket Customers (2.7%):** Concierge service, white-glove returns. 7.6× revenue concentration — highest retention ROI.
    """)