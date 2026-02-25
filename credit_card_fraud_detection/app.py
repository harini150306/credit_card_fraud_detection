# app.py
# ─────────────────────────────────────────────────────────
# Streamlit Frontend for Credit Card Fraud Detection
# Fixed: use_container_width warning + feature names warning
# ─────────────────────────────────────────────────────────

import streamlit as st
import numpy as np
import pandas as pd
import joblib
import json
import os

# ── PAGE CONFIG ──────────────────────────────────────────
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="🔍",
    layout="wide"
)

# ── CUSTOM CSS ───────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 600; }
    div[data-testid="metric-container"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 12px;
    }
</style>
""", unsafe_allow_html=True)

# ── LOAD MODELS & METRICS ────────────────────────────────
@st.cache_resource
def load_models():
    lr  = joblib.load("models/logistic_regression.pkl")
    rf  = joblib.load("models/random_forest.pkl")
    scl = joblib.load("models/scaler.pkl")
    return lr, rf, scl

@st.cache_data
def load_metrics():
    with open("models/metrics.json") as f:
        return json.load(f)

# ── FEATURE NAMES (must match training order) ────────────
FEATURE_NAMES = [f"V{i}" for i in range(1, 29)] + ["scaled_Amount", "scaled_Time"]

# ── CHECK IF MODELS EXIST ────────────────────────────────
if not os.path.exists("models/random_forest.pkl"):
    st.error("⚠️ Models not found! Please run `python train_model.py` first.")
    st.stop()

lr_model, rf_model, scaler = load_models()
metrics = load_metrics()

# ── HEADER ───────────────────────────────────────────────
st.title("🔍 Credit Card Fraud Detection System")
st.markdown(
    "**ML-powered fraud detection** using **Logistic Regression** & "
    "**Random Forest** with **SMOTE** balancing"
)
st.divider()

# ── TABS ─────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "📊 Model Results",
    "🔎 Predict Transaction",
    "📖 How It Works"
])

# ════════════════════════════════════════════════════════
# TAB 1 — MODEL RESULTS
# ════════════════════════════════════════════════════════
with tab1:

    st.subheader("📊 Model Performance Comparison")

    # ── Metric cards ─────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("LR Accuracy",  f"{metrics['lr']['accuracy']}%")
    col2.metric("LR ROC-AUC",   str(metrics['lr']['auc']))
    col3.metric(
        "RF Accuracy",
        f"{metrics['rf']['accuracy']}%",
        delta=f"{round(metrics['rf']['accuracy'] - metrics['lr']['accuracy'], 2)}%"
    )
    col4.metric(
        "RF ROC-AUC",
        str(metrics['rf']['auc']),
        delta=str(round(metrics['rf']['auc'] - metrics['lr']['auc'], 4))
    )

    st.success(f"🏆 **Winner: {metrics['winner']}** based on ROC-AUC score")
    st.divider()

    # ── Dataset info + SMOTE explanation ─────────────────
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("📂 Dataset Info")
        total     = metrics['total_count']
        fraud     = metrics['fraud_count']
        legit     = total - fraud
        fraud_pct = fraud / total * 100

        st.write(f"- **Total Transactions :** {total:,}")
        st.write(f"- **Fraudulent         :** {fraud:,}")
        st.write(f"- **Legitimate         :** {legit:,}")
        st.write(f"- **Fraud Rate         :** {fraud_pct:.4f}%  ← *highly imbalanced!*")
        st.write(f"- **Training Samples   :** {metrics['train_size']:,}")
        st.write(f"- **Test Samples       :** {metrics['test_size']:,}")

    with col_b:
        st.subheader("⚖️ Why SMOTE?")
        st.info(
            "The dataset is **extremely imbalanced** — only ~0.17% of transactions are fraud.\n\n"
            "Without balancing, a model gets 99.8% accuracy by always predicting "
            "'Not Fraud' — but it **misses every fraud case!**\n\n"
            "**SMOTE** (Synthetic Minority Over-sampling Technique) generates "
            "synthetic fraud samples so both models actually learn what fraud looks like."
        )

    st.divider()

    # ── Plots ─────────────────────────────────────────────
    st.subheader("📈 Evaluation Plots")

    plot_col1, plot_col2 = st.columns(2)

    with plot_col1:
        if os.path.exists("plots/confusion_matrices.png"):
            st.image(
                "plots/confusion_matrices.png",
                caption="Confusion Matrices — LR vs Random Forest",
                width=600
            )
        if os.path.exists("plots/smote_distribution.png"):
            st.image(
                "plots/smote_distribution.png",
                caption="SMOTE Effect on Class Balance",
                width=600
            )

    with plot_col2:
        if os.path.exists("plots/roc_curves.png"):
            st.image(
                "plots/roc_curves.png",
                caption="ROC Curves — Model Comparison",
                width=600
            )
        if os.path.exists("plots/feature_importance.png"):
            st.image(
                "plots/feature_importance.png",
                caption="Top 15 Feature Importances — Random Forest",
                width=600
            )

# ════════════════════════════════════════════════════════
# TAB 2 — PREDICT A TRANSACTION
# ════════════════════════════════════════════════════════
with tab2:
    st.subheader("🔎 Predict a Single Transaction")

    st.info(
        "Enter the transaction features below. "
        "V1–V28 are **PCA-transformed anonymized features**. "
        "Use **Generate Random Transaction** to fill values instantly for demo."
    )

    col_left, col_right = st.columns([2, 1])

    with col_right:
        st.markdown("#### ⚙️ Settings")
        model_choice = st.radio(
            "Choose Model",
            ["Random Forest 🏆", "Logistic Regression"]
        )
        use_random = st.button(
            "🎲 Generate Random Transaction",
            use_container_width=True
        )
        st.caption("Fills in realistic feature values for demo purposes.")

    with col_left:
        st.markdown("#### 📝 Transaction Features")

        # ── Set default values ────────────────────────────
        if use_random:
            is_fraud_demo = np.random.choice([True, False], p=[0.3, 0.7])
            if is_fraud_demo:
                defaults = np.random.randn(28)
                defaults[0] = np.random.uniform(-5, -2)
                defaults[3] = np.random.uniform(-5, -2)
                amount_default = np.random.uniform(200, 2000)
                st.warning("⚠️ Demo: Generated with fraud-like feature values")
            else:
                defaults = np.random.randn(28) * 0.5
                amount_default = np.random.uniform(5, 200)
                st.success("✅ Demo: Generated with normal-like feature values")
        else:
            defaults = [0.0] * 28
            amount_default = 100.0

        # ── Amount input ──────────────────────────────────
        amount = st.number_input(
            "💰 Transaction Amount ($)",
            min_value=0.0,
            value=float(amount_default),
            step=0.01,
            format="%.2f"
        )

        # ── V1–V28 inputs in grid ─────────────────────────
        st.markdown("**Feature Values V1 – V28**")
        v_values = []
        cols_per_row = 4
        v_labels = [f"V{i}" for i in range(1, 29)]

        for row_start in range(0, 28, cols_per_row):
            cols = st.columns(cols_per_row)
            for col_idx, feat_idx in enumerate(
                range(row_start, min(row_start + cols_per_row, 28))
            ):
                val = cols[col_idx].number_input(
                    v_labels[feat_idx],
                    value=float(round(defaults[feat_idx], 4)),
                    format="%.4f",
                    key=f"v_{feat_idx}"
                )
                v_values.append(val)

    st.divider()

    # ── Analyze button ────────────────────────────────────
    if st.button("🔍 Analyze Transaction", type="primary"):

        # ── Scale amount using DataFrame ──────────────────
        # FIX: wrap in DataFrame to avoid feature name warning
        amount_df     = pd.DataFrame([[amount]], columns=["Amount"])
        scaled_amount = scaler.transform(amount_df)[0][0]

        # ── Build feature DataFrame (matches training) ────
        feature_values = v_values + [scaled_amount, 0.0]
        features = pd.DataFrame(
            [feature_values],
            columns=FEATURE_NAMES
        )

        # ── Predict ───────────────────────────────────────
        model     = rf_model if "Random Forest" in model_choice else lr_model
        pred      = model.predict(features)[0]
        pred_prob = model.predict_proba(features)[0]

        fraud_prob = pred_prob[1] * 100
        legit_prob = pred_prob[0] * 100

        # ── Show results ──────────────────────────────────
        st.markdown("### 🎯 Prediction Result")

        res_col1, res_col2, res_col3 = st.columns(3)
        res_col1.metric(
            "Prediction",
            "🚨 FRAUD" if pred == 1 else "✅ LEGITIMATE"
        )
        res_col2.metric("Fraud Probability",      f"{fraud_prob:.2f}%")
        res_col3.metric("Legitimate Probability", f"{legit_prob:.2f}%")

        # ── Verdict message ───────────────────────────────
        if pred == 1:
            if fraud_prob > 80:
                st.error(
                    f"🚨 **HIGH CONFIDENCE FRAUD** — {fraud_prob:.1f}% fraud probability.\n\n"
                    "This transaction should be **blocked immediately.**"
                )
            else:
                st.warning(
                    f"⚠️ **SUSPECTED FRAUD** — {fraud_prob:.1f}% fraud probability.\n\n"
                    "**Manual review recommended.**"
                )
        else:
            if legit_prob > 90:
                st.success(
                    f"✅ **TRANSACTION APPROVED** — "
                    f"{legit_prob:.1f}% confidence this is legitimate."
                )
            else:
                st.info(
                    f"🟡 **LIKELY LEGITIMATE** — {legit_prob:.1f}% confidence. "
                    "Low-level monitoring applied."
                )

        # ── Probability bar chart ─────────────────────────
        st.markdown("#### 📊 Probability Breakdown")
        prob_df = pd.DataFrame({
            "Class"          : ["✅ Legitimate", "🚨 Fraud"],
            "Probability (%)": [round(legit_prob, 2), round(fraud_prob, 2)]
        })
        st.bar_chart(prob_df.set_index("Class"))

        st.caption(
            f"Model used: **{model_choice}**  |  "
            f"Decision threshold: **50%**"
        )

# ════════════════════════════════════════════════════════
# TAB 3 — HOW IT WORKS
# ════════════════════════════════════════════════════════
with tab3:
    st.subheader("📖 How This System Works")

    st.markdown("""
    ### 🔄 Pipeline Overview
    ```
    Raw Data → Preprocessing → SMOTE → Train Models → Evaluate → Predict
    ```
    ---

    ### 1️⃣ Dataset
    The **Kaggle Credit Card Fraud dataset** contains 284,807 real transactions
    made by European cardholders in September 2013.
    Features V1–V28 are **PCA-transformed** (anonymized for privacy).
    Only `Amount` and `Time` are original features.

    ---

    ### 2️⃣ Preprocessing
    - `Amount` and `Time` are **scaled** using StandardScaler (mean=0, std=1)
    - V1–V28 are already normalized from PCA transformation
    - Scaling prevents large-valued features from dominating the model

    ---

    ### 3️⃣ Handling Imbalance with SMOTE

    | | Before SMOTE | After SMOTE |
    |---|---|---|
    | **Not Fraud** | ~284,315 | ~227,451 |
    | **Fraud** | ~492 | ~227,451 |

    SMOTE creates **synthetic fraud samples** by interpolating between
    existing fraud cases. This prevents the model from ignoring fraud entirely.

    ⚠️ **Important:** SMOTE is applied ONLY on training data, never on test data.

    ---

    ### 4️⃣ Models

    **Logistic Regression**
    - Simple, fast, and interpretable
    - Good baseline model
    - Works well when data is linearly separable

    **Random Forest 🏆**
    - Ensemble of 100 decision trees
    - Handles non-linear fraud patterns better
    - More robust and usually higher accuracy
    - Provides feature importance scores

    ---

    ### 5️⃣ Evaluation Metrics

    | Metric | Why it matters for fraud detection |
    |---|---|
    | **Accuracy** | Overall correctness — misleading on imbalanced data |
    | **Precision** | Of all predicted frauds, how many were real fraud? |
    | **Recall** | Of all real frauds, how many did we catch? ← **most important** |
    | **F1 Score** | Balance between Precision and Recall |
    | **ROC-AUC** | Model's ability to distinguish fraud vs legit across all thresholds |

    > 💡 **For fraud detection, Recall is king.**
    > Missing a fraud is far more costly than a false alarm.

    ---

    ### 🧪 Viva Key Points
    - **SMOTE** prevents class imbalance bias in training
    - **Random Forest** outperforms Logistic Regression because fraud patterns are non-linear
    - **ROC-AUC** is a better metric than accuracy for imbalanced data
    - **V1–V28** come from PCA transformation for privacy preservation
    - **Recall** is the most important metric — we want to catch all fraud
    - **.pkl files** store trained models so the app never needs to retrain
    """)

# ── FOOTER ───────────────────────────────────────────────
st.divider()
st.caption(
    "Built with Python · Scikit-learn · Streamlit · SMOTE  |  "
    "Credit Card Fraud Detection — BE CSE Final Year Project"
)