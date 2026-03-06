"""
MSIS 522 HW1: Data Center Water Risk Prediction
Streamlit App - The Complete Data Science Workflow

Author: Taashi M.
Course: MSIS 522 Advanced Machine Learning, University of Washington
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import json
import shap
from pathlib import Path
from infographic_html import INFOGRAPHICS

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Data Center Water Risk Predictor",
    page_icon="💧",
    layout="wide",
)

# Paths (relative for Streamlit Cloud deployment)
DATA_PATH = Path("data/datacenter_water.csv")
MODEL_DIR = Path("models")
FIG_DIR = Path("figures")

# ---------------------------------------------------------------------------
# Load artifacts
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_models():
    models = {}
    for name in ['logistic_regression', 'decision_tree', 'random_forest', 'xgboost']:
        path = MODEL_DIR / f'{name}.joblib'
        if path.exists():
            models[name] = joblib.load(path)
    return models

@st.cache_resource
def load_preprocessing():
    scaler = joblib.load(MODEL_DIR / 'scaler.joblib')
    label_encoders = joblib.load(MODEL_DIR / 'label_encoders.joblib')
    feature_names = joblib.load(MODEL_DIR / 'feature_names.joblib')
    return scaler, label_encoders, feature_names

@st.cache_data
def load_metadata():
    with open(MODEL_DIR / 'metadata.json', 'r') as f:
        return json.load(f)

@st.cache_data
def load_test_data():
    return joblib.load(MODEL_DIR / 'test_data.joblib')

@st.cache_data
def load_shap_artifacts():
    shap_vals = joblib.load(MODEL_DIR / 'shap_values.joblib')
    expected_val = joblib.load(MODEL_DIR / 'shap_expected_value.joblib')
    return shap_vals, expected_val

@st.cache_data
def load_feature_stats():
    return joblib.load(MODEL_DIR / 'feature_stats.joblib')

# ---------------------------------------------------------------------------
# Load everything
# ---------------------------------------------------------------------------
df = load_data()
models = load_models()
scaler, label_encoders, feature_names = load_preprocessing()
metadata = load_metadata()
test_data = load_test_data()
shap_vals, shap_expected_value = load_shap_artifacts()
feature_stats = load_feature_stats()

model_results = pd.DataFrame(metadata['model_results'])
cat_cols = metadata['cat_cols']
best_model_name = metadata['best_model_name']

# ---------------------------------------------------------------------------
# Sidebar (supplemental info only -- navigation uses st.tabs per assignment)
# ---------------------------------------------------------------------------
st.sidebar.title("Data Center Water Risk")
st.sidebar.markdown("---")
st.sidebar.markdown(
    "**MSIS 522 HW1**  \n"
    "University of Washington  \n"
    "Winter 2025-2026  \n"
    "Author: Taashi M."
)
st.sidebar.markdown("---")
st.sidebar.markdown(
    f"**Dataset:** {len(df)} observations  \n"
    f"**Features:** {len(feature_names)}  \n"
    f"**Best Model:** {best_model_name}  \n"
    f"**Best F1:** {model_results.sort_values('F1 Score', ascending=False).iloc[0]['F1 Score']:.3f}"
)

# ---------------------------------------------------------------------------
# Tab navigation (using st.tabs as required by assignment)
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Executive Summary",
    "Descriptive Analytics",
    "Model Performance",
    "Explainability & Interactive Prediction",
])

# ===================================================================
# TAB 1: Executive Summary
# ===================================================================
with tab1:
    st.title("Data Center Water Risk Prediction")
    st.markdown("### Executive Summary")

    st.markdown("""
    **Problem:** Data centers consume billions of liters of water annually for cooling.
    As AI workloads drive rapid capacity growth, water stress in drought-prone regions
    is intensifying. Identifying high-risk facilities enables operators and policymakers
    to prioritize water-efficient cooling, site selection, and conservation measures.

    **Dataset:** 282 facility-year observations from 8 major data center operators
    (Google, Microsoft, Meta, Amazon AWS, Oracle, Equinix, Digital Realty, CyrusOne)
    across 12 US/Europe regions, spanning 2019-2024. Data assembled from published
    sustainability reports, USGS water statistics, NOAA climate data, and the IM3
    Data Center Atlas.

    **Target Variable:** `high_water_risk` (binary) -- whether a facility poses elevated
    water sustainability risk based on water usage efficiency, drought exposure, and
    water consumption relative to local supply.
    """)

    st.markdown("""
    **Our Approach:** We trained and compared five machine learning models -- from a simple
    Logistic Regression baseline through tree-based ensembles (Decision Tree, Random Forest,
    XGBoost) to a deep learning MLP neural network. Each model was tuned with 5-fold
    GridSearchCV (random_state=42, 70/30 stratified split). We then used SHAP analysis on the
    best tree-based model to explain which facility and climate features drive water risk
    predictions, enabling actionable recommendations for data center operators.
    """)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Observations", f"{len(df)}")
    col2.metric("Features Used", f"{len(feature_names)}")
    col3.metric("High-Risk Facilities", f"{df['high_water_risk'].sum()} ({df['high_water_risk'].mean()*100:.0f}%)")
    best_row = model_results.sort_values('F1 Score', ascending=False).iloc[0]
    col4.metric("Best Model F1", f"{best_row['F1 Score']:.3f}")

    st.markdown("### Key Findings")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        **Descriptive Insights:**
        - Evaporative cooling uses **8x more water** than air-cooled systems
        - Hot, drought-prone regions face compounding risk (high cooling demand + low water availability)
        - Desert regions (Arizona, Nevada) have nearly **100% high-risk** facilities
        - Hyperscale providers have higher absolute consumption but facility-level factors dominate
        """)
    with col_b:
        st.markdown(f"""
        **Predictive Results:**
        - Best model: **{best_row['Model']}** (F1={best_row['F1 Score']:.3f}, AUC={best_row['AUC-ROC']:.3f})
        - All 5 models achieve strong performance (F1 > 0.78)
        - Top predictive features: water per MW capacity, cooling energy, drought index, cooling type
        - **Actionable**: Transition to low-water cooling in drought regions, improve siting decisions
        """)

    st.markdown("### Models Trained")
    summary_df = model_results[['Model', 'F1 Score', 'AUC-ROC', 'Accuracy']].copy()
    summary_df = summary_df.sort_values('F1 Score', ascending=False).reset_index(drop=True)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

# ===================================================================
# TAB 2: Descriptive Analytics
# ===================================================================
with tab2:
    st.title("Descriptive Analytics")

    st.markdown("### Dataset Overview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", df.isnull().sum().sum())

    with st.expander("View Raw Data Sample"):
        st.dataframe(df.head(20), use_container_width=True)

    with st.expander("Descriptive Statistics"):
        st.dataframe(df.describe().round(2), use_container_width=True)

    st.markdown("### Target Distribution")
    fig_path = FIG_DIR / 'target_distribution.png'
    if fig_path.exists():
        st.image(str(fig_path), use_container_width=True)
    counts = df['high_water_risk'].value_counts()
    st.markdown(f"Class balance: **{counts[0]}** low-risk ({counts[0]/len(df)*100:.1f}%) vs "
                f"**{counts[1]}** high-risk ({counts[1]/len(df)*100:.1f}%). "
                f"Ratio {counts[0]/counts[1]:.1f}:1 -- moderately balanced, no oversampling needed.")

    st.markdown("### Feature Relationships")

    viz_choice = st.selectbox("Select Visualization:", [
        "Correlation Heatmap",
        "WUE by Cooling Type",
        "Water Consumption by Company",
        "Temperature vs Water Consumption",
        "Risk by Region",
    ])

    fig_map = {
        "Correlation Heatmap": ("correlation_heatmap.png",
            "Strong correlations between facility size metrics (IT capacity, power, energy) and water consumption. "
            "Target variable correlates most with water_per_mw_capacity, cooling_energy, and drought_index. "
            "These correlations suggest that water risk is driven by a combination of facility design choices "
            "(cooling type, capacity) and geographic/climate factors (temperature, drought)."),
        "WUE by Cooling Type": ("wue_by_cooling_type.png",
            "Evaporative cooling has the highest median WUE (~0.85 L/kWh), consuming significantly more water "
            "than air-cooled (~0.10 L/kWh) or liquid immersion (~0.04 L/kWh). This 8x difference is the single "
            "most impactful design choice for water sustainability."),
        "Water Consumption by Company": ("water_by_company.png",
            "Hyperscale providers (Amazon AWS, Meta, Google) have higher absolute consumption due to larger facilities. "
            "Wide distributions within each company show facility-level factors matter as much as operator. "
            "Co-location providers (Equinix, Digital Realty) tend to have lower per-facility consumption."),
        "Temperature vs Water Consumption": ("temp_vs_water_drought.png",
            "Positive relationship between temperature and water consumption. Drought-prone areas (red markers) "
            "cluster in warmer regions, creating compounding risk: high cooling demand coincides with low water "
            "availability. This compound effect is a key driver of water risk."),
        "Risk by Region": ("risk_by_region.png",
            "Desert regions (Arizona, Nevada) have nearly 100% high-risk facilities due to extreme heat and drought. "
            "Cooler/wetter regions (Netherlands, Illinois) are predominantly low-risk. This geographic pattern "
            "underscores the importance of climate-aware site selection."),
    }

    fname, desc = fig_map[viz_choice]
    fig_path = FIG_DIR / fname
    if fig_path.exists():
        st.image(str(fig_path), use_container_width=True)
    st.markdown(desc)

# ===================================================================
# TAB 3: Model Performance
# ===================================================================
with tab3:
    st.title("Model Performance Comparison")

    st.markdown(f"**Training samples:** {metadata['n_train']} | "
                f"**Test samples:** {metadata['n_test']} | "
                f"**Split:** 70/30 stratified | **CV:** 5-fold GridSearchCV")

    st.markdown("### Performance Metrics")
    display_df = model_results[['Model', 'Accuracy', 'Precision', 'Recall',
                                 'F1 Score', 'AUC-ROC', 'CV F1']].copy()
    display_df = display_df.sort_values('F1 Score', ascending=False).reset_index(drop=True)

    # Highlight best values
    st.dataframe(
        display_df.style.highlight_max(
            subset=['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC', 'CV F1'],
            color='#90EE90'
        ).format({
            'Accuracy': '{:.4f}', 'Precision': '{:.4f}', 'Recall': '{:.4f}',
            'F1 Score': '{:.4f}', 'AUC-ROC': '{:.4f}', 'CV F1': '{:.4f}'
        }),
        use_container_width=True, hide_index=True
    )

    st.markdown("### Best Hyperparameters")
    for _, row in model_results.iterrows():
        with st.expander(f"{row['Model']}"):
            st.code(row['Best Params'])

    st.markdown("### Visualizations")
    viz = st.selectbox("Select Chart:", [
        "Model Comparison Bar Chart",
        "ROC Curves",
        "Confusion Matrices",
        "MLP Training History",
    ])

    chart_map = {
        "Model Comparison Bar Chart": "model_comparison.png",
        "ROC Curves": "roc_curves.png",
        "Confusion Matrices": "confusion_matrices.png",
        "MLP Training History": "mlp_training_history.png",
    }

    fig_path = FIG_DIR / chart_map[viz]
    if fig_path.exists():
        st.image(str(fig_path), use_container_width=True)
    else:
        st.warning(f"Figure not yet generated: {chart_map[viz]}")

    st.markdown("### Model Discussion")
    st.markdown("""
    All five models achieve strong performance (F1 > 0.78). Key observations:

    - **XGBoost** is the best overall model (F1=0.903, AUC=0.962), capturing complex non-linear
      interactions between cooling type, climate variables, and facility characteristics.
    - **Random Forest** (F1=0.833) provides robust predictions through bagging, slightly behind
      XGBoost but with lower variance across cross-validation folds.
    - **Logistic Regression** is a surprisingly competitive baseline (F1=0.831, AUC=0.961),
      suggesting strong linear components in the risk signal. Its high CV F1 (0.914)
      indicates excellent generalization stability.
    - **Decision Tree** (F1=0.794) achieves good accuracy but lower AUC-ROC (0.834), indicating
      a single tree's greedy splits don't fully capture the data's complexity.
    - **MLP Neural Network** (F1=0.780) performs comparably after hyperparameter tuning with
      early stopping. With only 282 samples, deep learning doesn't offer an advantage over
      simpler models -- a common finding for small tabular datasets.

    **Trade-offs:** Logistic Regression offers the best interpretability and fastest inference.
    XGBoost/Random Forest offer the best predictive power and feature importance. SHAP analysis
    bridges this gap by explaining complex model predictions in human-interpretable terms.
    The MLP, while flexible, requires more data to outperform tree-based methods on tabular problems.
    """)

    # Deep Dive section with infographics
    st.markdown("---")
    st.markdown("### Deep Dive: How Each Model Works")
    st.markdown("Select a model below to view a detailed visual infographic explaining how it works, "
                "its strengths and limitations, and what we found when applying it to our data.")

    infographic_model = st.selectbox(
        "Choose a model to explore:",
        list(INFOGRAPHICS.keys()),
        key="infographic_select"
    )
    if infographic_model in INFOGRAPHICS:
        st.components.v1.html(INFOGRAPHICS[infographic_model](), height=1400, scrolling=True)

# ===================================================================
# TAB 4: Explainability & Interactive Prediction
# ===================================================================
with tab4:
    st.title("Explainability & Interactive Prediction")

    st.markdown(f"### SHAP Analysis ({best_model_name})")
    st.markdown(f"Using **{best_model_name}** (best tree-based model) for SHAP explanations.")

    shap_viz = st.selectbox("Select SHAP Visualization:", [
        "Feature Importance (Bar Plot)",
        "Beeswarm Plot (Detailed)",
        "Waterfall Plot (Single Prediction)",
    ])

    shap_fig_map = {
        "Feature Importance (Bar Plot)": "shap_bar.png",
        "Beeswarm Plot (Detailed)": "shap_beeswarm.png",
        "Waterfall Plot (Single Prediction)": "shap_waterfall.png",
    }

    fig_path = FIG_DIR / shap_fig_map[shap_viz]
    if fig_path.exists():
        st.image(str(fig_path), use_container_width=True)
    else:
        st.warning(f"Figure not yet generated: {shap_fig_map[shap_viz]}")

    if shap_viz == "Feature Importance (Bar Plot)":
        st.markdown("""
        The bar plot shows mean absolute SHAP values -- the average impact each feature has
        on model predictions. **water_per_mw_capacity**, **cooling_energy_mwh**, and
        **drought_index_spei** are the top drivers of water risk classification. These three
        features together account for the majority of the model's decision-making power.
        """)
    elif shap_viz == "Beeswarm Plot (Detailed)":
        st.markdown("""
        Each dot represents one test sample. Color indicates feature value (red=high, blue=low).
        Position on x-axis shows the SHAP value (impact on prediction).
        - Higher water_per_mw_capacity strongly pushes toward high risk.
        - More negative drought_index (severe drought) increases risk.
        - Higher cooling_energy increases risk.
        - Evaporative cooling type is a strong positive risk indicator.
        """)
    elif shap_viz == "Waterfall Plot (Single Prediction)":
        st.markdown("""
        This waterfall plot shows how each feature contributes to a single high-risk prediction,
        starting from the base value (average prediction) and accumulating feature effects.
        Red bars push toward high risk, blue bars push toward low risk.
        """)

    st.markdown("---")
    st.markdown("### Interactive Prediction")
    st.markdown("Adjust the inputs below to predict water risk for a hypothetical data center facility.")

    # Model selector (assignment requirement: "user should be able to select which model")
    model_display_names = {k: k.replace('_', ' ').title() for k in models.keys()}
    selected_model_key = st.selectbox(
        "Select prediction model:",
        list(models.keys()),
        format_func=lambda x: model_display_names[x],
        index=list(models.keys()).index('xgboost') if 'xgboost' in models else 0,
    )

    # Build input form
    col1, col2, col3 = st.columns(3)

    input_vals = {}
    for i, feat in enumerate(feature_names):
        target_col = [col1, col2, col3][i % 3]
        with target_col:
            if feat in cat_cols:
                le = label_encoders[feat]
                options = list(le.classes_)
                chosen = st.selectbox(f"{feat}", options, key=feat)
                input_vals[feat] = le.transform([chosen])[0]
            else:
                feat_min = float(feature_stats.loc['min', feat])
                feat_max = float(feature_stats.loc['max', feat])
                feat_mean = float(feature_stats.loc['mean', feat])
                step = (feat_max - feat_min) / 100 if feat_max > feat_min else 0.01
                input_vals[feat] = st.slider(
                    f"{feat}",
                    min_value=feat_min,
                    max_value=feat_max,
                    value=feat_mean,
                    step=step,
                    key=feat,
                )

    if st.button("Predict Water Risk", type="primary"):
        # Build feature vector
        input_array = np.array([[input_vals[f] for f in feature_names]])
        input_scaled = scaler.transform(input_array)

        st.markdown("### Prediction Results")

        # Use selected model
        model = models[selected_model_key]
        display_name = model_display_names[selected_model_key]

        if selected_model_key == 'logistic_regression':
            X_pred = input_scaled
        else:
            X_pred = input_array

        pred = model.predict(X_pred)[0]
        prob = model.predict_proba(X_pred)[0]

        risk_label = "HIGH RISK" if pred == 1 else "LOW RISK"
        risk_color = "red" if pred == 1 else "green"

        res_col1, res_col2, res_col3 = st.columns(3)
        with res_col1:
            st.markdown(f"**Model:** {display_name}")
        with res_col2:
            st.markdown(f"**Prediction:** :{risk_color}[**{risk_label}**]")
        with res_col3:
            st.markdown(f"**Confidence:** {max(prob)*100:.1f}%")

        st.markdown(f"**Probability:** Low Risk = {prob[0]*100:.1f}% | High Risk = {prob[1]*100:.1f}%")

        # Compare with other models
        with st.expander("Compare with all models"):
            compare_cols = st.columns(len(models))
            for col, (mk, m) in zip(compare_cols, models.items()):
                with col:
                    dn = model_display_names[mk]
                    xp = input_scaled if mk == 'logistic_regression' else input_array
                    p = m.predict(xp)[0]
                    pr = m.predict_proba(xp)[0]
                    rl = "HIGH RISK" if p == 1 else "LOW RISK"
                    rc = "red" if p == 1 else "green"
                    st.markdown(f"**{dn}**")
                    st.markdown(f":{rc}[**{rl}**]")
                    st.markdown(f"Confidence: {max(pr)*100:.1f}%")

        # SHAP explanation for the selected model (tree-based only)
        st.markdown("---")
        if selected_model_key in ['decision_tree', 'random_forest', 'xgboost']:
            st.markdown(f"### SHAP Explanation for This Prediction ({display_name})")
            explainer = shap.TreeExplainer(model)
            input_df = pd.DataFrame([input_vals], columns=feature_names)
            sv = explainer.shap_values(input_df)
            if isinstance(sv, list):
                sv = sv[1]

            exp_val = explainer.expected_value
            if isinstance(exp_val, list):
                exp_val = exp_val[1]

            fig, ax = plt.subplots(figsize=(10, 6))
            shap.waterfall_plot(
                shap.Explanation(
                    values=sv[0],
                    base_values=exp_val,
                    data=input_df.iloc[0],
                    feature_names=feature_names
                ),
                show=False, max_display=12
            )
            plt.title("SHAP Explanation for Your Prediction", fontsize=12, fontweight='bold')
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
        elif selected_model_key == 'logistic_regression':
            st.markdown(f"### Feature Contributions ({display_name})")
            coefs = model.coef_[0]
            contrib = coefs * input_scaled[0]
            contrib_df = pd.DataFrame({
                'Feature': feature_names,
                'Coefficient': coefs,
                'Input (scaled)': input_scaled[0],
                'Contribution': contrib
            }).sort_values('Contribution', key=abs, ascending=False)

            fig, ax = plt.subplots(figsize=(10, 6))
            colors = ['#e74c3c' if v > 0 else '#3498db' for v in contrib_df['Contribution']]
            ax.barh(contrib_df['Feature'], contrib_df['Contribution'], color=colors)
            ax.set_xlabel("Contribution to Prediction")
            ax.set_title("Feature Contributions (Logistic Regression)", fontweight='bold')
            ax.invert_yaxis()
            sns.despine()
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
