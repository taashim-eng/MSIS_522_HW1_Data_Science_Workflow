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
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Executive Summary",
    "Descriptive Analytics",
    "Model Performance",
    "Explainability & Interactive Prediction",
    "ML Methods Deep Dive",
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

# ===================================================================
# TAB 5: ML Methods Deep Dive (Bonus)
# ===================================================================
with tab5:
    st.title("ML Methods Deep Dive")
    st.markdown("Explore how each machine learning model works, why we chose it, "
                "and what it revealed about data center water risk.")

    # ----- Model data store -----
    MODEL_INFO = {
        "Logistic Regression": {
            "icon": "LR", "color": "#3498db", "bg": "#d6eaf8",
            "type": "Linear", "category": "Baseline",
            "f1": 0.831, "auc": 0.961, "acc": 0.871, "cv_f1": 0.914,
            "params": "C=10, L2 penalty, SAGA solver",
            "complexity": 1,
            "eli5_short": "Draws a straight line to separate high-risk from low-risk.",
            "eli5_analogy": (
                "Imagine sorting apples by weight: if weight > 150g, predict 'big apple.' "
                "Logistic Regression finds the best cutoff and outputs a probability "
                "(e.g., 82% chance of big apple). It does the same thing with 17 features at once."
            ),
            "how_it_works": [
                "Combines all features into a single weighted sum",
                "Passes the sum through a sigmoid function to get a probability (0-1)",
                "If probability > 0.5, predict HIGH RISK",
                "Weights are learned by minimizing log-loss on training data",
                "L2 regularization (C=10) prevents overfitting by penalizing large weights",
            ],
            "strengths": [
                "Highly interpretable -- each feature has a clear coefficient",
                "Fast to train and predict",
                "Works well when relationships are approximately linear",
                "Outputs calibrated probabilities",
            ],
            "weaknesses": [
                "Cannot capture non-linear interactions",
                "Assumes features contribute independently",
                "May underfit complex patterns in the data",
            ],
            "our_findings": (
                "Achieved F1=0.831 and AUC=0.961 -- a surprisingly strong baseline. "
                "This tells us the risk factors have strong linear relationships with the target. "
                "High recall (87%) means it catches most high-risk facilities."
            ),
            "key_insight": (
                "A simple linear model achieves AUC > 0.96, showing water risk "
                "is largely driven by a few dominant features with near-linear effects."
            ),
        },
        "Decision Tree": {
            "icon": "DT", "color": "#27ae60", "bg": "#d5f5e3",
            "type": "Tree-Based", "category": "Interpretable",
            "f1": 0.794, "auc": 0.834, "acc": 0.847, "cv_f1": 0.814,
            "params": "max_depth=7, min_leaf=5, min_split=2",
            "complexity": 2,
            "eli5_short": "Asks a series of yes/no questions like a flowchart.",
            "eli5_analogy": (
                "Is it raining? YES -> Bring umbrella. NO -> Is it cold? YES -> Bring jacket. "
                "A Decision Tree splits data with the best question at each step."
            ),
            "how_it_works": [
                "At each node, finds the feature and threshold that best splits the data",
                "Uses Gini impurity to measure how 'pure' each split is",
                "Continues splitting until max_depth or min_samples reached",
                "Each leaf node votes for the majority class in that region",
                "Pruning (max_depth=7) prevents memorizing the training data",
            ],
            "strengths": [
                "Produces human-readable rules",
                "No feature scaling needed",
                "Handles non-linear relationships naturally",
                "Fast training and inference",
            ],
            "weaknesses": [
                "High variance -- small data changes produce different trees",
                "Tends to overfit without careful pruning",
                "Greedy splitting may miss globally optimal partitions",
                "Single tree is less stable than ensembles",
            ],
            "our_findings": (
                "F1=0.794 and AUC=0.834 -- the weakest model overall. Despite pruning to depth 7, "
                "it struggles with generalization. However, its top splits confirm that "
                "water_per_mw_capacity and drought_index are the primary risk drivers."
            ),
            "key_insight": (
                "The Decision Tree's weakness shows that a single set of rigid rules is insufficient. "
                "The data has enough variability that we need ensemble methods."
            ),
        },
        "Random Forest": {
            "icon": "RF", "color": "#2ecc71", "bg": "#d0ece7",
            "type": "Ensemble (Bagging)", "category": "Robust",
            "f1": 0.833, "auc": 0.952, "acc": 0.882, "cv_f1": 0.871,
            "params": "n_estimators=50, max_depth=5, min_leaf=2",
            "complexity": 3,
            "eli5_short": "Many trees vote together -- wisdom of crowds.",
            "eli5_analogy": (
                "Instead of asking one friend for a restaurant recommendation, you ask 50 friends "
                "(each with different experiences) and go with the most popular choice."
            ),
            "how_it_works": [
                "Trains 50 Decision Trees, each on a random bootstrap sample of the data",
                "At each split, only a random subset of features is considered",
                "Final prediction = majority vote of all 50 trees",
                "Randomness reduces correlation between trees, lowering variance",
                "max_depth=5 keeps individual trees simple to prevent overfitting",
            ],
            "strengths": [
                "Much more stable than a single tree (lower variance)",
                "Handles non-linear relationships and feature interactions",
                "Built-in feature importance via impurity decrease",
                "Robust to outliers and noisy data",
            ],
            "weaknesses": [
                "Less interpretable than a single tree",
                "Can be slow with many trees and features",
                "Tends to underperform boosting methods on structured data",
                "May not capture sequential patterns as well as boosting",
            ],
            "our_findings": (
                "F1=0.833 and AUC=0.952 -- strong and stable performance. "
                "The jump from Decision Tree (0.794) to Random Forest (0.833) demonstrates "
                "the power of ensembling."
            ),
            "key_insight": (
                "Random Forest's improvement over the single Decision Tree proves that ensemble "
                "diversity matters. 50 weak learners > 1 strong learner."
            ),
        },
        "XGBoost": {
            "icon": "XG", "color": "#e74c3c", "bg": "#fadbd8",
            "type": "Ensemble (Boosting)", "category": "Best Model",
            "f1": 0.903, "auc": 0.962, "acc": 0.929, "cv_f1": 0.878,
            "params": "lr=0.1, max_depth=5, n_est=100, subsample=1.0",
            "complexity": 4,
            "eli5_short": "Learns from mistakes -- each new tree fixes errors of previous ones.",
            "eli5_analogy": (
                "A student takes a test, gets some answers wrong, then studies ONLY the missed questions. "
                "Repeats 100 times. XGBoost builds trees sequentially, each one focusing on "
                "the data points the previous trees got wrong."
            ),
            "how_it_works": [
                "Starts with a base prediction (average)",
                "Builds a tree to predict the RESIDUAL ERRORS of the previous model",
                "Adds this tree to the ensemble with a learning rate (0.1) to prevent overfitting",
                "Repeats 100 times, each tree correcting remaining errors",
                "Uses L2 regularization and max_depth=5 to keep trees shallow",
            ],
            "strengths": [
                "State-of-the-art for tabular data (wins most Kaggle competitions)",
                "Handles missing values and mixed feature types natively",
                "Built-in regularization prevents overfitting",
                "Feature importance and SHAP compatibility for explainability",
            ],
            "weaknesses": [
                "More hyperparameters to tune than simpler models",
                "Sequential training is harder to parallelize than Random Forest",
                "Can overfit on very small datasets without careful regularization",
                "Less interpretable than logistic regression or single trees",
            ],
            "our_findings": (
                "F1=0.903 and AUC=0.962 -- the best model by a significant margin. "
                "XGBoost's ability to iteratively correct errors captured non-linear patterns "
                "that other models missed. 92.9% accuracy means only ~6 out of 85 test "
                "facilities were misclassified."
            ),
            "key_insight": (
                "XGBoost's dominance confirms that water risk prediction benefits from modeling "
                "complex feature interactions (e.g., cooling type x drought x temperature)."
            ),
        },
        "MLP Neural Network": {
            "icon": "NN", "color": "#8e44ad", "bg": "#e8daef",
            "type": "Deep Learning", "category": "Bonus",
            "f1": 0.780, "auc": 0.928, "acc": 0.847, "cv_f1": 0.925,
            "params": "layers=(128,64,32), dropout=0.2, lr=0.001",
            "complexity": 5,
            "eli5_short": "A network of artificial neurons that learns patterns layer by layer.",
            "eli5_analogy": (
                "Like an assembly line: raw materials (features) enter, each station (layer) "
                "transforms them, and the final station outputs a yes/no decision."
            ),
            "how_it_works": [
                "Input layer receives 17 scaled features",
                "Layer 1 (128 neurons): learns basic feature combinations with ReLU activation",
                "Layer 2 (64 neurons): learns higher-level patterns from Layer 1's output",
                "Layer 3 (32 neurons): refines patterns further",
                "Dropout (20%) randomly deactivates neurons during training to prevent overfitting",
                "Output layer (1 neuron, sigmoid): produces probability of high risk",
            ],
            "strengths": [
                "Can learn arbitrarily complex non-linear patterns",
                "Scales well with large datasets",
                "Flexible architecture (can add layers, change sizes)",
                "Universal function approximator (given enough data)",
            ],
            "weaknesses": [
                "Requires more data than tree-based models to generalize well",
                "Harder to interpret (black box)",
                "Sensitive to hyperparameters (learning rate, architecture, dropout)",
                "Slower to train, especially without GPU",
            ],
            "our_findings": (
                "F1=0.780 and AUC=0.928 -- competitive but not the best. With only 282 samples, "
                "the MLP can't fully leverage its capacity. The high CV F1 (0.925) vs test F1 (0.780) "
                "suggests some variance in performance."
            ),
            "key_insight": (
                "The MLP's underperformance relative to XGBoost demonstrates why deep learning "
                "isn't always the answer. For small tabular datasets, gradient-boosted trees "
                "typically outperform neural networks."
            ),
        },
    }

    # ----- View mode selector -----
    view_mode = st.radio(
        "View mode:",
        ["Explore One Model", "Compare Models Side-by-Side", "Model Selection Guide"],
        horizontal=True,
    )

    # ===================== EXPLORE ONE MODEL =====================
    if view_mode == "Explore One Model":
        selected = st.selectbox(
            "Choose a model to explore:",
            list(MODEL_INFO.keys()),
            format_func=lambda x: f"{MODEL_INFO[x]['icon']}  {x}  ({MODEL_INFO[x]['category']})"
        )
        info = MODEL_INFO[selected]

        # Header with metrics
        st.markdown(f"""
        <div style="background: {info['color']}; padding: 16px 24px; border-radius: 12px;
                    color: white; margin-bottom: 16px;">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div>
                    <h2 style="margin:0; color:white;">{selected}</h2>
                    <p style="margin:4px 0 0 0; opacity:0.85; font-style:italic;">{info['type']} | {info['category']}</p>
                </div>
                <div style="display:flex; gap:24px; text-align:center;">
                    <div><div style="font-size:24px; font-weight:bold;">{info['f1']:.3f}</div><div style="opacity:0.8; font-size:12px;">F1 Score</div></div>
                    <div><div style="font-size:24px; font-weight:bold;">{info['auc']:.3f}</div><div style="opacity:0.8; font-size:12px;">AUC-ROC</div></div>
                    <div><div style="font-size:24px; font-weight:bold;">{info['acc']*100:.1f}%</div><div style="opacity:0.8; font-size:12px;">Accuracy</div></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # ELI5 section
        st.markdown("#### How Does It Work? (ELI5)")
        st.info(f"**In one sentence:** {info['eli5_short']}")
        with st.expander("Analogy / Simple Example"):
            st.markdown(info['eli5_analogy'])

        with st.expander("Step-by-Step Mechanism"):
            for i, step in enumerate(info['how_it_works'], 1):
                st.markdown(f"**Step {i}.** {step}")

        # Strengths & Weaknesses
        col_s, col_w = st.columns(2)
        with col_s:
            st.markdown("#### Strengths")
            for s in info['strengths']:
                st.markdown(f"- {s}")
        with col_w:
            st.markdown("#### Weaknesses")
            for w in info['weaknesses']:
                st.markdown(f"- {w}")

        # Application to our data
        st.markdown("#### What We Found")
        st.markdown(info['our_findings'])
        st.success(f"**Key Insight:** {info['key_insight']}")

        # Best hyperparameters
        st.markdown(f"**Best Hyperparameters:** `{info['params']}`")

        # Infographic (HTML)
        st.markdown("---")
        with st.expander("View Full Infographic", expanded=False):
            if selected in INFOGRAPHICS:
                st.components.v1.html(INFOGRAPHICS[selected](), height=1400, scrolling=True)
            else:
                st.info("Infographic not available for this model.")

    # ===================== COMPARE SIDE BY SIDE =====================
    elif view_mode == "Compare Models Side-by-Side":
        st.markdown("Select two models to compare their characteristics and performance.")

        col_l, col_r = st.columns(2)
        with col_l:
            model_a = st.selectbox("Model A:", list(MODEL_INFO.keys()), index=0, key="cmp_a")
        with col_r:
            model_b = st.selectbox("Model B:", list(MODEL_INFO.keys()), index=3, key="cmp_b")

        info_a = MODEL_INFO[model_a]
        info_b = MODEL_INFO[model_b]

        # Metric comparison
        st.markdown("#### Performance Comparison")
        metrics_cmp = pd.DataFrame({
            "Metric": ["F1 Score", "AUC-ROC", "Accuracy", "CV F1"],
            model_a: [info_a['f1'], info_a['auc'], info_a['acc'], info_a['cv_f1']],
            model_b: [info_b['f1'], info_b['auc'], info_b['acc'], info_b['cv_f1']],
        })
        metrics_cmp["Difference"] = metrics_cmp[model_b] - metrics_cmp[model_a]
        metrics_cmp["Better"] = metrics_cmp.apply(
            lambda r: model_b if r["Difference"] > 0 else (model_a if r["Difference"] < 0 else "Tie"),
            axis=1
        )
        st.dataframe(
            metrics_cmp.style.format({
                model_a: '{:.4f}', model_b: '{:.4f}', "Difference": '{:+.4f}'
            }),
            use_container_width=True, hide_index=True,
        )

        # Bar chart comparison
        fig, ax = plt.subplots(figsize=(10, 4))
        x = np.arange(4)
        width = 0.35
        vals_a = [info_a['f1'], info_a['auc'], info_a['acc'], info_a['cv_f1']]
        vals_b = [info_b['f1'], info_b['auc'], info_b['acc'], info_b['cv_f1']]
        ax.bar(x - width/2, vals_a, width, label=model_a, color=info_a['color'], edgecolor='black', linewidth=0.3)
        ax.bar(x + width/2, vals_b, width, label=model_b, color=info_b['color'], edgecolor='black', linewidth=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels(["F1 Score", "AUC-ROC", "Accuracy", "CV F1"])
        ax.set_ylim(0.6, 1.02)
        ax.legend()
        ax.set_title(f"{model_a} vs {model_b}", fontweight='bold')
        sns.despine()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        # Side-by-side characteristics
        st.markdown("#### Characteristics")
        col_l2, col_r2 = st.columns(2)
        with col_l2:
            st.markdown(f"""
            <div style="background:{info_a['bg']}; padding:16px; border-radius:8px;
                        border-left:4px solid {info_a['color']};">
                <h4 style="color:{info_a['color']}; margin-top:0;">{model_a}</h4>
                <p><strong>Type:</strong> {info_a['type']}</p>
                <p><strong>ELI5:</strong> {info_a['eli5_short']}</p>
                <p><strong>Params:</strong> <code>{info_a['params']}</code></p>
                <p><strong>Complexity:</strong> {'*' * info_a['complexity']} ({info_a['complexity']}/5)</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("**Strengths:**")
            for s in info_a['strengths']:
                st.markdown(f"- {s}")

        with col_r2:
            st.markdown(f"""
            <div style="background:{info_b['bg']}; padding:16px; border-radius:8px;
                        border-left:4px solid {info_b['color']};">
                <h4 style="color:{info_b['color']}; margin-top:0;">{model_b}</h4>
                <p><strong>Type:</strong> {info_b['type']}</p>
                <p><strong>ELI5:</strong> {info_b['eli5_short']}</p>
                <p><strong>Params:</strong> <code>{info_b['params']}</code></p>
                <p><strong>Complexity:</strong> {'*' * info_b['complexity']} ({info_b['complexity']}/5)</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("**Strengths:**")
            for s in info_b['strengths']:
                st.markdown(f"- {s}")

        # Key insight comparison
        st.markdown("#### Key Insights")
        st.info(f"**{model_a}:** {info_a['key_insight']}")
        st.info(f"**{model_b}:** {info_b['key_insight']}")

    # ===================== MODEL SELECTION GUIDE =====================
    elif view_mode == "Model Selection Guide":
        st.markdown("""
        #### When Should You Use Each Model?
        Use the filters below to find the right model for your situation.
        """)

        # Interactive filters
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            need_interpret = st.select_slider(
                "How important is interpretability?",
                options=["Not important", "Nice to have", "Critical"],
                value="Nice to have"
            )
        with col_f2:
            data_size = st.select_slider(
                "How much data do you have?",
                options=["< 500 rows", "500-10K rows", "10K+ rows"],
                value="< 500 rows"
            )
        with col_f3:
            priority = st.selectbox(
                "Top priority?",
                ["Maximum accuracy", "Fast training", "Explainability", "Low false alarms (precision)"],
                key="guide_priority"
            )

        # Recommendation logic
        scores = {}
        for name, info in MODEL_INFO.items():
            score = info['f1'] * 100

            if need_interpret == "Critical":
                score += (5 - info['complexity']) * 5
            elif need_interpret == "Not important":
                score += info['complexity'] * 2

            if data_size == "< 500 rows" and name == "MLP Neural Network":
                score -= 15
            elif data_size == "10K+ rows" and name == "MLP Neural Network":
                score += 10

            if priority == "Maximum accuracy":
                score += info['f1'] * 20
            elif priority == "Fast training" and info['complexity'] <= 2:
                score += 10
            elif priority == "Explainability":
                score += (5 - info['complexity']) * 6
            elif priority == "Low false alarms (precision)" and name == "XGBoost":
                score += 8

            scores[name] = score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        st.markdown("#### Recommendation")
        for rank, (name, score) in enumerate(ranked):
            info = MODEL_INFO[name]
            if rank == 0:
                st.markdown(f"""
                <div style="background:{info['bg']}; padding:16px; border-radius:8px;
                            border-left:6px solid {info['color']}; margin-bottom:8px;">
                    <h4 style="color:{info['color']}; margin:0;">
                        #1 Recommended: {name}
                    </h4>
                    <p style="margin:8px 0 0 0;">{info['eli5_short']}
                    <br><strong>Type:</strong> {info['type']} |
                    <strong>F1:</strong> {info['f1']:.3f} |
                    <strong>Complexity:</strong> {info['complexity']}/5</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                with st.expander(f"#{rank+1}: {name} (F1={info['f1']:.3f})"):
                    st.markdown(f"**{info['type']}** | {info['eli5_short']}")
                    st.markdown(f"Complexity: {info['complexity']}/5 | Params: `{info['params']}`")

        # Complexity vs Performance scatter
        st.markdown("#### Complexity vs Performance Trade-off")
        fig, ax = plt.subplots(figsize=(10, 5))
        for name, info in MODEL_INFO.items():
            ax.scatter(info['complexity'], info['f1'], s=200, c=info['color'],
                       edgecolors='black', linewidth=0.5, zorder=3)
            ax.annotate(name, (info['complexity'], info['f1']),
                        textcoords="offset points", xytext=(8, 8), fontsize=9)
        ax.set_xlabel("Model Complexity (1=simple, 5=complex)", fontsize=11)
        ax.set_ylabel("Test F1 Score", fontsize=11)
        ax.set_title("Is More Complexity Worth It?", fontsize=13, fontweight='bold')
        ax.set_xlim(0, 6)
        ax.set_ylim(0.7, 0.95)
        ax.axhline(y=0.903, color='#e74c3c', linestyle='--', alpha=0.3, label='Best (XGBoost)')
        ax.legend()
        sns.despine()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("""
        **Takeaway:** For this dataset, complexity level 4 (XGBoost) hits the sweet spot.
        The neural network (complexity 5) actually performs *worse* -- more complexity doesn't
        always mean better results, especially with small tabular datasets.
        """)

        # Quick glossary
        st.markdown("---")
        st.markdown("#### ML Glossary")
        glossary = {
            "F1 Score": "Harmonic mean of precision and recall. Balances catching true positives with avoiding false alarms. Range: 0-1.",
            "AUC-ROC": "Area Under the ROC Curve. Measures how well the model ranks positive cases above negative ones. 0.5 = random, 1.0 = perfect.",
            "Accuracy": "Percentage of correct predictions. Can be misleading with imbalanced classes.",
            "Cross-Validation (CV)": "Training on different subsets of data to estimate how well the model generalizes. We used 5-fold stratified CV.",
            "GridSearchCV": "Exhaustive search over specified hyperparameter values, evaluated with cross-validation.",
            "Overfitting": "Model memorizes training data instead of learning general patterns. High train score, low test score.",
            "Regularization": "Techniques to prevent overfitting: L1/L2 penalties (LogReg), max_depth/min_leaf (trees), dropout (neural nets).",
            "SHAP": "SHapley Additive exPlanations. Assigns each feature a contribution score for each individual prediction.",
            "Bagging": "Training multiple models on random subsets and averaging. Used by Random Forest.",
            "Boosting": "Training models sequentially, each focusing on previous errors. Used by XGBoost.",
            "Dropout": "Randomly deactivating neurons during training to prevent overfitting. Used by MLP.",
            "Early Stopping": "Halting training when validation loss stops improving. Prevents neural net overfitting.",
        }
        search = st.text_input("Search glossary:", placeholder="Type a term...")
        filtered = {k: v for k, v in glossary.items()
                    if search.lower() in k.lower() or search.lower() in v.lower()} if search else glossary
        for term, definition in filtered.items():
            st.markdown(f"**{term}:** {definition}")
