# Data Center Water Risk Prediction

**MSIS 522 HW1: The Complete Data Science Workflow**
University of Washington | Winter 2025-2026 | Prof. Leonard Boussioux

## Overview

This project predicts whether data center facilities are at **high water risk** using machine learning. Data centers consume billions of liters of water for cooling, and as AI workloads grow, water stress in drought-prone regions is intensifying. Our binary classifier helps identify high-risk facilities so operators can prioritize water-efficient cooling and site selection.

**Dataset:** 282 facility-year observations from 8 major operators (Google, Microsoft, Meta, Amazon AWS, Oracle, Equinix, Digital Realty, CyrusOne) across 12 US/Europe regions (2019-2024). Assembled from sustainability reports, USGS, NOAA, and IM3 Atlas data.

**Best Model:** XGBoost (F1=0.903, AUC-ROC=0.962)

## Project Structure

```
repo/
  analysis.py            # Full analysis pipeline (Parts 1-3)
  app.py                 # Streamlit web application (Part 4)
  infographic_html.py    # HTML infographic templates for ML models
  requirements.txt       # Python dependencies
  README.md              # This file
  data/
    datacenter_water.csv # Dataset (282 rows)
  figures/               # Generated visualizations (13 plots)
  models/                # Saved model artifacts (11 files)
```

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

For the MLP neural network in `analysis.py`, you also need TensorFlow:
```bash
pip install tensorflow>=2.15.0
```

### 2. Run the Analysis (Optional)

The analysis has already been run and all artifacts (models, figures) are saved in the repo. To reproduce:

```bash
python analysis.py
```

This generates:
- 13 figures in `figures/`
- 11 model artifacts in `models/` (scalers, encoders, trained models, SHAP values, metadata)

### 3. Launch the Streamlit App

```bash
streamlit run app.py
```

The app loads pre-trained models from `models/` -- it does not retrain. Navigate through the tabs:

1. **Executive Summary** -- Dataset description, key findings, and model overview
2. **Descriptive Analytics** -- Target distribution, feature visualizations, correlation heatmap
3. **Model Performance** -- Comparison table, ROC curves, confusion matrices, hyperparameters
4. **Explainability & Interactive Prediction** -- SHAP analysis + interactive risk predictor with model selection

## Models

| Model | F1 Score | AUC-ROC | Accuracy | CV F1 |
|-------|----------|---------|----------|-------|
| XGBoost | 0.903 | 0.962 | 0.929 | 0.878 |
| Random Forest | 0.833 | 0.952 | 0.882 | 0.871 |
| Logistic Regression | 0.831 | 0.961 | 0.871 | 0.914 |
| Decision Tree | 0.794 | 0.834 | 0.847 | 0.814 |
| MLP Neural Network | 0.780 | 0.928 | 0.847 | 0.925 |

All models use `random_state=42`, 70/30 stratified train/test split, and 5-fold GridSearchCV for hyperparameter tuning.

## Key Technical Details

- **Preprocessing:** Label encoding for categoricals, StandardScaler for Logistic Regression/MLP
- **Feature selection:** Dropped leaky features (annual_water_consumption_ml, wue_l_per_kwh, facility_pct_county_water) and identifiers (facility_id, lat, lon)
- **SHAP:** TreeExplainer on XGBoost (best tree-based model) with beeswarm, bar, and waterfall plots
- **MLP:** Keras with manual 5-fold CV over 6 configurations (hidden layers, dropout, learning rate)

## Requirements

See `requirements.txt`. TensorFlow is excluded from the requirements file (too large for Streamlit Cloud deployment) but is needed to run `analysis.py`.
