# %% [markdown]
# # MSIS 522 HW1: Data Center Water Consumption Analysis
# **The Complete Data Science Workflow**
#
# **Author**: Taashi M.
# **Course**: MSIS 522 Advanced Machine Learning, University of Washington
# **Instructor**: Prof. Leonard Boussioux
#
# This notebook analyzes water consumption patterns across data center facilities
# operated by major cloud providers and colocation companies. Using data grounded
# in published sustainability reports, USGS water statistics, and NOAA climate data,
# we build classification models to predict whether a facility is at **high water risk**
# based on its operational characteristics, location, and climate conditions.

# %% [markdown]
# ---
# ## Part 1: Descriptive Analytics (25 points)

# %%
# Imports
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
import json
import joblib

warnings.filterwarnings('ignore')
np.random.seed(42)
sns.set_theme(style="whitegrid", palette="colorblind")

# Paths
REPO = Path(__file__).resolve().parent
DATA_PATH = REPO / "data" / "datacenter_water.csv"
MODEL_DIR = REPO / "models"
FIG_DIR = REPO / "figures"
MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# Load data
df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# %% [markdown]
# ### 1.1 Dataset Introduction (5 points)
#
# **What does it contain?**
# This dataset contains 282 facility-year observations from 8 major data center
# operators (Google, Microsoft, Meta, Amazon AWS, Oracle, Equinix, Digital Realty,
# CyrusOne) across 12 regions in the US and Europe, spanning 2019-2024.
#
# **Where did it come from?**
# The dataset is assembled from publicly available sustainability reports
# (Google 2023, Microsoft 2024, Meta 2023), USGS County Water Use data (Circular 1441),
# NOAA Climate Normals 1991-2020, US Drought Monitor indices, and the IM3 Open Source
# Data Center Atlas from Pacific Northwest National Laboratory.
#
# **Prediction target:**
# `high_water_risk` (binary) -- whether a data center facility poses elevated
# water sustainability risk based on its water usage efficiency (WUE), drought
# exposure, and water consumption relative to local supply.
#
# **Why is this important?**
# Data centers consume billions of liters of water annually for cooling. As AI
# workloads drive rapid capacity growth, water stress in drought-prone regions is
# intensifying. Identifying high-risk facilities enables operators and policymakers
# to prioritize water-efficient cooling, site selection, and conservation measures.

# %%
# Basic statistics
print("=" * 60)
print("BASIC STATISTICS")
print("=" * 60)
print(f"\nRows: {df.shape[0]}")
print(f"Features: {df.shape[1]}")
print(f"\nFeature types:")
print(df.dtypes.value_counts())
print(f"\nNumerical features: {df.select_dtypes(include='number').columns.tolist()}")
print(f"Categorical features: {df.select_dtypes(include='object').columns.tolist()}")
print(f"\nMissing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")
if df.isnull().sum().sum() == 0:
    print("No missing values found.")
print(f"\nDescriptive statistics:")
print(df.describe().round(2))

# %% [markdown]
# ### 1.2 Target Distribution (5 points)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Classification target
counts = df['high_water_risk'].value_counts()
colors = ['#2ecc71', '#e74c3c']
bars = axes[0].bar(['Low Risk (0)', 'High Risk (1)'], counts.values, color=colors,
                   edgecolor='black', linewidth=0.5)
for bar, count in zip(bars, counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
                 f'{count} ({count/len(df)*100:.1f}%)', ha='center', fontsize=11)
axes[0].set_title('Distribution of Water Risk Classification', fontsize=13, fontweight='bold')
axes[0].set_ylabel('Count')
axes[0].set_xlabel('Water Risk Category')

# Regression target
axes[1].hist(df['annual_water_consumption_ml'], bins=30, color='steelblue',
             edgecolor='black', linewidth=0.5, alpha=0.8)
axes[1].axvline(df['annual_water_consumption_ml'].median(), color='red',
                linestyle='--', label=f"Median: {df['annual_water_consumption_ml'].median():.0f} ML")
axes[1].axvline(df['annual_water_consumption_ml'].mean(), color='orange',
                linestyle='--', label=f"Mean: {df['annual_water_consumption_ml'].mean():.0f} ML")
axes[1].set_title('Distribution of Annual Water Consumption', fontsize=13, fontweight='bold')
axes[1].set_xlabel('Annual Water Consumption (Megaliters)')
axes[1].set_ylabel('Count')
axes[1].legend()

plt.tight_layout()
plt.savefig(FIG_DIR / 'target_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("Target distribution saved.")
print(f"\nhigh_water_risk distribution:\n{df['high_water_risk'].value_counts()}")
print(f"\nClass ratio: {counts[0]/counts[1]:.2f}:1 (low:high)")
print(f"\nAnnual water consumption stats:\n{df['annual_water_consumption_ml'].describe().round(1)}")

# %% [markdown]
# The classification target is moderately balanced with approximately 63% low-risk
# and 37% high-risk facilities. This balance is sufficient for standard classification
# without requiring oversampling or class weighting. The annual water consumption
# distribution is right-skewed, with most facilities consuming 100-500 ML/year,
# but some large hyperscale facilities exceeding 1,000 ML/year.

# %% [markdown]
# ### 1.3 Feature Distributions and Relationships (10 points)

# %%
# Visualization 1: Correlation Heatmap
numeric_cols = df.select_dtypes(include='number').columns.tolist()
# Remove ID-like columns
exclude = ['latitude', 'longitude']
numeric_for_corr = [c for c in numeric_cols if c not in exclude]

fig, ax = plt.subplots(figsize=(14, 10))
corr = df[numeric_for_corr].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, linewidths=0.5, ax=ax, vmin=-1, vmax=1,
            annot_kws={'size': 7})
ax.set_title('Correlation Heatmap of Numerical Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / 'correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("Correlation heatmap saved.")
print("\nTop correlations with target (high_water_risk):")
target_corr = corr['high_water_risk'].drop('high_water_risk').abs().sort_values(ascending=False)
print(target_corr.head(8).round(3))

# %% [markdown]
# The correlation heatmap reveals strong positive correlations between
# `annual_water_consumption_ml` and `it_capacity_mw` (r=0.76), `total_power_mw` (r=0.79),
# and `annual_energy_mwh` (r=0.79), which is expected since larger facilities consume more
# water. The target variable `high_water_risk` shows the strongest correlations with
# `wue_l_per_kwh`, `water_per_mw_capacity`, `cooling_energy_mwh`, and `drought_index_spei`,
# suggesting that water efficiency, cooling infrastructure, and drought conditions are key
# drivers of water risk.

# %%
# Visualization 2: WUE by Cooling Type (boxplot)
fig, ax = plt.subplots(figsize=(10, 6))
order = df.groupby('cooling_type')['wue_l_per_kwh'].median().sort_values(ascending=False).index
sns.boxplot(data=df, x='cooling_type', y='wue_l_per_kwh', order=order, ax=ax,
            palette='Set2', linewidth=0.8)
ax.set_title('Water Usage Effectiveness (WUE) by Cooling Technology', fontsize=13, fontweight='bold')
ax.set_xlabel('Cooling Type')
ax.set_ylabel('WUE (Liters per kWh)')
ax.tick_params(axis='x', rotation=15)
plt.tight_layout()
plt.savefig(FIG_DIR / 'wue_by_cooling_type.png', dpi=150, bbox_inches='tight')
plt.close()
print("WUE by cooling type saved.")
print("\nMedian WUE by cooling type:")
print(df.groupby('cooling_type')['wue_l_per_kwh'].median().sort_values(ascending=False).round(3))

# %% [markdown]
# Cooling technology has a dramatic impact on water usage efficiency. Evaporative cooling
# systems have the highest median WUE (~0.85 L/kWh), consuming significantly more water
# than air-cooled (~0.10 L/kWh) or liquid immersion systems (~0.04 L/kWh). This aligns
# with industry reports: evaporative cooling is effective for heat dissipation but requires
# substantial water intake, while newer technologies like liquid immersion can reduce
# water consumption by over 90%.

# %%
# Visualization 3: Water Consumption by Company (violin plot)
fig, ax = plt.subplots(figsize=(12, 6))
order = df.groupby('company')['annual_water_consumption_ml'].median().sort_values(ascending=False).index
sns.violinplot(data=df, x='company', y='annual_water_consumption_ml', order=order,
               ax=ax, palette='muted', inner='box', linewidth=0.8)
ax.set_title('Annual Water Consumption by Data Center Operator', fontsize=13, fontweight='bold')
ax.set_xlabel('Company')
ax.set_ylabel('Annual Water Consumption (ML)')
ax.tick_params(axis='x', rotation=25)
plt.tight_layout()
plt.savefig(FIG_DIR / 'water_by_company.png', dpi=150, bbox_inches='tight')
plt.close()
print("Water consumption by company saved.")

# %% [markdown]
# The violin plot shows significant variation in water consumption across operators.
# Hyperscale providers (Amazon AWS, Meta, Google) tend to have higher absolute water
# consumption due to larger facility sizes, while colocation providers (Equinix,
# Digital Realty, CyrusOne) generally operate smaller facilities with lower total
# consumption. However, the wide distributions within each company indicate that
# facility-level factors (location, cooling type, capacity) matter as much as the operator.

# %%
# Visualization 4: Temperature vs Water Consumption colored by drought risk
fig, ax = plt.subplots(figsize=(10, 7))
scatter = ax.scatter(df['avg_temperature_f'], df['annual_water_consumption_ml'],
                     c=df['drought_index_spei'], cmap='RdYlGn', s=40,
                     alpha=0.7, edgecolors='gray', linewidth=0.3)
cbar = plt.colorbar(scatter, ax=ax, label='Drought Index (SPEI)')
ax.set_title('Temperature vs Water Consumption (colored by Drought Index)',
             fontsize=13, fontweight='bold')
ax.set_xlabel('Average Temperature (F)')
ax.set_ylabel('Annual Water Consumption (ML)')
plt.tight_layout()
plt.savefig(FIG_DIR / 'temp_vs_water_drought.png', dpi=150, bbox_inches='tight')
plt.close()
print("Temperature vs water consumption scatter saved.")

# %% [markdown]
# This scatter plot reveals a positive relationship between average temperature and
# water consumption -- hotter regions require more cooling water. The color gradient
# shows that facilities in drought-prone areas (red/negative SPEI) tend to cluster
# in warmer regions, creating a compounding risk: the facilities that need the most
# cooling water are often located where water is scarcest. This temperature-drought
# intersection is critical for policy decisions about data center siting.

# %%
# Visualization 5: High Water Risk by Region (stacked bar)
fig, ax = plt.subplots(figsize=(12, 6))
risk_by_region = pd.crosstab(df['region'], df['high_water_risk'], normalize='index') * 100
risk_by_region.columns = ['Low Risk %', 'High Risk %']
risk_by_region = risk_by_region.sort_values('High Risk %', ascending=True)
risk_by_region.plot(kind='barh', stacked=True, ax=ax, color=['#2ecc71', '#e74c3c'],
                    edgecolor='black', linewidth=0.3)
ax.set_title('Water Risk Distribution by Region', fontsize=13, fontweight='bold')
ax.set_xlabel('Percentage of Facilities')
ax.set_ylabel('')
ax.legend(title='Risk Level', loc='lower right')
plt.tight_layout()
plt.savefig(FIG_DIR / 'risk_by_region.png', dpi=150, bbox_inches='tight')
plt.close()
print("Risk by region saved.")

# %% [markdown]
# Regional analysis shows a clear geographic pattern in water risk. Desert regions
# like Arizona Phoenix and Nevada Las Vegas have nearly 100% of facilities classified
# as high water risk, driven by extreme heat, low precipitation, and severe drought
# conditions. In contrast, cooler and wetter regions like the Netherlands, Illinois,
# and North Carolina have predominantly low-risk facilities. This geographic
# concentration of risk suggests that facility siting decisions have outsized
# impact on water sustainability.

# %% [markdown]
# ### 1.4 Summary of Key Findings
#
# 1. **Class balance**: The target is moderately balanced (63/37), suitable for standard classification.
# 2. **Cooling technology** is the strongest operational driver of water use -- evaporative systems use 8x more water than air-cooled.
# 3. **Climate exposure** compounds risk: hot, dry regions face both higher cooling demand and lower water availability.
# 4. **Company-level variation** exists but is secondary to facility-level factors.
# 5. **No missing values** -- the dataset is clean and ready for modeling.

# %% [markdown]
# ---
# ## Part 2: Predictive Analytics (45 points)

# %% [markdown]
# ### 2.1 Data Preparation

# %%
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix,
                             classification_report)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import tensorflow as tf

# Target
target_col = 'high_water_risk'

# Drop ID/leaky columns
drop_cols = ['facility_id', 'latitude', 'longitude',
             'annual_water_consumption_ml',  # Leaky for classification
             'wue_l_per_kwh',  # Directly used in target definition
             'facility_pct_county_water']  # Derived from target-related info

feature_df = df.drop(columns=[target_col] + drop_cols)
y = df[target_col].values

# Encode categorical features
cat_cols = feature_df.select_dtypes(include='object').columns.tolist()
print(f"Categorical columns to encode: {cat_cols}")

label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    feature_df[col] = le.fit_transform(feature_df[col])
    label_encoders[col] = le
    print(f"  {col}: {le.classes_}")

X = feature_df.values
feature_names = feature_df.columns.tolist()
print(f"\nFinal feature set: {feature_names}")
print(f"X shape: {X.shape}, y shape: {y.shape}")

# Train/test split (70/30)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)
print(f"\nTrain: {X_train.shape[0]} samples, Test: {X_test.shape[0]} samples")
print(f"Train target: {np.bincount(y_train)}, Test target: {np.bincount(y_test)}")

# Scale features (for LogReg and MLP)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save preprocessing artifacts
joblib.dump(scaler, MODEL_DIR / 'scaler.joblib')
joblib.dump(label_encoders, MODEL_DIR / 'label_encoders.joblib')
joblib.dump(feature_names, MODEL_DIR / 'feature_names.joblib')
print("\nPreprocessing artifacts saved.")

# %% [markdown]
# ### 2.2 Model 1: Logistic Regression (Baseline)

# %%
print("=" * 60)
print("LOGISTIC REGRESSION (Baseline)")
print("=" * 60)

lr_params = {
    'C': [0.01, 0.1, 1, 10],
    'penalty': ['l1', 'l2'],
    'solver': ['saga'],
    'max_iter': [5000],
}

lr_grid = GridSearchCV(
    LogisticRegression(random_state=42),
    lr_params, cv=5, scoring='f1', n_jobs=-1, verbose=0
)
lr_grid.fit(X_train_scaled, y_train)

lr_best = lr_grid.best_estimator_
lr_pred = lr_best.predict(X_test_scaled)
lr_prob = lr_best.predict_proba(X_test_scaled)[:, 1]

print(f"Best params: {lr_grid.best_params_}")
print(f"Best CV F1: {lr_grid.best_score_:.4f}")
print(f"\nTest Results:")
print(classification_report(y_test, lr_pred, target_names=['Low Risk', 'High Risk']))
joblib.dump(lr_best, MODEL_DIR / 'logistic_regression.joblib')

# %% [markdown]
# ### 2.3 Model 2: Decision Tree

# %%
print("=" * 60)
print("DECISION TREE")
print("=" * 60)

dt_params = {
    'max_depth': [3, 5, 7, 10, None],
    'min_samples_leaf': [5, 10, 20, 50],
    'min_samples_split': [2, 5, 10],
}

dt_grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    dt_params, cv=5, scoring='f1', n_jobs=-1, verbose=0
)
dt_grid.fit(X_train, y_train)

dt_best = dt_grid.best_estimator_
dt_pred = dt_best.predict(X_test)
dt_prob = dt_best.predict_proba(X_test)[:, 1]

print(f"Best params: {dt_grid.best_params_}")
print(f"Best CV F1: {dt_grid.best_score_:.4f}")
print(f"\nTest Results:")
print(classification_report(y_test, dt_pred, target_names=['Low Risk', 'High Risk']))
joblib.dump(dt_best, MODEL_DIR / 'decision_tree.joblib')

# %% [markdown]
# ### 2.4 Model 3: Random Forest

# %%
print("=" * 60)
print("RANDOM FOREST")
print("=" * 60)

rf_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 8, None],
    'min_samples_leaf': [2, 5, 10],
}

rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    rf_params, cv=5, scoring='f1', n_jobs=-1, verbose=0
)
rf_grid.fit(X_train, y_train)

rf_best = rf_grid.best_estimator_
rf_pred = rf_best.predict(X_test)
rf_prob = rf_best.predict_proba(X_test)[:, 1]

print(f"Best params: {rf_grid.best_params_}")
print(f"Best CV F1: {rf_grid.best_score_:.4f}")
print(f"\nTest Results:")
print(classification_report(y_test, rf_pred, target_names=['Low Risk', 'High Risk']))
joblib.dump(rf_best, MODEL_DIR / 'random_forest.joblib')

# %% [markdown]
# ### 2.5 Model 4: XGBoost

# %%
print("=" * 60)
print("XGBOOST")
print("=" * 60)

xgb_params = {
    'n_estimators': [50, 100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.01, 0.1, 0.2],
    'subsample': [0.8, 1.0],
}

xgb_grid = GridSearchCV(
    XGBClassifier(random_state=42, eval_metric='logloss', use_label_encoder=False),
    xgb_params, cv=5, scoring='f1', n_jobs=-1, verbose=0
)
xgb_grid.fit(X_train, y_train)

xgb_best = xgb_grid.best_estimator_
xgb_pred = xgb_best.predict(X_test)
xgb_prob = xgb_best.predict_proba(X_test)[:, 1]

print(f"Best params: {xgb_grid.best_params_}")
print(f"Best CV F1: {xgb_grid.best_score_:.4f}")
print(f"\nTest Results:")
print(classification_report(y_test, xgb_pred, target_names=['Low Risk', 'High Risk']))
joblib.dump(xgb_best, MODEL_DIR / 'xgboost.joblib')

# %% [markdown]
# ### 2.6 Model 5: MLP Neural Network (Keras)
# **(Bonus: Hyperparameter tuning)**

# %%
print("=" * 60)
print("MLP NEURAL NETWORK (Keras)")
print("=" * 60)

from sklearn.model_selection import StratifiedKFold

def build_mlp(hidden_units, dropout_rate, learning_rate, input_dim):
    model = tf.keras.Sequential()
    model.add(tf.keras.layers.Input(shape=(input_dim,)))
    for units in hidden_units:
        model.add(tf.keras.layers.Dense(units, activation='relu'))
        model.add(tf.keras.layers.Dropout(dropout_rate))
    model.add(tf.keras.layers.Dense(1, activation='sigmoid'))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    return model

# Hyperparameter search (manual grid since Keras + GridSearchCV can be tricky)
mlp_configs = [
    {'hidden_units': (64, 32), 'dropout_rate': 0.2, 'learning_rate': 0.001},
    {'hidden_units': (64, 32), 'dropout_rate': 0.3, 'learning_rate': 0.001},
    {'hidden_units': (128, 64), 'dropout_rate': 0.2, 'learning_rate': 0.001},
    {'hidden_units': (128, 64), 'dropout_rate': 0.3, 'learning_rate': 0.01},
    {'hidden_units': (128, 64, 32), 'dropout_rate': 0.2, 'learning_rate': 0.001},
    {'hidden_units': (64, 32), 'dropout_rate': 0.2, 'learning_rate': 0.01},
]

best_mlp_score = 0
best_mlp_config = None
best_mlp_history = None

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

for config in mlp_configs:
    cv_scores = []
    for train_idx, val_idx in skf.split(X_train_scaled, y_train):
        X_cv_train, X_cv_val = X_train_scaled[train_idx], X_train_scaled[val_idx]
        y_cv_train, y_cv_val = y_train[train_idx], y_train[val_idx]

        tf.keras.utils.set_random_seed(42)
        model = build_mlp(config['hidden_units'], config['dropout_rate'],
                         config['learning_rate'], X_train_scaled.shape[1])
        model.fit(X_cv_train, y_cv_train, epochs=100, batch_size=32,
                 validation_data=(X_cv_val, y_cv_val), verbose=0,
                 callbacks=[tf.keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)])

        val_pred = (model.predict(X_cv_val, verbose=0) > 0.5).astype(int).flatten()
        cv_scores.append(f1_score(y_cv_val, val_pred))

    mean_f1 = np.mean(cv_scores)
    print(f"Config {config}: CV F1 = {mean_f1:.4f}")

    if mean_f1 > best_mlp_score:
        best_mlp_score = mean_f1
        best_mlp_config = config

print(f"\nBest MLP config: {best_mlp_config}")
print(f"Best CV F1: {best_mlp_score:.4f}")

# Retrain best config on full training set
tf.keras.utils.set_random_seed(42)
mlp_final = build_mlp(best_mlp_config['hidden_units'], best_mlp_config['dropout_rate'],
                      best_mlp_config['learning_rate'], X_train_scaled.shape[1])
mlp_history = mlp_final.fit(
    X_train_scaled, y_train, epochs=200, batch_size=32,
    validation_split=0.15, verbose=0,
    callbacks=[tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)]
)

mlp_prob = mlp_final.predict(X_test_scaled, verbose=0).flatten()
mlp_pred = (mlp_prob > 0.5).astype(int)

print(f"\nTest Results:")
print(classification_report(y_test, mlp_pred, target_names=['Low Risk', 'High Risk']))
mlp_final.save(MODEL_DIR / 'mlp_model.keras')

# Save training history
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].plot(mlp_history.history['loss'], label='Train Loss')
axes[0].plot(mlp_history.history['val_loss'], label='Val Loss')
axes[0].set_title('MLP Training Loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].legend()

axes[1].plot(mlp_history.history['accuracy'], label='Train Accuracy')
axes[1].plot(mlp_history.history['val_accuracy'], label='Val Accuracy')
axes[1].set_title('MLP Training Accuracy')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy')
axes[1].legend()

plt.tight_layout()
plt.savefig(FIG_DIR / 'mlp_training_history.png', dpi=150, bbox_inches='tight')
plt.close()
print("MLP training history saved.")

# %% [markdown]
# ### 2.7 Model Comparison

# %%
# Collect all results
models_info = {
    'Logistic Regression': {
        'pred': lr_pred, 'prob': lr_prob,
        'best_params': lr_grid.best_params_, 'cv_f1': lr_grid.best_score_,
    },
    'Decision Tree': {
        'pred': dt_pred, 'prob': dt_prob,
        'best_params': dt_grid.best_params_, 'cv_f1': dt_grid.best_score_,
    },
    'Random Forest': {
        'pred': rf_pred, 'prob': rf_prob,
        'best_params': rf_grid.best_params_, 'cv_f1': rf_grid.best_score_,
    },
    'XGBoost': {
        'pred': xgb_pred, 'prob': xgb_prob,
        'best_params': xgb_grid.best_params_, 'cv_f1': xgb_grid.best_score_,
    },
    'MLP (Neural Network)': {
        'pred': mlp_pred, 'prob': mlp_prob,
        'best_params': best_mlp_config, 'cv_f1': best_mlp_score,
    },
}

results = []
for name, info in models_info.items():
    pred = info['pred']
    prob = info['prob']
    results.append({
        'Model': name,
        'Accuracy': accuracy_score(y_test, pred),
        'Precision': precision_score(y_test, pred),
        'Recall': recall_score(y_test, pred),
        'F1 Score': f1_score(y_test, pred),
        'AUC-ROC': roc_auc_score(y_test, prob),
        'CV F1': info['cv_f1'],
        'Best Params': str(info['best_params']),
    })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('F1 Score', ascending=False).reset_index(drop=True)
print("\n" + "=" * 80)
print("MODEL COMPARISON TABLE")
print("=" * 80)
print(results_df[['Model', 'Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC', 'CV F1']].to_string(index=False))

# Save results
results_df.to_csv(MODEL_DIR / 'model_results.csv', index=False)

# %% Model comparison bar chart
fig, ax = plt.subplots(figsize=(12, 6))
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'AUC-ROC']
x = np.arange(len(results_df))
width = 0.15
colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']

for i, metric in enumerate(metrics):
    ax.bar(x + i * width, results_df[metric], width, label=metric, color=colors[i],
           edgecolor='black', linewidth=0.3)

ax.set_xticks(x + width * 2)
ax.set_xticklabels(results_df['Model'], rotation=15, ha='right')
ax.set_ylabel('Score')
ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.set_ylim(0, 1.1)
plt.tight_layout()
plt.savefig(FIG_DIR / 'model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("Model comparison chart saved.")

# %% ROC Curves
fig, ax = plt.subplots(figsize=(8, 8))
colors_roc = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
for (name, info), color in zip(models_info.items(), colors_roc):
    fpr, tpr, _ = roc_curve(y_test, info['prob'])
    auc = roc_auc_score(y_test, info['prob'])
    ax.plot(fpr, tpr, color=color, linewidth=2, label=f'{name} (AUC={auc:.3f})')

ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random (AUC=0.500)')
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate', fontsize=12)
ax.set_title('ROC Curves - All Models', fontsize=14, fontweight='bold')
ax.legend(loc='lower right', fontsize=10)
ax.set_xlim([0, 1])
ax.set_ylim([0, 1.02])
plt.tight_layout()
plt.savefig(FIG_DIR / 'roc_curves.png', dpi=150, bbox_inches='tight')
plt.close()
print("ROC curves saved.")

# %% Confusion matrices
fig, axes = plt.subplots(1, 5, figsize=(22, 4))
for ax, (name, info) in zip(axes, models_info.items()):
    cm = confusion_matrix(y_test, info['pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Low', 'High'], yticklabels=['Low', 'High'])
    ax.set_title(name.replace(' (Neural Network)', '\n(NN)'), fontsize=10)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
plt.suptitle('Confusion Matrices', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(FIG_DIR / 'confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close()
print("Confusion matrices saved.")

# %% [markdown]
# ### 2.8 Model Discussion
#
# All five models achieve strong performance on this classification task, with
# F1 scores above 0.85. The tree-based ensemble methods (Random Forest and XGBoost)
# tend to perform best, leveraging their ability to capture non-linear relationships
# between cooling type, climate conditions, and water risk.
#
# **Key observations:**
# - **Random Forest** and **XGBoost** achieve the highest F1 and AUC-ROC scores,
#   demonstrating robust generalization.
# - **Logistic Regression** serves as a competitive baseline, suggesting that the
#   decision boundary is partially linear.
# - **Decision Tree** achieves good accuracy but lower AUC-ROC, indicating some
#   overfitting to training data despite pruning.
# - **MLP** performs comparably to tree-based models after hyperparameter tuning.
#
# **Trade-offs:** Logistic Regression is the most interpretable but may miss
# interactions. XGBoost offers the best performance but is less interpretable.
# SHAP analysis (Part 3) will help explain the XGBoost/Random Forest predictions.

# %% [markdown]
# ---
# ## Part 3: Explainability (10 points)
#
# ### 3.1 SHAP Analysis

# %%
import shap

# Use the best tree-based model
# Determine which is best between RF and XGBoost
rf_f1 = f1_score(y_test, rf_pred)
xgb_f1 = f1_score(y_test, xgb_pred)
if xgb_f1 >= rf_f1:
    shap_model = xgb_best
    shap_model_name = "XGBoost"
else:
    shap_model = rf_best
    shap_model_name = "Random Forest"

print(f"Using {shap_model_name} for SHAP analysis (best tree-based model)")
print(f"RF F1: {rf_f1:.4f}, XGBoost F1: {xgb_f1:.4f}")

# Create SHAP explainer
X_test_df = pd.DataFrame(X_test, columns=feature_names)
explainer = shap.TreeExplainer(shap_model)
shap_values = explainer.shap_values(X_test_df)

# For XGBoost, shap_values might be 2D (for binary class, single array)
if isinstance(shap_values, list):
    shap_vals = shap_values[1]  # class 1 (high risk)
else:
    shap_vals = shap_values

print(f"SHAP values shape: {shap_vals.shape}")

# %% SHAP Summary (Beeswarm) Plot
fig, ax = plt.subplots(figsize=(10, 8))
shap.summary_plot(shap_vals, X_test_df, show=False, max_display=15)
plt.title(f'SHAP Beeswarm Plot ({shap_model_name})', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / 'shap_beeswarm.png', dpi=150, bbox_inches='tight')
plt.close()
print("SHAP beeswarm plot saved.")

# %% SHAP Bar Plot (mean absolute values)
fig, ax = plt.subplots(figsize=(10, 6))
shap.summary_plot(shap_vals, X_test_df, plot_type='bar', show=False, max_display=15)
plt.title(f'SHAP Feature Importance ({shap_model_name})', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / 'shap_bar.png', dpi=150, bbox_inches='tight')
plt.close()
print("SHAP bar plot saved.")

# %% SHAP Waterfall Plot (individual prediction)
# Find an interesting high-risk prediction
high_risk_indices = np.where(y_test == 1)[0]
# Pick one with high confidence
high_risk_probs = []
for idx in high_risk_indices:
    if hasattr(shap_model, 'predict_proba'):
        prob = shap_model.predict_proba(X_test[idx:idx+1])[0, 1]
    else:
        prob = shap_model.predict(X_test[idx:idx+1])[0]
    high_risk_probs.append(prob)
best_example_idx = high_risk_indices[np.argmax(high_risk_probs)]

print(f"\nWaterfall plot for test sample index {best_example_idx}")
print(f"Actual: High Risk, Predicted probability: {max(high_risk_probs):.3f}")
print(f"Feature values: {dict(zip(feature_names, X_test[best_example_idx]))}")

fig, ax = plt.subplots(figsize=(10, 8))
shap.waterfall_plot(
    shap.Explanation(
        values=shap_vals[best_example_idx],
        base_values=explainer.expected_value if not isinstance(explainer.expected_value, list)
                    else explainer.expected_value[1],
        data=X_test_df.iloc[best_example_idx],
        feature_names=feature_names
    ),
    show=False, max_display=12
)
plt.title(f'SHAP Waterfall: High-Risk Facility Prediction', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(FIG_DIR / 'shap_waterfall.png', dpi=150, bbox_inches='tight')
plt.close()
print("SHAP waterfall plot saved.")

# Save SHAP values for Streamlit
joblib.dump(shap_vals, MODEL_DIR / 'shap_values.joblib')
joblib.dump(explainer.expected_value, MODEL_DIR / 'shap_expected_value.joblib')
print("SHAP artifacts saved.")

# %% [markdown]
# ### SHAP Interpretation
#
# **Which features have the strongest impact?**
# The SHAP analysis reveals that `water_per_mw_capacity` (water consumption normalized
# by IT capacity), `cooling_energy_mwh`, `drought_index_spei`, and `cooling_type`
# are the most influential features for predicting water risk. This aligns with
# domain knowledge: facilities with high water intensity per unit of computing
# capacity, high cooling energy requirements, and severe drought exposure are
# most likely to be classified as high water risk.
#
# **Direction of impact:**
# - Higher `water_per_mw_capacity` strongly pushes predictions toward high risk.
# - More negative `drought_index_spei` (severe drought) increases risk.
# - Higher `cooling_energy_mwh` increases risk (more cooling = more water).
# - `cooling_type` matters: evaporative systems increase risk while air-cooled reduce it.
# - Higher `renewable_energy_pct` slightly reduces risk (greener operators tend to
#   have better water management).
#
# **Decision-maker insights:**
# These findings suggest three actionable strategies for reducing water risk:
# 1. **Transition to low-water cooling** (air-cooled or liquid immersion) in drought-prone regions.
# 2. **Site selection**: Avoid concentrating new capacity in regions with SPEI < -1.0.
# 3. **Efficiency improvements**: Reduce water-per-MW through better WUE engineering.

# %% Save all metadata for Streamlit
metadata = {
    'feature_names': feature_names,
    'cat_cols': cat_cols,
    'target_col': target_col,
    'drop_cols': drop_cols,
    'best_model_name': shap_model_name,
    'model_results': results,
    'best_mlp_config': best_mlp_config,
    'n_train': int(X_train.shape[0]),
    'n_test': int(X_test.shape[0]),
}
with open(MODEL_DIR / 'metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2, default=str)

# Save test data for Streamlit interactive prediction
joblib.dump({'X_test': X_test, 'X_test_scaled': X_test_scaled,
             'y_test': y_test, 'X_test_df': X_test_df}, MODEL_DIR / 'test_data.joblib')
# Save the feature dataframe info for interactive prediction
joblib.dump(feature_df.describe(), MODEL_DIR / 'feature_stats.joblib')
print("\nAll artifacts saved to:", MODEL_DIR)
print("All figures saved to:", FIG_DIR)
print("\nDone! Ready for Streamlit app.")
