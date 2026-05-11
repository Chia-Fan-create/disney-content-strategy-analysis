"""
=============================================================================
DDAW Project — Step 2: ML Success Factor Prediction
=============================================================================
Goal: Predict what content characteristics drive high ratings on Disney+
      and competing platforms, using Random Forest and XGBoost.

Key challenge: The cross-platform dataset has ratings but no genres.
Solution: Merge genre info from catalog datasets via fuzzy title matching.

Prerequisite: Run Step 1 first.
=============================================================================
"""

# %%
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (mean_squared_error, r2_score,
                             accuracy_score, classification_report,
                             confusion_matrix)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

import os
os.makedirs('outputs', exist_ok=True)

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
sns.set_style("whitegrid")

# Try importing XGBoost
try:
    from xgboost import XGBRegressor, XGBClassifier
    HAS_XGBOOST = True
    print("✓ XGBoost available")
except ImportError:
    HAS_XGBOOST = False
    print("⚠ XGBoost not installed. Run: pip install xgboost")

# %%
# =============================================================================
# 1. LOAD DATA
# =============================================================================

platform_long = pd.read_csv('data/processed_platform_long.csv')
disney_plus = pd.read_csv('data/disney_plus_titles.csv')
netflix = pd.read_csv('data/netflix_titles.csv')
amazon = pd.read_csv('data/amazon_prime_titles.csv')

print(f"Platform long:  {platform_long.shape}")
print(f"Disney+ catalog: {disney_plus.shape}")
print(f"Netflix catalog: {netflix.shape}")
print(f"Amazon catalog:  {amazon.shape}")

# %%
# =============================================================================
# 2. MERGE GENRE INFO FROM CATALOGS
# =============================================================================
# Strategy: Match titles between cross-platform data and catalogs
# to bring in genre (listed_in) information.

print("\n" + "=" * 60)
print("MERGING GENRE INFO FROM CATALOGS")
print("=" * 60)

# Combine all catalogs with their genre info
catalogs = []
for df, name in [(disney_plus, 'Disney+'), (netflix, 'Netflix'),
                 (amazon, 'Prime Video')]:
    temp = df[['title', 'listed_in']].copy()
    temp.columns = ['Title_catalog', 'genres_raw']
    temp['catalog_source'] = name
    catalogs.append(temp)

all_catalogs = pd.concat(catalogs, ignore_index=True)
all_catalogs['title_clean'] = all_catalogs['Title_catalog'].str.lower().str.strip()
all_catalogs = all_catalogs.drop_duplicates(subset='title_clean', keep='first')

print(f"Unique catalog titles: {len(all_catalogs)}")

# Clean the cross-platform titles for matching
platform_long['title_clean'] = platform_long['Title'].str.lower().str.strip()

# Merge on cleaned title
merged = platform_long.merge(
    all_catalogs[['title_clean', 'genres_raw']],
    on='title_clean',
    how='left'
)

match_rate = merged['genres_raw'].notna().mean() * 100
print(f"Genre match rate: {match_rate:.1f}%")
print(f"Matched: {merged['genres_raw'].notna().sum()} / {len(merged)}")

# %%
# =============================================================================
# 3. FEATURE ENGINEERING
# =============================================================================

print("\n" + "=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

ml_data = merged.copy()

# --- Target: Rotten Tomatoes score ---
ml_data['Rotten Tomatoes'] = pd.to_numeric(
    ml_data['Rotten Tomatoes'], errors='coerce'
)
ml_data = ml_data.dropna(subset=['Rotten Tomatoes'])
print(f"Records with RT scores: {len(ml_data)}")

# --- Genre features (from merged catalog data) ---
# Extract top genres as binary features
genre_mapping = {
    'Dramas': 'Drama', 'Comedies': 'Comedy',
    'Documentaries': 'Documentary', 'Thrillers': 'Thriller',
    'Children & Family Movies': 'Kids', 'Action & Adventure': 'Action',
}

top_genre_names = ['Drama', 'Comedy', 'Action', 'Documentary', 'Animation',
                   'Kids', 'Horror', 'Thriller', 'Romance', 'Suspense',
                   'International Movies', 'International TV Shows']

for genre in top_genre_names:
    ml_data[f'genre_{genre.lower().replace(" ", "_")}'] = 0

for idx, row in ml_data.iterrows():
    if pd.notna(row['genres_raw']):
        genres_str = str(row['genres_raw'])
        # Apply mapping
        for old, new in genre_mapping.items():
            genres_str = genres_str.replace(old, new)
        genres_list = [g.strip() for g in genres_str.split(',')]
        for genre in top_genre_names:
            if any(genre.lower() in g.lower() for g in genres_list):
                ml_data.at[idx, f'genre_{genre.lower().replace(" ", "_")}'] = 1

genre_cols = [c for c in ml_data.columns if c.startswith('genre_')]
print(f"\nGenre features created: {len(genre_cols)}")
genre_coverage = ml_data[genre_cols].sum(axis=1)
print(f"Records with at least 1 genre: {(genre_coverage > 0).sum()} "
      f"({(genre_coverage > 0).mean()*100:.1f}%)")

# --- Platform features ---
ml_data['is_netflix'] = (ml_data['platform'] == 'Netflix').astype(int)
ml_data['is_hulu'] = (ml_data['platform'] == 'Hulu').astype(int)
ml_data['is_prime'] = (ml_data['platform'] == 'Prime Video').astype(int)
ml_data['is_disney'] = (ml_data['platform'] == 'Disney+').astype(int)

# --- Content type ---
ml_data['is_movie'] = (ml_data['content_type'] == 'movie').astype(int)

# --- Year features ---
ml_data['Year'] = pd.to_numeric(ml_data['Year'], errors='coerce')
ml_data['is_recent'] = (ml_data['Year'] >= 2015).astype(int)
ml_data['years_since_2000'] = (ml_data['Year'] - 2000).clip(lower=0)

# --- Age rating ---
age_map = {'all': 0, '7+': 1, '13+': 2, '16+': 3, '18+': 4}
ml_data['age_numeric'] = ml_data['Age'].map(age_map).fillna(2)

# --- Multi-platform availability ---
ml_data['platform_count'] = 0
for p in ['Netflix', 'Hulu', 'Prime Video', 'Disney+']:
    if p in ml_data.columns:
        ml_data['platform_count'] += ml_data[p].fillna(0).astype(int)

# --- Binary target: high rated (RT >= 70) ---
ml_data['high_rated'] = (ml_data['Rotten Tomatoes'] >= 70).astype(int)

print(f"\nTarget distribution:")
print(f"  High rated (RT>=70): {ml_data['high_rated'].sum()} "
      f"({ml_data['high_rated'].mean()*100:.1f}%)")
print(f"  Low rated  (RT<70):  {(1-ml_data['high_rated']).sum()} "
      f"({(1-ml_data['high_rated'].mean())*100:.1f}%)")

# %%
# =============================================================================
# 4. BUILD ML MODELS
# =============================================================================

print("\n" + "=" * 60)
print("ML MODEL TRAINING")
print("=" * 60)

# Define feature set
feature_cols = (
    ['is_movie', 'Year', 'age_numeric', 'is_recent',
     'years_since_2000', 'platform_count',
     'is_netflix', 'is_hulu', 'is_prime', 'is_disney']
    + genre_cols
)

# Drop rows with NaN in features
ml_ready = ml_data[feature_cols + ['Rotten Tomatoes', 'high_rated']].dropna()
print(f"ML-ready records: {len(ml_ready)}")

X = ml_ready[feature_cols]
y_reg = ml_ready['Rotten Tomatoes']       # For regression
y_clf = ml_ready['high_rated']             # For classification

# Train/test split
X_train, X_test, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)
_, _, y_train_clf, y_test_clf = train_test_split(
    X, y_clf, test_size=0.2, random_state=42
)

# %%
# --- 4a. Random Forest Regressor (predict RT score) ---

print("\n--- Random Forest Regressor ---")
rf_reg = RandomForestRegressor(
    n_estimators=200, max_depth=15, min_samples_leaf=5,
    random_state=42, n_jobs=-1
)
rf_reg.fit(X_train, y_train_reg)

y_pred_rf = rf_reg.predict(X_test)
rmse_rf = np.sqrt(mean_squared_error(y_test_reg, y_pred_rf))
r2_rf = r2_score(y_test_reg, y_pred_rf)

print(f"  RMSE: {rmse_rf:.2f}")
print(f"  R²:   {r2_rf:.4f}")

# Cross-validation
cv_scores_rf = cross_val_score(rf_reg, X, y_reg, cv=5,
                                scoring='neg_root_mean_squared_error')
print(f"  CV RMSE: {-cv_scores_rf.mean():.2f} ± {cv_scores_rf.std():.2f}")

# %%
# --- 4b. XGBoost Regressor ---

if HAS_XGBOOST:
    print("\n--- XGBoost Regressor ---")
    xgb_reg = XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        random_state=42, verbosity=0
    )
    xgb_reg.fit(X_train, y_train_reg)

    y_pred_xgb = xgb_reg.predict(X_test)
    rmse_xgb = np.sqrt(mean_squared_error(y_test_reg, y_pred_xgb))
    r2_xgb = r2_score(y_test_reg, y_pred_xgb)

    print(f"  RMSE: {rmse_xgb:.2f}")
    print(f"  R²:   {r2_xgb:.4f}")

    cv_scores_xgb = cross_val_score(xgb_reg, X, y_reg, cv=5,
                                     scoring='neg_root_mean_squared_error')
    print(f"  CV RMSE: {-cv_scores_xgb.mean():.2f} ± {cv_scores_xgb.std():.2f}")

# %%
# --- 4c. Random Forest Classifier (predict high_rated) ---

print("\n--- Random Forest Classifier ---")
rf_clf = RandomForestClassifier(
    n_estimators=200, max_depth=15, min_samples_leaf=5,
    random_state=42, n_jobs=-1
)
rf_clf.fit(X_train, y_train_clf)

y_pred_clf = rf_clf.predict(X_test)
acc_rf = accuracy_score(y_test_clf, y_pred_clf)
print(f"  Accuracy: {acc_rf:.4f}")
print(f"\n  Classification Report:")
print(classification_report(y_test_clf, y_pred_clf,
                            target_names=['Low rated', 'High rated']))

# %%
# =============================================================================
# 5. FEATURE IMPORTANCE ANALYSIS
# =============================================================================

print("\n" + "=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)

# Get feature importances from the best model
rf_importance = pd.DataFrame({
    'feature': feature_cols,
    'importance_rf': rf_reg.feature_importances_
}).sort_values('importance_rf', ascending=False)

if HAS_XGBOOST:
    xgb_importance = pd.DataFrame({
        'feature': feature_cols,
        'importance_xgb': xgb_reg.feature_importances_
    })
    importance_df = rf_importance.merge(xgb_importance, on='feature')
    importance_df = importance_df.sort_values('importance_rf', ascending=False)
else:
    importance_df = rf_importance.copy()

# Clean feature names for display
def clean_name(name):
    return (name.replace('genre_', 'Genre: ')
                .replace('is_', '')
                .replace('_', ' ')
                .title())

importance_df['display_name'] = importance_df['feature'].apply(clean_name)

print("\nTop 15 Features (Random Forest):")
for i, row in importance_df.head(15).iterrows():
    bar = '█' * int(row['importance_rf'] * 100)
    print(f"  {row['display_name']:30s} {row['importance_rf']:.4f} {bar}")

# %%
# --- Feature Importance Visualization ---

fig, axes = plt.subplots(1, 2 if HAS_XGBOOST else 1,
                          figsize=(14 if HAS_XGBOOST else 8, 8))

if not HAS_XGBOOST:
    axes = [axes]

# Random Forest importance
ax = axes[0]
top15 = importance_df.head(15).sort_values('importance_rf', ascending=True)
colors = []
for f in top15['feature']:
    if f.startswith('genre_'):
        colors.append('#1D9E75')
    elif f.startswith('is_') and f != 'is_movie' and f != 'is_recent':
        colors.append('#113CCF')
    else:
        colors.append('#E24B4A')

ax.barh(top15['display_name'], top15['importance_rf'], color=colors)
ax.set_xlabel('Feature Importance')
ax.set_title('Random Forest — Top 15 Features')

# Add legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#1D9E75', label='Genre'),
    Patch(facecolor='#113CCF', label='Platform'),
    Patch(facecolor='#E24B4A', label='Content attribute'),
]
ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

# XGBoost importance
if HAS_XGBOOST:
    ax = axes[1]
    top15_xgb = importance_df.nlargest(15, 'importance_xgb').sort_values(
        'importance_xgb', ascending=True
    )
    colors_xgb = []
    for f in top15_xgb['feature']:
        if f.startswith('genre_'):
            colors_xgb.append('#1D9E75')
        elif f.startswith('is_') and f != 'is_movie' and f != 'is_recent':
            colors_xgb.append('#113CCF')
        else:
            colors_xgb.append('#E24B4A')

    ax.barh(top15_xgb['display_name'], top15_xgb['importance_xgb'],
            color=colors_xgb)
    ax.set_xlabel('Feature Importance')
    ax.set_title('XGBoost — Top 15 Features')
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

plt.suptitle('What Drives High Ratings on Streaming Platforms?',
             fontsize=15, y=1.02)
plt.tight_layout()
plt.savefig('outputs/06_feature_importance.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: outputs/06_feature_importance.png")

# %%
# =============================================================================
# 6. DISNEY+ SPECIFIC INSIGHTS
# =============================================================================

print("\n" + "=" * 60)
print("DISNEY+ SPECIFIC INSIGHTS")
print("=" * 60)

# What does the model say about Disney+ content specifically?
disney_data = ml_ready[ml_ready['is_disney'] == 1]
other_data = ml_ready[ml_ready['is_disney'] == 0]

print(f"\nDisney+ content in ML dataset: {len(disney_data)}")
print(f"Other platforms: {len(other_data)}")

# Compare average feature values
print(f"\nDisney+ vs Others — Key Differences:")
for col in genre_cols:
    d_mean = disney_data[col].mean()
    o_mean = other_data[col].mean()
    if abs(d_mean - o_mean) > 0.05:  # Only show meaningful differences
        name = clean_name(col)
        print(f"  {name:35s}  Disney+: {d_mean:.2f}  Others: {o_mean:.2f}  "
              f"Diff: {d_mean - o_mean:+.2f}")

# Mean RT scores
print(f"\nMean Rotten Tomatoes:")
print(f"  Disney+: {disney_data['Rotten Tomatoes'].mean():.1f}")
print(f"  Others:  {other_data['Rotten Tomatoes'].mean():.1f}")

# %%
# =============================================================================
# 7. MODEL COMPARISON SUMMARY
# =============================================================================

print("\n" + "=" * 60)
print("MODEL COMPARISON SUMMARY")
print("=" * 60)

summary = {
    'Model': ['Random Forest'],
    'RMSE': [rmse_rf],
    'R²': [r2_rf],
    'CV RMSE': [-cv_scores_rf.mean()]
}

if HAS_XGBOOST:
    summary['Model'].append('XGBoost')
    summary['RMSE'].append(rmse_xgb)
    summary['R²'].append(r2_xgb)
    summary['CV RMSE'].append(-cv_scores_xgb.mean())

summary_df = pd.DataFrame(summary)
print(summary_df.to_string(index=False))

# Save model results
importance_df.to_csv('data/processed_feature_importance.csv', index=False)
summary_df.to_csv('data/processed_model_summary.csv', index=False)

print("\n✓ Step 2 complete!")
print("  - outputs/06_feature_importance.png")
print("  - data/processed_feature_importance.csv")
print("  - data/processed_model_summary.csv")
print("\n→ Next: Run Step 3 (Trend Analysis)")
