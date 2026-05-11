"""
=============================================================================
DDAW Project — Step 4: Disney + Hulu Merger Analysis
=============================================================================
Goal: Analyze the strategic impact of Disney's Hulu acquisition on its
      streaming content strategy.

Timeline:
  - 2019: Disney acquires majority stake in Hulu
  - 2025 July: Disney completes 100% acquisition
  - 2026 Feb: All Hulu content migrated to Disney+

Analysis:
  A) Pre-merger: Disney+ vs Hulu vs Netflix vs Prime Video (4 players)
  B) Post-merger: Disney Camp (D+ + Hulu) vs Netflix vs Prime Video
  C) Complementarity: How Disney+ and Hulu fill each other's gaps
  D) Strategic recommendations

Data: Cross-platform dataset (has Hulu 0/1 flags) for volume/rating,
      Catalog data for genre-level analysis.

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
import warnings
warnings.filterwarnings('ignore')

import os
os.makedirs('outputs', exist_ok=True)

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
sns.set_style("whitegrid")

# %%
# =============================================================================
# 1. LOAD DATA
# =============================================================================

platform_long = pd.read_csv('data/processed_platform_long.csv')
combined = pd.read_csv('data/processed_combined.csv')
catalog_genres = pd.read_csv('data/processed_catalog_genres.csv')

# Also load gap analysis from Step 1
try:
    gap_df = pd.read_csv('data/processed_gap_analysis.csv', index_col=0)
    print(f"Gap analysis loaded: {gap_df.shape}")
except:
    gap_df = None
    print("Gap analysis not found, will compute from scratch")

print(f"Platform long: {platform_long.shape}")
print(f"Combined:      {combined.shape}")

# %%
# =============================================================================
# PART A: PRE-MERGER COMPARISON (4 independent players)
# =============================================================================

print("\n" + "=" * 60)
print("PART A: PRE-MERGER — 4 Independent Players")
print("=" * 60)

# Content volume and ratings per platform
platforms = ['Netflix', 'Hulu', 'Prime Video', 'Disney+']
pre_merger = {}

for p in platforms:
    pdata = platform_long[platform_long['platform'] == p]
    rt = pd.to_numeric(pdata['Rotten Tomatoes'], errors='coerce')
    pre_merger[p] = {
        'count': len(pdata),
        'movies': (pdata['content_type'] == 'movie').sum(),
        'tvshows': (pdata['content_type'] == 'tvshow').sum(),
        'rt_mean': rt.mean(),
        'rt_median': rt.median(),
        'movie_pct': (pdata['content_type'] == 'movie').mean() * 100,
    }

pre_df = pd.DataFrame(pre_merger).T
print("\nPre-Merger Platform Comparison:")
print(pre_df.round(1))

# %%
# =============================================================================
# PART B: POST-MERGER — Disney Camp vs Competitors
# =============================================================================

print("\n" + "=" * 60)
print("PART B: POST-MERGER — Disney Camp vs Competitors")
print("=" * 60)

# Create merged "Disney Camp" = Disney+ + Hulu content
# From cross-platform data, a title is in Disney Camp if Disney+=1 OR Hulu=1

combined['Disney Camp'] = ((combined['Disney+'] == 1) |
                           (combined['Hulu'] == 1)).astype(int)

# Build post-merger platform long format
post_records = []
post_platforms = {
    'Disney Camp': 'Disney Camp',
    'Netflix': 'Netflix',
    'Prime Video': 'Prime Video'
}

for _, row in combined.iterrows():
    # Disney Camp
    if row.get('Disney+', 0) == 1 or row.get('Hulu', 0) == 1:
        record = row.to_dict()
        record['platform_post'] = 'Disney Camp'
        post_records.append(record)
    # Netflix
    if row.get('Netflix', 0) == 1:
        record = row.to_dict()
        record['platform_post'] = 'Netflix'
        post_records.append(record)
    # Prime Video
    if row.get('Prime Video', 0) == 1:
        record = row.to_dict()
        record['platform_post'] = 'Prime Video'
        post_records.append(record)

post_long = pd.DataFrame(post_records)
print(f"Post-merger long format: {post_long.shape}")
print(f"\nPost-merger content volume:")
print(post_long['platform_post'].value_counts())

# %%
# --- Comparison visualization: Pre vs Post merger ---

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Chart 1: Content volume comparison
ax = axes[0]
pre_counts = platform_long['platform'].value_counts().reindex(platforms)
post_counts = post_long['platform_post'].value_counts()

x = np.arange(3)
width = 0.35

# Pre-merger bars (Disney+ and Hulu separate)
pre_disney = pre_counts.get('Disney+', 0)
pre_hulu = pre_counts.get('Hulu', 0)
pre_vals = [pre_counts.get('Netflix', 0),
            pre_disney + pre_hulu,  # Show combined for comparison
            pre_counts.get('Prime Video', 0)]
post_vals = [post_counts.get('Netflix', 0),
             post_counts.get('Disney Camp', 0),
             post_counts.get('Prime Video', 0)]

labels_post = ['Netflix', 'Disney Camp\n(D+ + Hulu)', 'Prime Video']
colors_pre = ['#E50914', '#888888', '#00A8E1']
colors_post = ['#E50914', '#113CCF', '#00A8E1']

bars1 = ax.bar(x - width/2, pre_vals, width, label='Pre (D+ + Hulu separate)',
               color=colors_pre, alpha=0.5)
bars2 = ax.bar(x + width/2, post_vals, width, label='Post (Disney Camp)',
               color=colors_post)
ax.set_xticks(x)
ax.set_xticklabels(labels_post, fontsize=10)
ax.set_ylabel('Number of Titles')
ax.set_title('Content Volume: Pre vs Post Merger')
ax.legend(fontsize=9)

for bar, v in zip(bars2, post_vals):
    ax.text(bar.get_x() + bar.get_width()/2, v + 30,
            f'{v:,}', ha='center', fontsize=9, fontweight='bold')

# Chart 2: RT score comparison (post-merger)
ax = axes[1]
post_platforms_list = ['Netflix', 'Disney Camp', 'Prime Video']
rt_data = []
for p in post_platforms_list:
    rt = pd.to_numeric(
        post_long[post_long['platform_post'] == p]['Rotten Tomatoes'],
        errors='coerce'
    ).dropna()
    rt_data.append(rt)

bp = ax.boxplot(rt_data, labels=post_platforms_list, patch_artist=True,
                medianprops=dict(color='black', linewidth=2))
for patch, color in zip(bp['boxes'], colors_post):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax.set_ylabel('Rotten Tomatoes Score')
ax.set_title('Rating Distribution: Post-Merger')

# Chart 3: Content type mix (post-merger)
ax = axes[2]
post_mix = post_long.groupby(['platform_post', 'content_type']).size().unstack(fill_value=0)
post_mix = post_mix.reindex(post_platforms_list)
post_pct = post_mix.div(post_mix.sum(axis=1), axis=0) * 100
post_pct.plot(kind='bar', stacked=True, ax=ax, color=['#4ECDC4', '#FF6B6B'])
ax.set_title('Content Mix: Post-Merger')
ax.set_ylabel('Percentage (%)')
ax.set_xticklabels(post_platforms_list, rotation=0, fontsize=10)
ax.legend(title='Type', fontsize=9)

plt.suptitle('Impact of Disney + Hulu Merger on Competitive Landscape',
             fontsize=15, y=1.03)
plt.tight_layout()
plt.savefig('outputs/10_merger_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: outputs/10_merger_comparison.png")

# %%
# =============================================================================
# PART C: COMPLEMENTARITY ANALYSIS
# =============================================================================

print("\n" + "=" * 60)
print("PART C: DISNEY+ AND HULU COMPLEMENTARITY")
print("=" * 60)

# --- C1: Age Rating Complementarity ---
disney_content = platform_long[platform_long['platform'] == 'Disney+']
hulu_content = platform_long[platform_long['platform'] == 'Hulu']

print("\nAge Rating Distribution:")
print(f"{'Rating':<12} {'Disney+':>10} {'Hulu':>10}")
print("-" * 35)

age_ratings = ['all', '7+', '13+', '16+', '18+']
dp_age = disney_content['Age'].value_counts(normalize=True) * 100
hulu_age = hulu_content['Age'].value_counts(normalize=True) * 100

for rating in age_ratings:
    dp_val = dp_age.get(rating, 0)
    hulu_val = hulu_age.get(rating, 0)
    print(f"{rating:<12} {dp_val:>9.1f}% {hulu_val:>9.1f}%")

# --- C2: Content Type Complementarity ---
print(f"\nContent Type:")
dp_movie_pct = (disney_content['content_type'] == 'movie').mean() * 100
hulu_movie_pct = (hulu_content['content_type'] == 'movie').mean() * 100
print(f"  Disney+ movie share: {dp_movie_pct:.1f}%")
print(f"  Hulu movie share:    {hulu_movie_pct:.1f}%")

# --- C3: Rating Complementarity ---
dp_rt = pd.to_numeric(disney_content['Rotten Tomatoes'], errors='coerce').dropna()
hulu_rt = pd.to_numeric(hulu_content['Rotten Tomatoes'], errors='coerce').dropna()

print(f"\nRotten Tomatoes Scores:")
print(f"  Disney+ mean: {dp_rt.mean():.1f}, median: {dp_rt.median():.0f}")
print(f"  Hulu mean:    {hulu_rt.mean():.1f}, median: {hulu_rt.median():.0f}")

# KS test
ks_stat, p_val = stats.ks_2samp(dp_rt, hulu_rt)
sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else "n.s."
print(f"  KS test: stat={ks_stat:.4f}, p={p_val:.2e} {sig}")

# %%
# --- Complementarity Visualization ---

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# Chart 1: Age rating comparison
ax = axes[0]
x = np.arange(len(age_ratings))
width = 0.35
dp_vals = [dp_age.get(r, 0) for r in age_ratings]
hulu_vals = [hulu_age.get(r, 0) for r in age_ratings]

ax.bar(x - width/2, dp_vals, width, label='Disney+', color='#113CCF')
ax.bar(x + width/2, hulu_vals, width, label='Hulu', color='#1CE783')
ax.set_xticks(x)
ax.set_xticklabels(age_ratings)
ax.set_ylabel('Percentage (%)')
ax.set_title('Age Rating: Disney+ vs Hulu')
ax.legend()

# Annotation
ax.annotate('Disney+ = Family\nfocused', xy=(0, dp_vals[0]),
            xytext=(1.5, dp_vals[0] + 5),
            fontsize=9, color='#113CCF', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#113CCF'))

# Chart 2: RT score distributions
ax = axes[1]
ax.hist(dp_rt, bins=20, alpha=0.6, label=f'Disney+ (n={len(dp_rt)})',
        color='#113CCF')
ax.hist(hulu_rt, bins=20, alpha=0.6, label=f'Hulu (n={len(hulu_rt)})',
        color='#1CE783')
ax.set_xlabel('Rotten Tomatoes Score')
ax.set_ylabel('Count')
ax.set_title('Rating Distributions')
ax.legend()

# Chart 3: Content overlap analysis
ax = axes[2]
# How many titles are on BOTH Disney+ and Hulu?
both = combined[(combined['Disney+'] == 1) & (combined['Hulu'] == 1)]
only_dp = combined[(combined['Disney+'] == 1) & (combined['Hulu'] == 0)]
only_hulu = combined[(combined['Disney+'] == 0) & (combined['Hulu'] == 1)]

overlap_data = {
    'Disney+ only': len(only_dp),
    'Both': len(both),
    'Hulu only': len(only_hulu),
}

colors_overlap = ['#113CCF', '#8B5CF6', '#1CE783']
bars = ax.bar(overlap_data.keys(), overlap_data.values(), color=colors_overlap)
ax.set_ylabel('Number of Titles')
ax.set_title('Content Overlap')
for bar, v in zip(bars, overlap_data.values()):
    ax.text(bar.get_x() + bar.get_width()/2, v + 20,
            str(v), ha='center', fontsize=11, fontweight='bold')

# Calculate overlap percentage
total_disney_camp = len(only_dp) + len(both) + len(only_hulu)
overlap_pct = len(both) / total_disney_camp * 100 if total_disney_camp > 0 else 0
ax.text(0.5, 0.95, f'Overlap: {overlap_pct:.1f}% of combined library',
        transform=ax.transAxes, ha='center', fontsize=10,
        style='italic', color='gray')

plt.suptitle('Disney+ and Hulu: Complementary Content Strategies',
             fontsize=15, y=1.03)
plt.tight_layout()
plt.savefig('outputs/11_merger_complementarity.png', dpi=150,
            bbox_inches='tight')
plt.close()
print("✓ Saved: outputs/11_merger_complementarity.png")

# %%
# =============================================================================
# PART D: POST-MERGER CONTENT GAP RE-ANALYSIS
# =============================================================================

print("\n" + "=" * 60)
print("PART D: POST-MERGER CONTENT GAP")
print("=" * 60)

# Re-do the genre gap analysis but with Disney Camp = Disney+ genres
# We only have catalog genre data for Disney+ (not Hulu separately)
# So we note this limitation and focus on what the merger means strategically

# From Step 1's gap analysis, we know Disney+'s gaps:
if gap_df is not None:
    print("\nDisney+ standalone gaps (from Step 1):")
    print(gap_df.round(2))

    # Analyze: which of Disney+'s gaps could Hulu fill?
    # Hulu is known for: Drama, Horror, Thriller, mature content
    hulu_strengths = ['Drama', 'Horror', 'Thriller', 'Suspense', 'Action']

    print(f"\n--- Merger Impact on Content Gaps ---")
    print(f"Hulu's known strengths: {hulu_strengths}")
    print(f"\nGaps likely to be REDUCED by Hulu merger:")

    for genre in hulu_strengths:
        if genre in gap_df.index:
            gap_val = gap_df.loc[genre, 'Gap Score (pp)']
            if gap_val < 0:
                print(f"  {genre}: was {gap_val:+.1f}pp → "
                      f"likely improved with Hulu's {genre.lower()} library")

    print(f"\nGaps likely UNCHANGED (Hulu doesn't help):")
    unchanged = ['International Movies', 'International TV Shows']
    for genre in unchanged:
        if genre in gap_df.index:
            gap_val = gap_df.loc[genre, 'Gap Score (pp)']
            print(f"  {genre}: {gap_val:+.1f}pp → "
                  f"still a gap (neither D+ nor Hulu strong here)")

# %%
# =============================================================================
# PART E: STRATEGIC SUMMARY
# =============================================================================

print("\n" + "=" * 60)
print("STRATEGIC SUMMARY: MERGER IMPLICATIONS")
print("=" * 60)

disney_camp_count = len(only_dp) + len(both) + len(only_hulu)
netflix_count = combined['Netflix'].sum()
prime_count = combined['Prime Video'].sum()

print(f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. SCALE: Disney Camp ({disney_camp_count:,} titles) now competes more
   directly with Netflix ({netflix_count:,}) and Prime ({prime_count:,})
   in content volume.

2. AUDIENCE COVERAGE: Disney+ (family, all ages) + Hulu (mature, 18+)
   together cover the full age spectrum.
   - Disney+ alone: {dp_age.get('all', 0):.0f}% "all ages" content
   - Hulu fills the gap: {hulu_age.get('18+', 0):.0f}% "18+" content

3. CONTENT OVERLAP: Only {overlap_pct:.1f}% of titles appear on both,
   meaning the merger adds mostly unique content — high complementarity.

4. GENRE GAPS ADDRESSED: Hulu likely reduces Disney+'s gaps in
   Drama, Action, Suspense, Horror, and Thriller categories.

5. REMAINING GAPS: International content (movies + TV shows) remains
   the largest unfilled gap — potential area for future investment.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
""")

print("✓ Step 4 complete!")
print("  - outputs/10_merger_comparison.png")
print("  - outputs/11_merger_complementarity.png")
print("\n→ All analysis complete! Ready to build the poster.")
