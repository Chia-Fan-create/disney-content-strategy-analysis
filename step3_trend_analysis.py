"""
=============================================================================
DDAW Project — Step 3: Genre Trend Analysis
=============================================================================
Goal: Detect which content genres are rising vs declining over time,
      and identify trend-based opportunities for Disney+.

Uses catalog data (Disney+, Netflix, Prime Video) which have
release_year and listed_in (genres).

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
import warnings
warnings.filterwarnings('ignore')

import os
os.makedirs('outputs', exist_ok=True)

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
sns.set_style("whitegrid")

# %%
# =============================================================================
# 1. LOAD AND PREPARE DATA
# =============================================================================

disney_plus = pd.read_csv('data/disney_plus_titles.csv')
netflix = pd.read_csv('data/netflix_titles.csv')
amazon = pd.read_csv('data/amazon_prime_titles.csv')

# Combine catalogs
catalogs = []
for df, name in [(disney_plus, 'Disney+'), (netflix, 'Netflix'),
                 (amazon, 'Prime Video')]:
    temp = df.copy()
    temp['platform'] = name
    catalogs.append(temp)

catalog = pd.concat(catalogs, ignore_index=True)
print(f"Combined catalog: {catalog.shape}")

# Clean year
catalog['release_year'] = pd.to_numeric(catalog['release_year'], errors='coerce')

# Standardize genres
genre_mapping = {
    'Dramas': 'Drama', 'Comedies': 'Comedy',
    'Documentaries': 'Documentary', 'Thrillers': 'Thriller',
    'Children & Family Movies': 'Kids', 'Action & Adventure': 'Action',
    'Romantic Movies': 'Romance', 'Romantic TV Shows': 'Romance',
    'Crime TV Shows': 'Crime', 'TV Comedies': 'Comedy',
    'TV Dramas': 'Drama', 'TV Action & Adventure': 'Action',
    'TV Horror': 'Horror', 'TV Mysteries': 'Mystery',
    'TV Thrillers': 'Thriller', 'Sci-Fi & Fantasy': 'Sci-Fi',
    'TV Sci-Fi & Fantasy': 'Sci-Fi',
    'Stand-Up Comedy': 'Comedy', 'Stand-Up Comedy & Talk Shows': 'Comedy',
    'Anime Features': 'Anime', 'Anime Series': 'Anime',
    'Music & Musicals': 'Musical',
    'Reality TV': 'Reality',
    'Docuseries': 'Documentary',
    'Family Movies': 'Kids',
}

catalog['genres_raw'] = catalog['listed_in'].fillna('Unknown')
catalog['genre_list'] = catalog['genres_raw'].str.split(',')

# Explode
catalog_exploded = catalog.explode('genre_list')
catalog_exploded['genre'] = catalog_exploded['genre_list'].str.strip()
catalog_exploded['genre'] = catalog_exploded['genre'].replace(genre_mapping)

# Filter to meaningful years and genres
catalog_exploded = catalog_exploded[
    (catalog_exploded['release_year'] >= 2000) &
    (catalog_exploded['release_year'] <= 2021)
]

top_genres = catalog_exploded['genre'].value_counts().head(12).index.tolist()
print(f"\nTop 12 genres (standardized): {top_genres}")

# %%
# =============================================================================
# 2. OVERALL GENRE TRENDS
# =============================================================================

print("\n" + "=" * 60)
print("OVERALL GENRE TRENDS (ALL PLATFORMS)")
print("=" * 60)

# Count content per genre per year
genre_year = catalog_exploded[
    catalog_exploded['genre'].isin(top_genres)
].groupby(['release_year', 'genre']).size().reset_index(name='count')

# Pivot for plotting
genre_pivot = genre_year.pivot(index='release_year', columns='genre',
                                values='count').fillna(0)

# Calculate as percentage of total content each year (shows genre share trends)
genre_pct = genre_pivot.div(genre_pivot.sum(axis=1), axis=0) * 100

# Apply 3-year moving average for smoothing
genre_smooth = genre_pct.rolling(window=3, min_periods=1, center=True).mean()

# %%
# Plot: Genre share trends
fig, ax = plt.subplots(figsize=(14, 8))

# Select key genres to highlight (avoid clutter)
highlight_genres = ['Drama', 'Comedy', 'Action', 'Documentary',
                    'Animation', 'Kids', 'Horror', 'Thriller']
highlight_genres = [g for g in highlight_genres if g in genre_smooth.columns]

colors_trend = plt.cm.tab10(np.linspace(0, 1, len(highlight_genres)))

for i, genre in enumerate(highlight_genres):
    if genre in genre_smooth.columns:
        ax.plot(genre_smooth.index, genre_smooth[genre],
                label=genre, linewidth=2.5, color=colors_trend[i])

ax.set_xlabel('Release Year')
ax.set_ylabel('% of Total Content')
ax.set_title('Genre Share Trends Across All Streaming Platforms (2000–2021)\n'
             '3-Year Moving Average',
             fontsize=14, pad=15)
ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=10)
ax.set_xlim(2000, 2021)

plt.tight_layout()
plt.savefig('outputs/07_genre_trends_overall.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: outputs/07_genre_trends_overall.png")

# %%
# =============================================================================
# 3. RISING vs DECLINING GENRES
# =============================================================================

print("\n" + "=" * 60)
print("RISING vs DECLINING GENRES")
print("=" * 60)

# Compare genre share: 2016-2021 vs 2010-2015
early = genre_pct.loc[2010:2015].mean()
recent = genre_pct.loc[2016:2021].mean()

trend_df = pd.DataFrame({
    'early_period (2010-15)': early,
    'recent_period (2016-21)': recent,
}).dropna()
trend_df['change'] = trend_df['recent_period (2016-21)'] - trend_df['early_period (2010-15)']
trend_df['pct_change'] = (trend_df['change'] / trend_df['early_period (2010-15)'].replace(0, np.nan)) * 100
trend_df = trend_df.sort_values('change')

print("\nGenre Trend Changes (2016-21 vs 2010-15):")
print(trend_df.round(2))

# Plot
fig, ax = plt.subplots(figsize=(10, 8))
colors_change = ['#E24B4A' if x < 0 else '#1D9E75' for x in trend_df['change']]
ax.barh(trend_df.index, trend_df['change'], color=colors_change)
ax.axvline(x=0, color='gray', linewidth=0.8, linestyle='--')
ax.set_xlabel('Change in Genre Share (percentage points)')
ax.set_title('Rising vs Declining Genres: 2016-2021 vs 2010-2015\n'
             'Red = Declining | Green = Rising',
             fontsize=13, pad=15)

for i, (idx, row) in enumerate(trend_df.iterrows()):
    val = row['change']
    ax.text(val + (0.2 if val >= 0 else -0.2), i,
            f"{val:+.1f}pp", va='center',
            ha='left' if val >= 0 else 'right', fontsize=9)

plt.tight_layout()
plt.savefig('outputs/08_genre_rising_declining.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: outputs/08_genre_rising_declining.png")

# %%
# =============================================================================
# 4. DISNEY+ vs COMPETITORS: TREND ALIGNMENT
# =============================================================================

print("\n" + "=" * 60)
print("DISNEY+ TREND ALIGNMENT")
print("=" * 60)

# How well does Disney+'s content mix align with market trends?
# Compare Disney+'s genre distribution to the "rising" genres

# Disney+ genre distribution
dp_genres = catalog_exploded[catalog_exploded['platform'] == 'Disney+']
dp_genre_dist = dp_genres['genre'].value_counts(normalize=True) * 100

# Market-wide rising genres (positive change)
rising = trend_df[trend_df['change'] > 0].index.tolist()
declining = trend_df[trend_df['change'] < 0].index.tolist()

print(f"\nRising genres: {rising}")
print(f"Declining genres: {declining}")

dp_in_rising = sum(dp_genre_dist.get(g, 0) for g in rising)
dp_in_declining = sum(dp_genre_dist.get(g, 0) for g in declining)

print(f"\nDisney+ content in rising genres:    {dp_in_rising:.1f}%")
print(f"Disney+ content in declining genres: {dp_in_declining:.1f}%")

# %%
# =============================================================================
# 5. PLATFORM-SPECIFIC TREND COMPARISON
# =============================================================================

fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

for ax, platform in zip(axes, ['Disney+', 'Netflix', 'Prime Video']):
    pdata = catalog_exploded[
        (catalog_exploded['platform'] == platform) &
        (catalog_exploded['genre'].isin(highlight_genres))
    ]
    pg = pdata.groupby(['release_year', 'genre']).size().reset_index(name='count')
    pg_pivot = pg.pivot(index='release_year', columns='genre',
                        values='count').fillna(0)
    # Normalize to percentage
    pg_pct = pg_pivot.div(pg_pivot.sum(axis=1), axis=0) * 100
    pg_smooth = pg_pct.rolling(window=3, min_periods=1, center=True).mean()

    for i, genre in enumerate(highlight_genres):
        if genre in pg_smooth.columns:
            ax.plot(pg_smooth.index, pg_smooth[genre],
                    label=genre, linewidth=2, color=colors_trend[i])

    ax.set_title(f'{platform}', fontsize=13)
    ax.set_xlabel('Release Year')
    if ax == axes[0]:
        ax.set_ylabel('% of Content')
    ax.set_xlim(2005, 2021)

axes[2].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=9)
plt.suptitle('Genre Trends by Platform (2005–2021)', fontsize=15, y=1.03)
plt.tight_layout()
plt.savefig('outputs/09_genre_trends_by_platform.png', dpi=150,
            bbox_inches='tight')
plt.close()
print("✓ Saved: outputs/09_genre_trends_by_platform.png")

# %%
# =============================================================================
# 6. SUMMARY
# =============================================================================

print("\n" + "=" * 60)
print("TREND ANALYSIS SUMMARY")
print("=" * 60)

print("\n--- Top Rising Genres (Opportunities) ---")
for genre in trend_df.tail(5).index[::-1]:
    val = trend_df.loc[genre, 'change']
    dp_share = dp_genre_dist.get(genre, 0)
    flag = "✓ Disney+ aligned" if dp_share > 5 else "⚠ Gap for Disney+"
    print(f"  {genre:25s} {val:+.1f}pp trend  |  D+ share: {dp_share:.1f}%  {flag}")

print("\n--- Top Declining Genres ---")
for genre in trend_df.head(3).index:
    val = trend_df.loc[genre, 'change']
    dp_share = dp_genre_dist.get(genre, 0)
    print(f"  {genre:25s} {val:+.1f}pp trend  |  D+ share: {dp_share:.1f}%")

# Save trend data
trend_df.to_csv('data/processed_trend_analysis.csv')

print("\n✓ Step 3 complete!")
print("  - outputs/07_genre_trends_overall.png")
print("  - outputs/08_genre_rising_declining.png")
print("  - outputs/09_genre_trends_by_platform.png")
print("  - data/processed_trend_analysis.csv")
print("\n→ Next: Run Step 4 (Merger Analysis)")
