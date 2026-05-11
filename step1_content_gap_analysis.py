"""
=============================================================================
DDAW Project — Step 1: Data Preparation & Content Gap Analysis
=============================================================================
Disney+ Content Strategy Optimization:
A Cross-Platform Competitive Analysis Using Machine Learning

Author: Fran Hsu
Date: April 2026
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')    
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
sns.set_style("whitegrid")

import os
os.makedirs('outputs', exist_ok=True)

# %%
# =============================================================================
# 1. LOAD DATA
# =============================================================================

movies = pd.read_csv('data/MoviesOnStreamingPlatforms.csv')
tvshows = pd.read_csv('data/tv_shows.csv')
disney_films = pd.read_csv('data/DisneyMoviesDataset.csv')
disney_plus = pd.read_csv('data/disney_plus_titles.csv')

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"Cross-platform movies:  {movies.shape}")
print(f"Cross-platform TV shows: {tvshows.shape}")
print(f"Disney films (financial): {disney_films.shape}")
print(f"Disney+ catalog:         {disney_plus.shape}")

# Quick look at what we're working with
print(f"\nMovies columns: {list(movies.columns)}")
print(f"TV Shows columns: {list(tvshows.columns)}")
print(f"\nMovies — IMDb column present: {'IMDb' in movies.columns}")
print(f"TV Shows — IMDb column present: {'IMDb' in tvshows.columns}")

# %%
# =============================================================================
# 2. DATA CLEANING
# =============================================================================

def clean_cross_platform(df):
    """Clean the cross-platform dataset."""
    df = df.copy()

    # Drop unnamed index column
    if 'Unnamed: 0' in df.columns:
        df = df.drop(columns=['Unnamed: 0'])

    # --- Rotten Tomatoes: remove '%' and convert to numeric ---
    if 'Rotten Tomatoes' in df.columns:
        df['Rotten Tomatoes'] = pd.to_numeric(
            df['Rotten Tomatoes'].astype(str).str.replace('/100', ''),
            errors='coerce'
        )

    # --- IMDb: clean if present ---
    if 'IMDb' in df.columns:
        df['IMDb'] = pd.to_numeric(
            df['IMDb'].astype(str).str.replace('/10', ''),
            errors='coerce'
        )

    # --- Year ---
    if 'Year' in df.columns:
        df['Year'] = pd.to_numeric(df['Year'], errors='coerce')

    # --- Platform columns: ensure 0/1 ---
    platforms = ['Netflix', 'Hulu', 'Prime Video', 'Disney+']
    for p in platforms:
        if p in df.columns:
            df[p] = df[p].fillna(0).astype(int)

    # --- Content type from 'Type' column ---
    if 'Type' in df.columns:
        df['content_type'] = df['Type'].astype(str).str.strip().str.lower()
        # Standardize: '1' might mean movie, '0' TV show, or it might say 'movie'/'tv show'
        # Let's check what values exist
        unique_types = df['content_type'].unique()
        print(f"  Content types found: {unique_types[:10]}")

        # Map numeric codes if needed
        if '1' in unique_types or '0' in unique_types:
            df['content_type'] = df['content_type'].map({'1': 'movie', '0': 'tvshow'})

    return df


print("\nCleaning movies...")
movies_clean = clean_cross_platform(movies)

print("Cleaning TV shows...")
tvshows_clean = clean_cross_platform(tvshows)

# Add explicit content type labels to be safe
movies_clean['content_type'] = 'movie'
tvshows_clean['content_type'] = 'tvshow'

print(f"\nMovies cleaned: {movies_clean.shape}")
print(movies_clean[['Title', 'Year', 'Rotten Tomatoes', 'Netflix',
                     'Hulu', 'Prime Video', 'Disney+']].head())

print(f"\nTV Shows cleaned: {tvshows_clean.shape}")
print(tvshows_clean[['Title', 'Year', 'IMDb', 'Rotten Tomatoes',
                      'Netflix', 'Hulu', 'Prime Video', 'Disney+']].head())

# %%
# =============================================================================
# 3. COMBINE INTO UNIFIED DATASET
# =============================================================================

# Use only the columns both datasets share
common_cols = sorted(set(movies_clean.columns) & set(tvshows_clean.columns))
print(f"Common columns: {common_cols}")

combined = pd.concat(
    [movies_clean[common_cols], tvshows_clean[common_cols]],
    ignore_index=True
)

# Note: IMDb scores only exist for TV shows in this dataset
# We'll use Rotten Tomatoes as our primary rating metric for cross-platform
# comparison since it's available in both datasets.

print(f"\nCombined dataset: {combined.shape}")
print(f"  Movies:   {(combined['content_type'] == 'movie').sum()}")
print(f"  TV Shows: {(combined['content_type'] == 'tvshow').sum()}")
print(f"\nRotten Tomatoes coverage: "
      f"{combined['Rotten Tomatoes'].notna().sum()} / {len(combined)} "
      f"({combined['Rotten Tomatoes'].notna().mean()*100:.1f}%)")

if 'IMDb' in combined.columns:
    print(f"IMDb coverage: "
          f"{combined['IMDb'].notna().sum()} / {len(combined)} "
          f"({combined['IMDb'].notna().mean()*100:.1f}%) — TV shows only")

# %%
# =============================================================================
# 4. CREATE LONG FORMAT (one row per title-platform)
# =============================================================================

platforms = ['Netflix', 'Hulu', 'Prime Video', 'Disney+']
records = []

for _, row in combined.iterrows():
    for platform in platforms:
        if row.get(platform, 0) == 1:
            record = row.to_dict()
            record['platform'] = platform
            records.append(record)

platform_long = pd.DataFrame(records)
print(f"Long format: {platform_long.shape}")
print(f"\nContent per platform:")
print(platform_long['platform'].value_counts())

# %%
# =============================================================================
# 5. EDA — Overview Charts
# =============================================================================

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Disney+ vs Competitors: Content Overview', fontsize=16, y=1.02)

# Brand colors
pcolors = {
    'Netflix': '#E50914',
    'Hulu': '#1CE783',
    'Prime Video': '#00A8E1',
    'Disney+': '#113CCF'
}

# --- 5a. Content Volume ---
ax = axes[0, 0]
pcounts = platform_long['platform'].value_counts().reindex(platforms)
bars = ax.bar(pcounts.index, pcounts.values,
              color=[pcolors[p] for p in pcounts.index])
ax.set_title('Total Content Volume by Platform')
ax.set_ylabel('Number of Titles')
for bar, v in zip(bars, pcounts.values):
    ax.text(bar.get_x() + bar.get_width()/2, v + 50,
            f'{v:,}', ha='center', fontsize=10)

# --- 5b. Rotten Tomatoes Distribution ---
ax = axes[0, 1]
for platform in platforms:
    data = platform_long[platform_long['platform'] == platform]['Rotten Tomatoes'].dropna()
    if len(data) > 0:
        ax.hist(data, bins=20, alpha=0.5, label=f'{platform} (n={len(data)})',
                color=pcolors[platform])
ax.set_title('Rotten Tomatoes Score Distribution')
ax.set_xlabel('Rotten Tomatoes Score')
ax.set_ylabel('Count')
ax.legend(fontsize=9)

# --- 5c. Movie vs TV Show Mix ---
ax = axes[1, 0]
ct_mix = platform_long.groupby(['platform', 'content_type']).size().unstack(fill_value=0)
ct_mix = ct_mix.reindex(platforms)
ct_pct = ct_mix.div(ct_mix.sum(axis=1), axis=0) * 100
ct_pct.plot(kind='bar', stacked=True, ax=ax, color=['#4ECDC4', '#FF6B6B'])
ax.set_title('Movie vs TV Show Mix')
ax.set_ylabel('Percentage (%)')
ax.set_xticklabels(platforms, rotation=0, fontsize=10)
ax.legend(title='Type', fontsize=9)

# --- 5d. Content by Release Year ---
ax = axes[1, 1]
for platform in platforms:
    yearly = platform_long[
        (platform_long['platform'] == platform) &
        (platform_long['Year'] >= 2000) &
        (platform_long['Year'] <= 2025)
    ].groupby('Year').size()
    if len(yearly) > 0:
        ax.plot(yearly.index, yearly.values, label=platform,
                color=pcolors[platform], linewidth=2)
ax.set_title('Content by Release Year (2000+)')
ax.set_xlabel('Year')
ax.set_ylabel('Number of Titles')
ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig('outputs/01_eda_overview.png', dpi=150, bbox_inches='tight')
plt.show()
print("✓ Saved: outputs/01_eda_overview.png")

# %%
# =============================================================================
# 6. GENRE ANALYSIS using Disney+ Catalog
# =============================================================================
#
# The cross-platform dataset does NOT have a genre column.
# But the Disney+ catalog has 'listed_in' (genres).
# We also bring in Netflix & Prime catalogs for genre comparison.

print("=" * 60)
print("GENRE ANALYSIS")
print("=" * 60)

# --- Disney+ genres from catalog ---
dp = disney_plus.copy()
dp['platform'] = 'Disney+'
dp = dp.rename(columns={'listed_in': 'genres_raw', 'release_year': 'Year',
                         'title': 'Title', 'type': 'content_type'})

# Try loading Netflix and Amazon Prime catalogs for genre comparison
catalogs = [dp]

try:
    nf = pd.read_csv('data/netflix_titles.csv')
    nf['platform'] = 'Netflix'
    nf = nf.rename(columns={'listed_in': 'genres_raw', 'release_year': 'Year',
                             'title': 'Title', 'type': 'content_type'})
    catalogs.append(nf)
    print(f"Netflix catalog loaded: {nf.shape}")
except FileNotFoundError:
    print("Netflix catalog not found (optional). Skipping.")

try:
    ap = pd.read_csv('data/amazon_prime_titles.csv')
    ap['platform'] = 'Prime Video'
    ap = ap.rename(columns={'listed_in': 'genres_raw', 'release_year': 'Year',
                             'title': 'Title', 'type': 'content_type'})
    catalogs.append(ap)
    print(f"Amazon Prime catalog loaded: {ap.shape}")
except FileNotFoundError:
    print("Amazon Prime catalog not found (optional). Skipping.")

# Combine catalogs
catalog_combined = pd.concat(catalogs, ignore_index=True)
print(f"\nCombined catalog: {catalog_combined.shape}")
print(f"Platforms: {catalog_combined['platform'].value_counts().to_dict()}")

# %%
# Explode genres (comma-separated in 'genres_raw')
catalog_combined['genre_list'] = catalog_combined['genres_raw'].fillna('Unknown').str.split(',')
catalog_genres = catalog_combined.explode('genre_list')
catalog_genres['genre'] = catalog_genres['genre_list'].str.strip()
catalog_genres = catalog_genres[catalog_genres['genre'].str.len() > 0]

print(f"Genre-exploded catalog: {catalog_genres.shape}")
print(f"\nTop 15 genres:")
print(catalog_genres['genre'].value_counts().head(15))

# %%
# =============================================================================
# 7. LAYER 1: CONTENT GAP ANALYSIS
# =============================================================================

# --- 7a. Genre × Platform Heatmap ---

top_genres = catalog_genres['genre'].value_counts().head(15).index.tolist()

catalog_genres = catalog_genres.reset_index(drop=True)

# normalize genre names (merging singular and plural)
genre_mapping = {
    'Dramas': 'Drama',
    'Comedies': 'Comedy',
    'Documentaries': 'Documentary',
    'Thrillers': 'Thriller',
    'Romantic Movies': 'Romance',
    'Children & Family Movies': 'Kids',
    'Action & Adventure': 'Action',
}
catalog_genres['genre'] = catalog_genres['genre'].replace(genre_mapping)

genre_ct = pd.crosstab(
    catalog_genres[catalog_genres['genre'].isin(top_genres)]['genre'],
    catalog_genres[catalog_genres['genre'].isin(top_genres)]['platform']
)

# Normalize to percentage within each platform
genre_pct = genre_ct.div(genre_ct.sum(axis=0), axis=1) * 100

# Sort by Disney+ percentage
if 'Disney+' in genre_pct.columns:
    genre_pct = genre_pct.sort_values('Disney+', ascending=True)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(
    genre_pct,
    annot=True,
    fmt='.1f',
    cmap='YlOrRd',
    linewidths=0.5,
    ax=ax,
    cbar_kws={'label': '% of Platform Content'}
)
ax.set_title('Content Genre Distribution by Platform (%)\n'
             'Where Does Disney+ Have Gaps vs Competitors?',
             fontsize=14, pad=20)
ax.set_xlabel('Platform')
ax.set_ylabel('Genre')
plt.tight_layout()
plt.savefig('outputs/02_genre_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("✓ Saved: outputs/02_genre_heatmap.png")

# %%
# --- 7b. Content Gap Score ---

available_platforms = [c for c in genre_pct.columns if c != 'Disney+']

if len(available_platforms) > 0 and 'Disney+' in genre_pct.columns:
    market_avg = genre_pct[available_platforms].mean(axis=1)
    disney_pct = genre_pct['Disney+']
    gap_score = disney_pct - market_avg

    gap_df = pd.DataFrame({
        'Disney+ (%)': disney_pct,
        'Market Avg (%)': market_avg,
        'Gap Score (pp)': gap_score
    }).sort_values('Gap Score (pp)')

    print("\nDisney+ Content Gap Analysis:")
    print("(Negative = Disney+ has LESS than competitors → Opportunity)")
    print("(Positive = Disney+ has MORE than competitors → Strength)")
    print("=" * 60)
    print(gap_df.round(2))

    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    colors_gap = ['#E24B4A' if x < 0 else '#1D9E75' for x in gap_df['Gap Score (pp)']]
    bars = ax.barh(gap_df.index, gap_df['Gap Score (pp)'], color=colors_gap)
    ax.axvline(x=0, color='gray', linewidth=0.8, linestyle='--')
    ax.set_xlabel('Gap Score (percentage points vs market average)')
    ax.set_title('Disney+ Content Gap vs Competitors\n'
                 'Red = Under-indexed (Opportunity) | '
                 'Green = Over-indexed (Strength)',
                 fontsize=13, pad=15)

    for i, (idx, row) in enumerate(gap_df.iterrows()):
        val = row['Gap Score (pp)']
        ax.text(val + (0.2 if val >= 0 else -0.2), i,
                f"{val:+.1f}pp", va='center',
                ha='left' if val >= 0 else 'right', fontsize=9)

    plt.tight_layout()
    plt.savefig('outputs/03_content_gap.png', dpi=150, bbox_inches='tight')
    plt.show()
    print("✓ Saved: outputs/03_content_gap.png")
else:
    print("\nOnly Disney+ catalog available. Download Netflix/Prime catalogs")
    print("for full gap analysis. See README.md for links.")

# %%
# --- 7c. Statistical Tests: Chi-Square (Genre Distribution) ---

print("\n" + "=" * 60)
print("STATISTICAL TESTS")
print("=" * 60)

# Chi-square: Is Disney+ genre distribution significantly different?
for comp in available_platforms:
    if comp in genre_ct.columns and 'Disney+' in genre_ct.columns:
        contingency = genre_ct[['Disney+', comp]]
        # Remove rows where both platforms have 0 (chi-square can't handle it)
        contingency = contingency[(contingency > 0).any(axis=1)]
        if len(contingency) < 2:
            print(f"\nDisney+ vs {comp}: Not enough non-zero genres to test")
            continue
        chi2, p_val, dof, expected = stats.chi2_contingency(contingency.values.T)
        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else \
              "*" if p_val < 0.05 else "n.s."
        print(f"\nChi-square: Disney+ vs {comp}")
        print(f"  χ² = {chi2:.2f}, df = {dof}, p = {p_val:.2e} {sig}")

# %%
# --- 7d. KS Test: Rotten Tomatoes Distribution ---

print("\n" + "-" * 60)
print("KS TEST: Rotten Tomatoes Score Distributions")
print("-" * 60)

disney_rt = platform_long[
    platform_long['platform'] == 'Disney+'
]['Rotten Tomatoes'].dropna()

for comp in ['Netflix', 'Hulu', 'Prime Video']:
    comp_rt = platform_long[
        platform_long['platform'] == comp
    ]['Rotten Tomatoes'].dropna()

    if len(disney_rt) > 0 and len(comp_rt) > 0:
        ks_stat, p_val = stats.ks_2samp(disney_rt, comp_rt)
        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else \
              "*" if p_val < 0.05 else "n.s."
        print(f"\nDisney+ vs {comp}:")
        print(f"  KS = {ks_stat:.4f}, p = {p_val:.2e} {sig}")
        print(f"  Disney+ mean: {disney_rt.mean():.1f}, "
              f"{comp} mean: {comp_rt.mean():.1f}")

# If we have IMDb data (TV shows only), test that too
if 'IMDb' in platform_long.columns:
    disney_imdb = platform_long[
        (platform_long['platform'] == 'Disney+') &
        (platform_long['content_type'] == 'tvshow')
    ]['IMDb'].dropna()

    if len(disney_imdb) > 0:
        print(f"\n--- IMDb Scores (TV Shows only) ---")
        for comp in ['Netflix', 'Hulu', 'Prime Video']:
            comp_imdb = platform_long[
                (platform_long['platform'] == comp) &
                (platform_long['content_type'] == 'tvshow')
            ]['IMDb'].dropna()
            if len(comp_imdb) > 0:
                ks_stat, p_val = stats.ks_2samp(disney_imdb, comp_imdb)
                sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else \
                      "*" if p_val < 0.05 else "n.s."
                print(f"  Disney+ vs {comp}: KS={ks_stat:.4f}, "
                      f"p={p_val:.2e} {sig} "
                      f"(D+: {disney_imdb.mean():.2f}, "
                      f"{comp}: {comp_imdb.mean():.2f})")

# %%
# =============================================================================
# 8. AGE RATING ANALYSIS
# =============================================================================

fig, ax = plt.subplots(figsize=(12, 6))

age_platform = pd.crosstab(
    platform_long['Age'].fillna('Not Rated'),
    platform_long['platform'],
    normalize='columns'
) * 100

# Order age ratings logically
age_order = ['all', '7+', '13+', '16+', '18+', 'Not Rated']
existing_order = [a for a in age_order if a in age_platform.index]
remaining = [a for a in age_platform.index if a not in existing_order]
age_platform = age_platform.reindex(existing_order + remaining)

age_platform.plot(kind='bar', ax=ax, width=0.8,
                  color=[pcolors.get(c, '#888') for c in age_platform.columns])
ax.set_title('Content Age Rating Distribution by Platform (%)')
ax.set_xlabel('Age Rating')
ax.set_ylabel('Percentage (%)')
ax.legend(title='Platform', fontsize=9)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

plt.tight_layout()
plt.savefig('outputs/04_age_rating.png', dpi=150, bbox_inches='tight')
plt.show()
print("✓ Saved: outputs/04_age_rating.png")

# %%
# =============================================================================
# 9. DISNEY IP ECOSYSTEM
# =============================================================================

def tag_disney_ip(title):
    """Tag a title with its Disney IP franchise."""
    t = str(title).lower()

    marvel_kw = ['avenger', 'iron man', 'spider-man', 'thor',
                 'captain america', 'black panther', 'hulk',
                 'guardians of the galaxy', 'ant-man', 'doctor strange',
                 'wandavision', 'loki', 'falcon', 'hawkeye', 'moon knight',
                 'ms. marvel', 'she-hulk', 'secret invasion', 'black widow',
                 'eternals', 'shang-chi', 'marvel', 'x-men', 'deadpool',
                 'wolverine', 'daredevil', 'echo', 'agatha']
    if any(kw in t for kw in marvel_kw):
        return 'Marvel'

    sw_kw = ['star wars', 'mandalorian', 'boba fett', 'obi-wan', 'andor',
             'ahsoka', 'acolyte', 'rogue one', 'solo:', 'skeleton crew',
             'jedi', 'sith', 'clone wars', 'rebels', 'bad batch']
    if any(kw in t for kw in sw_kw):
        return 'Star Wars'

    pixar_kw = ['toy story', 'finding nemo', 'finding dory', 'incredibles',
                'monsters, inc', 'monsters inc', 'cars ', 'ratatouille',
                'wall-e', 'inside out', 'coco', 'onward', 'soul', 'luca',
                'turning red', 'lightyear', 'elemental', 'pixar', 'brave']
    if any(kw in t for kw in pixar_kw):
        return 'Pixar'

    anim_kw = ['frozen', 'moana', 'tangled', 'wreck-it ralph', 'zootopia',
               'encanto', 'raya', 'wish', 'strange world', 'big hero',
               'lion king', 'aladdin', 'little mermaid',
               'beauty and the beast', 'mulan', 'pocahontas',
               'cinderella', 'snow white', 'bambi', 'dumbo',
               'pinocchio', 'peter pan', 'sleeping beauty', 'jungle book']
    if any(kw in t for kw in anim_kw):
        return 'Disney Animation'

    return 'Other'


# Tag Disney+ catalog (which has the most complete Disney content list)
dp_tagged = disney_plus.copy()
dp_tagged['ip_franchise'] = dp_tagged['title'].apply(tag_disney_ip)

# Also tag Disney films dataset (has financial data)
disney_films['ip_franchise'] = disney_films['title'].apply(tag_disney_ip)

print("Disney+ Catalog by IP Franchise:")
ip_counts = dp_tagged['ip_franchise'].value_counts()
print(ip_counts)

franchise_content = dp_tagged[dp_tagged['ip_franchise'] != 'Other']
print(f"\nFranchise titles: {len(franchise_content)} / {len(dp_tagged)} "
      f"({len(franchise_content)/len(dp_tagged)*100:.1f}%)")

# %%
# IP Franchise visualisation
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

franchise_colors = {
    'Marvel': '#ED1D24',
    'Star Wars': '#FFE81F',
    'Pixar': '#72BF44',
    'Disney Animation': '#1A73E8'
}

# Left: Content volume by franchise
ax = axes[0]
fc = franchise_content['ip_franchise'].value_counts()
ax.bar(fc.index, fc.values,
       color=[franchise_colors[x] for x in fc.index])
ax.set_title('Disney+ Franchise Content Volume')
ax.set_ylabel('Number of Titles')
for i, v in enumerate(fc.values):
    ax.text(i, v + 0.5, str(v), ha='center', fontsize=11, fontweight='bold')

# Right: Box office performance by franchise (from disney_films)
ax = axes[1]
franchise_films = disney_films[disney_films['ip_franchise'] != 'Other'].copy()
franchise_films['Box office (float)'] = pd.to_numeric(
    franchise_films['Box office (float)'], errors='coerce'
)
franchise_bo = franchise_films.groupby('ip_franchise')['Box office (float)'].agg(
    ['mean', 'count', 'sum']
).sort_values('mean', ascending=True)

# Only plot franchises that have box office data
franchise_bo = franchise_bo[franchise_bo['count'] > 0].dropna(subset=['mean'])
if len(franchise_bo) > 0:
    fc_colors = [franchise_colors.get(x, '#888') for x in franchise_bo.index]
    ax.barh(franchise_bo.index, franchise_bo['mean'] / 1e6, color=fc_colors)
    ax.set_title('Average Box Office by Franchise ($M)')
    ax.set_xlabel('Average Box Office Revenue ($ millions)')
    for i, (idx, row) in enumerate(franchise_bo.iterrows()):
        ax.text(row['mean']/1e6 + 5, i,
                f"${row['mean']/1e6:.0f}M (n={int(row['count'])})",
                va='center', fontsize=9)
else:
    ax.text(0.5, 0.5, 'No box office data available\nfor franchise films',
            ha='center', va='center', transform=ax.transAxes)
    ax.set_title('Average Box Office by Franchise')

plt.suptitle('Disney IP Ecosystem Analysis', fontsize=15, y=1.02)
plt.tight_layout()
plt.savefig('outputs/05_disney_ip.png', dpi=150, bbox_inches='tight')
plt.show()
print("✓ Saved: outputs/05_disney_ip.png")

# %%
# =============================================================================
# 10. SUMMARY STATISTICS
# =============================================================================

print("\n" + "=" * 60)
print("SUMMARY: Key Numbers for Your Poster")
print("=" * 60)

print(f"\n--- Dataset Size ---")
print(f"Total unique titles: {len(combined):,}")
print(f"  Movies:   {(combined['content_type'] == 'movie').sum():,}")
print(f"  TV Shows: {(combined['content_type'] == 'tvshow').sum():,}")
print(f"Disney+ catalog: {len(disney_plus):,} titles")
print(f"Disney films with financials: {len(disney_films):,}")

print(f"\n--- Platform Content Volume ---")
for p in platforms:
    if p in combined.columns:
        print(f"  {p}: {combined[p].sum():,} titles")

print(f"\n--- Rotten Tomatoes by Platform ---")
for p in platforms:
    rt = platform_long[platform_long['platform'] == p]['Rotten Tomatoes'].dropna()
    if len(rt) > 0:
        print(f"  {p}: mean={rt.mean():.1f}, median={rt.median():.0f}, n={len(rt)}")

if 'Gap Score (pp)' in gap_df.columns:
    print(f"\n--- Top 5 Content Gaps (Opportunities for Disney+) ---")
    for genre, row in gap_df.head(5).iterrows():
        print(f"  {genre}: {row['Gap Score (pp)']:+.1f}pp vs market")

    print(f"\n--- Top 3 Content Strengths ---")
    for genre, row in gap_df.tail(3).iterrows():
        print(f"  {genre}: {row['Gap Score (pp)']:+.1f}pp vs market")

print(f"\n--- Disney IP Franchise ---")
print(f"  Franchise content on D+: {len(franchise_content)} titles")
for ip, count in ip_counts.items():
    if ip != 'Other':
        print(f"    {ip}: {count}")

# %%
# =============================================================================
# 11. SAVE PROCESSED DATA FOR STEP 2
# =============================================================================

combined.to_csv('data/processed_combined.csv', index=False)
platform_long.to_csv('data/processed_platform_long.csv', index=False)
catalog_genres.to_csv('data/processed_catalog_genres.csv', index=False)
dp_tagged.to_csv('data/processed_disney_plus_tagged.csv', index=False)
disney_films.to_csv('data/processed_disney_films.csv', index=False)

if 'gap_df' in dir():
    gap_df.to_csv('data/processed_gap_analysis.csv')

print("\n✓ All processed data saved!")
print("  - processed_combined.csv          (cross-platform, all titles)")
print("  - processed_platform_long.csv     (one row per title-platform)")
print("  - processed_catalog_genres.csv    (genre-exploded catalogs)")
print("  - processed_disney_plus_tagged.csv (D+ with IP franchise tags)")
print("  - processed_disney_films.csv      (Disney films + financials)")
print("  - processed_gap_analysis.csv      (gap scores)")
print("\n Ready for Step 2: ML Modeling & Trend Analysis!")
