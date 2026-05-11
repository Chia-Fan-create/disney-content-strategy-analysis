"""
=============================================================================
DDAW Project — Step 5 (Bonus): Disney Composer Impact Analysis
=============================================================================
Goal: Analyze which music composers/songwriters are associated with
      higher box office performance and ratings for Disney films.

Uses: DisneyMoviesDataset.csv ('Music by', 'Box office (float)', 'imdb')
=============================================================================
"""

# %%
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast
import warnings
warnings.filterwarnings('ignore')

import os
os.makedirs('outputs', exist_ok=True)

plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 12
sns.set_style("whitegrid")

# %%
# =============================================================================
# 1. LOAD AND PARSE COMPOSER DATA
# =============================================================================

df = pd.read_csv('data/DisneyMoviesDataset.csv')

def parse_composers(val):
    """Parse the 'Music by' field into a clean list of names."""
    if pd.isna(val):
        return []
    val = str(val).strip()
    # Skip non-informative entries
    if val.lower() in ['see program', 'nan', 'various', 'n/a', '']:
        return []
    # Try parsing as a Python list string
    if val.startswith('['):
        try:
            parsed = ast.literal_eval(val)
            return [name.strip() for name in parsed if name.strip()]
        except:
            pass
    # Single name or comma-separated
    return [name.strip() for name in val.split(',') if name.strip()]

df['composer_list'] = df['Music by'].apply(parse_composers)
df['num_composers'] = df['composer_list'].apply(len)

# Clean financial data
df['box_office'] = pd.to_numeric(df['Box office (float)'], errors='coerce')
df['imdb_score'] = pd.to_numeric(df['imdb'], errors='coerce')
df['budget'] = pd.to_numeric(df['Budget (float)'], errors='coerce')
df['release_year'] = pd.to_datetime(df['Release date (datetime)'],
                                     errors='coerce').dt.year

# Filter to films with box office data
films = df[df['box_office'].notna() & (df['num_composers'] > 0)].copy()
print(f"Films with box office + composer data: {len(films)}")

# %%
# =============================================================================
# 2. EXPLODE TO COMPOSER LEVEL
# =============================================================================

composer_films = films.explode('composer_list')
composer_films = composer_films.rename(columns={'composer_list': 'composer'})
composer_films = composer_films[composer_films['composer'].str.len() > 1]

print(f"Unique composers: {composer_films['composer'].nunique()}")
print(f"\nTop 15 composers by number of films:")
top_composers = composer_films['composer'].value_counts().head(15)
print(top_composers)

# %%
# =============================================================================
# 3. COMPOSER PERFORMANCE ANALYSIS
# =============================================================================

# Only analyze composers with 3+ films for statistical reliability
min_films = 3
composer_stats = composer_films.groupby('composer').agg(
    film_count=('title', 'count'),
    avg_box_office=('box_office', 'mean'),
    total_box_office=('box_office', 'sum'),
    median_box_office=('box_office', 'median'),
    avg_imdb=('imdb_score', 'mean'),
    avg_budget=('budget', 'mean'),
).reset_index()

# Filter to composers with enough films
reliable = composer_stats[composer_stats['film_count'] >= min_films].copy()
reliable = reliable.sort_values('avg_box_office', ascending=False)

print(f"\nComposers with {min_films}+ films: {len(reliable)}")
print(f"\n--- Top 10 by Average Box Office ---")
for _, row in reliable.head(10).iterrows():
    print(f"  {row['composer']:25s}  {row['film_count']:2.0f} films  "
          f"avg ${row['avg_box_office']/1e6:,.0f}M  "
          f"IMDb {row['avg_imdb']:.1f}")

# %%
# =============================================================================
# 4. VISUALIZATION
# =============================================================================

fig, axes = plt.subplots(1, 3, figsize=(20, 7))

# --- Chart 1: Top composers by avg box office ---
ax = axes[0]
top_bo = reliable.nlargest(12, 'avg_box_office').sort_values(
    'avg_box_office', ascending=True
)
colors_bo = plt.cm.YlOrRd(np.linspace(0.3, 0.9, len(top_bo)))
bars = ax.barh(top_bo['composer'], top_bo['avg_box_office'] / 1e6,
               color=colors_bo)
ax.set_xlabel('Average Box Office ($M)')
ax.set_title('Top Composers by\nAvg Box Office Revenue')
for i, (_, row) in enumerate(top_bo.iterrows()):
    ax.text(row['avg_box_office']/1e6 + 5, i,
            f"${row['avg_box_office']/1e6:,.0f}M ({row['film_count']:.0f})",
            va='center', fontsize=8)

# --- Chart 2: Top composers by avg IMDb ---
ax = axes[1]
top_imdb = reliable.nlargest(12, 'avg_imdb').sort_values(
    'avg_imdb', ascending=True
)
colors_imdb = plt.cm.GnBu(np.linspace(0.3, 0.9, len(top_imdb)))
ax.barh(top_imdb['composer'], top_imdb['avg_imdb'], color=colors_imdb)
ax.set_xlabel('Average IMDb Score')
ax.set_title('Top Composers by\nAvg IMDb Rating')
ax.set_xlim(0, 10)
for i, (_, row) in enumerate(top_imdb.iterrows()):
    ax.text(row['avg_imdb'] + 0.1, i,
            f"{row['avg_imdb']:.1f} ({row['film_count']:.0f})",
            va='center', fontsize=8)

# --- Chart 3: Box office vs IMDb (scatter) ---
ax = axes[2]
scatter_data = reliable[reliable['film_count'] >= min_films]
sizes = scatter_data['film_count'] * 30
sc = ax.scatter(scatter_data['avg_imdb'], scatter_data['avg_box_office'] / 1e6,
                s=sizes, alpha=0.6, c=scatter_data['film_count'],
                cmap='viridis', edgecolors='gray', linewidth=0.5)
ax.set_xlabel('Average IMDb Score')
ax.set_ylabel('Average Box Office ($M)')
ax.set_title('Composer Performance:\nRatings vs Revenue')
plt.colorbar(sc, ax=ax, label='Number of Films', shrink=0.8)

# Label notable composers
for _, row in scatter_data.nlargest(6, 'avg_box_office').iterrows():
    ax.annotate(row['composer'],
                (row['avg_imdb'], row['avg_box_office']/1e6),
                fontsize=7, ha='center', va='bottom',
                xytext=(0, 5), textcoords='offset points')

plt.suptitle('Disney Composer Impact: Who Drives Box Office Success?',
             fontsize=15, y=1.03)
plt.tight_layout()
plt.savefig('outputs/12_composer_impact.png', dpi=150, bbox_inches='tight')
plt.close()
print("✓ Saved: outputs/12_composer_impact.png")

# %%
# =============================================================================
# 5. KEY INSIGHTS
# =============================================================================

print("\n" + "=" * 60)
print("BONUS INSIGHT: COMPOSER IMPACT SUMMARY")
print("=" * 60)

# Top earner
top = reliable.iloc[0]
print(f"\n🎵 Highest avg box office composer: {top['composer']}")
print(f"   ${top['avg_box_office']/1e6:,.0f}M avg across "
      f"{top['film_count']:.0f} films")

# Best rated
top_rated = reliable.nlargest(1, 'avg_imdb').iloc[0]
print(f"\n⭐ Highest avg IMDb composer: {top_rated['composer']}")
print(f"   {top_rated['avg_imdb']:.1f} avg across "
      f"{top_rated['film_count']:.0f} films")

# Correlation
corr = reliable[['avg_box_office', 'avg_imdb']].corr().iloc[0, 1]
print(f"\n📊 Correlation between composer avg box office and avg IMDb: "
      f"{corr:.3f}")

# Disney Renaissance / modern era composers
print(f"\n--- Notable Disney Era Composers ---")
notable = ['Alan Menken', 'Hans Zimmer', 'Lin-Manuel Miranda',
           'Randy Newman', 'Michael Giacchino', 'Elton John',
           'Christophe Beck', 'Mark Mancina']
for name in notable:
    match = reliable[reliable['composer'] == name]
    if len(match) > 0:
        row = match.iloc[0]
        print(f"  {name:25s}  {row['film_count']:2.0f} films  "
              f"avg ${row['avg_box_office']/1e6:,.0f}M  "
              f"IMDb {row['avg_imdb']:.1f}")
    else:
        # Check if they exist but with fewer films
        match2 = composer_stats[composer_stats['composer'] == name]
        if len(match2) > 0:
            row = match2.iloc[0]
            print(f"  {name:25s}  {row['film_count']:2.0f} films  "
                  f"avg ${row['avg_box_office']/1e6:,.0f}M  "
                  f"(< {min_films} films, less reliable)")

print(f"\n✓ Step 5 (Bonus) complete!")
print(f"  - outputs/12_composer_impact.png")
