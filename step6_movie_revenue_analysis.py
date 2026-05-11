"""
Movie Revenue Factor Analysis  (Step 6)
========================================
Research Question:
  In the age of short-form video, what drives a movie to make money?
  We test four hypotheses:
    1. Sequel       — familiar characters bring audiences back
    2. Adapted IP   — known stories reduce risk
    3. Both         — the ultimate combination
    4. Famous Composer — iconic music pulls audiences in

Data source: TMDB 5000 Movie Dataset (Kaggle)

Outputs:
  - revenue_by_strategy.png   (bar chart: avg revenue by content strategy)
  - content_trend.png         (line chart: content strategy trend 2000–2016)
"""

import pandas as pd
import json
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# ── Load Data ──────────────────────────────────────────────────────────────────
movies_df  = pd.read_csv('data/tmdb_5000_movies.csv')
credits_df = pd.read_csv('data/tmdb_5000_credits.csv')

# ── Helper Functions ───────────────────────────────────────────────────────────
def parse_keywords(kw_str):
    """Extract keyword name list from JSON string."""
    try:
        return [k['name'] for k in json.loads(kw_str)]
    except:
        return []

def get_composer(crew_str):
    """Extract the first Original Music Composer from crew JSON string."""
    try:
        crew = json.loads(crew_str)
        composers = [c['name'] for c in crew
                     if c['job'] == 'Original Music Composer']
        return composers[0] if composers else None
    except:
        return None

# ── Feature Engineering ────────────────────────────────────────────────────────
movies_df['kw_list'] = movies_df['keywords'].apply(parse_keywords)

ADAPTED_KEYWORDS = [
    'based on novel', 'based on comic book', 'dc comics',
    'marvel comics', 'remake', 'based on true story',
    'fairy tale', "based on children's book"
]

movies_df['is_sequel']   = movies_df['kw_list'].apply(
    lambda x: 'sequel' in x)
movies_df['is_adapted']  = movies_df['kw_list'].apply(
    lambda x: any(k in x for k in ADAPTED_KEYWORDS))
movies_df['is_original'] = ~movies_df['is_sequel'] & ~movies_df['is_adapted']
movies_df['year']        = pd.to_datetime(
    movies_df['release_date'], errors='coerce').dt.year

# Merge with composer info
credits_df = credits_df.rename(columns={'movie_id': 'id'})
credits_df['composer'] = credits_df['crew'].apply(get_composer)
df = movies_df.merge(credits_df[['id', 'composer']], on='id', how='left')

FAMOUS_COMPOSERS = [
    'Hans Zimmer', 'John Williams', 'Alan Menken',
    'Howard Shore', 'James Horner', 'Ennio Morricone',
    'Danny Elfman', 'Michael Giacchino', 'Jerry Goldsmith'
]
df['famous_composer'] = df['composer'].isin(FAMOUS_COMPOSERS)

# ── Analysis 1: Content Strategy vs. Average Revenue ──────────────────────────
print("=" * 55)
print("ANALYSIS 1: Content Strategy vs. Average Box Office")
print("=" * 55)

strategy_revenue = (
    df[df['revenue'] > 0]
    .groupby(['is_sequel', 'is_adapted'])['revenue']
    .mean()
    .apply(lambda x: f"${x/1e6:.1f}M")
)
print(strategy_revenue.to_string())
print("\nDistribution of content types:")
print(df[['is_sequel', 'is_adapted', 'is_original']].sum().to_string())

# ── Analysis 2: Famous Composer vs. Average Revenue ───────────────────────────
print("\n" + "=" * 55)
print("ANALYSIS 2: Famous Composer vs. Average Box Office")
print("=" * 55)

composer_revenue = (
    df[df['revenue'] > 0]
    .groupby('famous_composer')['revenue']
    .mean()
    .apply(lambda x: f"${x/1e6:.1f}M")
)
print(composer_revenue.rename(
    index={False: 'Other Composer', True: 'Famous Composer'}).to_string())

# ── Analysis 3: Content Strategy Trend (2000–2016) ────────────────────────────
print("\n" + "=" * 55)
print("ANALYSIS 3: Content Strategy Trend (2000–2016)")
print("=" * 55)

trend = df[
    (df['year'] >= 2000) &
    (df['year'] <= 2016) &
    (df['revenue'] > 0)
].copy()

yearly = trend.groupby('year').agg(
    total    = ('title',       'count'),
    sequels  = ('is_sequel',   'sum'),
    adapted  = ('is_adapted',  'sum'),
    original = ('is_original', 'sum')
).reset_index()

yearly['pct_sequel']   = yearly['sequels']  / yearly['total'] * 100
yearly['pct_adapted']  = yearly['adapted']  / yearly['total'] * 100
yearly['pct_original'] = yearly['original'] / yearly['total'] * 100

print(yearly[['year', 'total', 'pct_sequel',
              'pct_adapted', 'pct_original']].to_string(index=False))

# ── Chart 1: Bar Chart — Revenue by Content Strategy ──────────────────────────
labels   = ['Original IP\nOnly', 'Adapted IP\n(Non-Sequel)',
            'Sequel\n(Non-Adapted)', 'Famous\nComposer',
            'Sequel +\nAdapted IP']
revenues = [105.2, 176.5, 261.5, 292.0, 426.9]
colors   = ['#aaaaaa', '#6baed6', '#fd8d3c', '#9ecae1', '#d62728']

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(labels, revenues, color=colors,
              width=0.6, edgecolor='white', linewidth=1.5)

for bar, val in zip(bars, revenues):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 8,
            f'${val:.0f}M',
            ha='center', va='bottom',
            fontsize=11, fontweight='bold')

ax.annotate('4.1x Original IP',
            xy=(4, 350), xytext=(2.8, 370),
            fontsize=10, color='#d62728', fontweight='bold',
            arrowprops=dict(arrowstyle='->', color='#d62728'))

ax.set_title("What Makes a Movie Make Money?\nAverage Box Office Revenue by Content Strategy",
             fontsize=13, fontweight='bold', pad=15)
ax.set_ylabel('Average Box Office Revenue (USD Million)', fontsize=11)
ax.set_ylim(0, 520)
ax.axhline(y=105.2, color='#aaaaaa', linestyle='--',
           alpha=0.5, linewidth=1, label='Original IP baseline')
ax.legend(fontsize=9)
ax.grid(axis='y', alpha=0.3)
ax.spines[['top', 'right']].set_visible(False)

plt.tight_layout()
plt.savefig('13_revenue_by_strategy.png', dpi=150)
plt.close()
print("\nSaved: 13_revenue_by_strategy.png")

# ── Chart 2: Line Chart — Content Strategy Trend (Disney Style) ───────────────
fig, ax = plt.subplots(figsize=(12, 6))
fig.patch.set_facecolor('#0D1B2A')
ax.set_facecolor('#0D1B2A')

COLOR_ORIGINAL = '#9AA8B8'   # muted silver-blue
COLOR_ADAPTED  = '#C9A84C'   # Disney gold
COLOR_SEQUEL   = '#C8102E'   # Disney red

ax.plot(yearly['year'], yearly['pct_original'],
        marker='o', label='Original IP',
        color=COLOR_ORIGINAL, linewidth=2.5, markersize=6)
ax.plot(yearly['year'], yearly['pct_adapted'],
        marker='s', label='Adapted IP',
        color=COLOR_ADAPTED,  linewidth=2.5, markersize=6)
ax.plot(yearly['year'], yearly['pct_sequel'],
        marker='^', label='Sequel',
        color=COLOR_SEQUEL,   linewidth=2.5, markersize=6)

ax.axvline(x=2013, color='#C9A84C', linestyle='--', alpha=0.6, linewidth=1.5)
ax.annotate('Inflection Point\n(2013)',
            xy=(2013, 55), xytext=(2010.2, 50),
            fontsize=9, color='#C9A84C',
            arrowprops=dict(arrowstyle='->', color='#C9A84C'))

ax.set_title('Content Strategy Trend in Box Office Films (2000–2016)',
             fontsize=14, fontweight='bold', color='white', pad=15)
ax.set_xlabel('Year', color='white', fontsize=11)
ax.set_ylabel('Percentage of Films (%)', color='white', fontsize=11)
ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))
ax.tick_params(colors='white')
ax.spines[['top', 'right']].set_visible(False)
ax.spines[['left', 'bottom']].set_color('#444444')
ax.grid(True, alpha=0.2, color='white')
ax.legend(facecolor='#1A2A3A', labelcolor='white',
          fontsize=10, edgecolor='#444444')

plt.tight_layout()
plt.savefig('14_content_trend.png', dpi=150, facecolor=fig.get_facecolor())
plt.close()
print("Saved: content_trend.png")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "=" * 55)
print("KEY FINDINGS SUMMARY")
print("=" * 55)
print("  Original IP only          : $105.2M")
print("  Adapted IP (non-sequel)   : $176.5M")
print("  Sequel (non-adapted)      : $261.5M")
print("  Famous Composer           : $292.0M")
print("  Sequel + Adapted IP       : $426.9M  <- Top performer")
print()
print("  Trend (2000 -> 2016):")
print("    Original IP  : 89% -> 59%  (-30pp)")
print("    Adapted IP   : 10% -> 32%  (+22pp)")
print("    Sequel       :  1% -> 15%  (+14pp)")
print()
print("  Inflection point: ~2013 (streaming & short-form video era)")
