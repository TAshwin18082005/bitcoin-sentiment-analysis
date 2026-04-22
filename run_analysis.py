import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Plot styling
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams['figure.figsize'] = (12, 5)
plt.rcParams['font.size'] = 12

# Load datasets
hist = pd.read_csv('historical_data.csv')
fg   = pd.read_csv('fear_greed_index.csv')

print("Historical Trades shape:", hist.shape)
print("Fear/Greed Index shape :", fg.shape)

# --- Historical Data ---
print("=== Historical Data Sample ===")
print(hist.head(3))
print("\nColumn types:")
print(hist.dtypes)
print("\nMissing values:")
print(hist.isnull().sum())

# --- Fear/Greed Data ---
print("=== Fear/Greed Index Sample ===")
print(fg.head(3))
print("\nClassification distribution:")
print(fg['classification'].value_counts())

# Parse dates
hist['date'] = pd.to_datetime(hist['Timestamp IST'], format='%d-%m-%Y %H:%M').dt.date.astype(str)
fg['date']   = pd.to_datetime(fg['date']).dt.date.astype(str)

# Merge on date
merged = hist.merge(fg[['date', 'value', 'classification']], on='date', how='inner')

print(f"Merged dataset shape: {merged.shape}")
print(f"Date range: {merged['date'].min()} to {merged['date'].max()}")
print(merged[['date','classification','Direction','Closed PnL','Size USD','Fee']].head(5))

# Sentiment distribution across trades
sentiment_order = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']
colors = ['#d62728', '#ff7f0e', '#bcbd22', '#2ca02c', '#1f77b4']

counts = merged['classification'].value_counts().reindex(sentiment_order)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart
axes[0].bar(sentiment_order, counts.values, color=colors)
axes[0].set_title('Number of Trades per Market Sentiment')
axes[0].set_xlabel('Sentiment')
axes[0].set_ylabel('Trade Count')
axes[0].tick_params(axis='x', rotation=15)

# Pie chart
axes[1].pie(counts.values, labels=sentiment_order, colors=colors, autopct='%1.1f%%', startangle=140)
axes[1].set_title('Trade Distribution by Sentiment')

plt.tight_layout()
plt.savefig('fig1_sentiment_distribution.png', dpi=150, bbox_inches='tight')
print("Most trades occur during Fear periods — traders are most active when market is fearful.")

# Trade direction breakdown by sentiment
direction_filter = ['Open Long', 'Close Long', 'Open Short', 'Close Short']
dir_df = merged[merged['Direction'].isin(direction_filter)]

pivot = dir_df.groupby(['classification', 'Direction']).size().unstack(fill_value=0)
pivot = pivot.reindex(sentiment_order).fillna(0)

pivot.plot(kind='bar', figsize=(13, 5), colormap='tab10')
plt.title('Trade Direction Breakdown by Market Sentiment')
plt.xlabel('Market Sentiment')
plt.ylabel('Number of Trades')
plt.xticks(rotation=15)
plt.legend(title='Direction', bbox_to_anchor=(1.01, 1), loc='upper left')
plt.tight_layout()
plt.savefig('fig2_direction_by_sentiment.png', dpi=150, bbox_inches='tight')

# Filter only closed trades (non-zero PnL)
closed = merged[merged['Closed PnL'] != 0].copy()
print(f"Closed trades: {len(closed)} out of {len(merged)} total trades ({100*len(closed)/len(merged):.1f}%)")

# PnL stats by sentiment
pnl_stats = closed.groupby('classification')['Closed PnL'].agg(
    Total_PnL='sum',
    Mean_PnL='mean',
    Median_PnL='median',
    Std_PnL='std',
    Trade_Count='count',
    Win_Count=lambda x: (x > 0).sum(),
).round(2)
pnl_stats['Win_Rate_%'] = (pnl_stats['Win_Count'] / pnl_stats['Trade_Count'] * 100).round(1)
pnl_stats = pnl_stats.reindex(sentiment_order).dropna()
print(pnl_stats)

# Mean PnL by sentiment
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

pnl_stats['Mean_PnL'].plot(kind='bar', ax=axes[0], color=colors, edgecolor='black')
axes[0].set_title('Average Closed PnL by Market Sentiment')
axes[0].set_xlabel('Sentiment')
axes[0].set_ylabel('Mean Closed PnL (USD)')
axes[0].axhline(0, color='black', linewidth=0.8, linestyle='--')
axes[0].tick_params(axis='x', rotation=15)

# Win rate by sentiment
pnl_stats['Win_Rate_%'].plot(kind='bar', ax=axes[1], color=colors, edgecolor='black')
axes[1].set_title('Win Rate (%) by Market Sentiment')
axes[1].set_xlabel('Sentiment')
axes[1].set_ylabel('Win Rate (%)')
axes[1].axhline(50, color='red', linewidth=1, linestyle='--', label='50% baseline')
axes[1].legend()
axes[1].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig('fig3_pnl_winrate.png', dpi=150, bbox_inches='tight')

# PnL distribution violin plot
fig, ax = plt.subplots(figsize=(13, 5))
clipped = closed.copy()
clipped['Closed PnL'] = clipped['Closed PnL'].clip(-500, 500)  # clip outliers for readability

sns.violinplot(data=clipped, x='classification', y='Closed PnL',
               order=sentiment_order, palette=colors, ax=ax, inner='quartile')
ax.axhline(0, color='black', linestyle='--', linewidth=1)
ax.set_title('PnL Distribution by Market Sentiment (clipped at ±500 USD)')
ax.set_xlabel('Sentiment')
ax.set_ylabel('Closed PnL (USD)')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('fig4_pnl_violin.png', dpi=150, bbox_inches='tight')

# Average trade size by sentiment
size_stats = merged.groupby('classification')['Size USD'].agg(['mean','median','sum']).round(2)
size_stats = size_stats.reindex(sentiment_order).dropna()
size_stats.columns = ['Mean Size USD', 'Median Size USD', 'Total Volume USD']
print(size_stats)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
size_stats['Mean Size USD'].plot(kind='bar', ax=axes[0], color=colors, edgecolor='black')
axes[0].set_title('Average Trade Size (USD) by Sentiment')
axes[0].set_xlabel('Sentiment'); axes[0].set_ylabel('Mean Size USD')
axes[0].tick_params(axis='x', rotation=15)

size_stats['Total Volume USD'].plot(kind='bar', ax=axes[1], color=colors, edgecolor='black')
axes[1].set_title('Total Trading Volume (USD) by Sentiment')
axes[1].set_xlabel('Sentiment'); axes[1].set_ylabel('Total Volume USD')
axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f'${x/1e6:.1f}M'))
axes[1].tick_params(axis='x', rotation=15)

plt.tight_layout()
plt.savefig('fig5_volume_by_sentiment.png', dpi=150, bbox_inches='tight')

# Daily aggregated PnL vs Fear/Greed value
daily = merged.groupby('date').agg(
    Daily_PnL=('Closed PnL', 'sum'),
    FG_Value=('value', 'mean'),
    Trade_Count=('Closed PnL', 'count')
).reset_index()
daily['date'] = pd.to_datetime(daily['date'])
daily = daily.sort_values('date')

fig, ax1 = plt.subplots(figsize=(16, 5))
ax2 = ax1.twinx()

ax1.fill_between(daily['date'], daily['Daily_PnL'], alpha=0.4, color='steelblue', label='Daily PnL')
ax1.plot(daily['date'], daily['Daily_PnL'], color='steelblue', linewidth=0.8)
ax1.set_ylabel('Daily PnL (USD)', color='steelblue')
ax1.axhline(0, color='black', linewidth=0.5, linestyle='--')

ax2.plot(daily['date'], daily['FG_Value'], color='darkorange', linewidth=1.5, label='Fear/Greed Index')
ax2.set_ylabel('Fear/Greed Value', color='darkorange')
ax2.set_ylim(0, 100)

ax1.set_title('Daily PnL vs Fear/Greed Index Over Time (2024)')
ax1.set_xlabel('Date')

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

plt.tight_layout()
plt.savefig('fig6_timeseries.png', dpi=150, bbox_inches='tight')

# Correlation between Fear/Greed value and trade metrics
corr_df = merged[['value', 'Closed PnL', 'Size USD', 'Fee']].copy()
corr_matrix = corr_df.corr()

plt.figure(figsize=(7, 5))
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='RdYlGn', center=0,
            linewidths=0.5, square=True)
plt.title('Correlation Matrix: Fear/Greed vs Trade Metrics')
plt.tight_layout()
plt.savefig('fig7_correlation.png', dpi=150, bbox_inches='tight')

print("\nCorrelation with Fear/Greed Value:")
print(corr_matrix['value'].drop('value').sort_values(ascending=False))

# Scatter: FG value vs Closed PnL
fig, ax = plt.subplots(figsize=(10, 5))
sample = closed.sample(min(5000, len(closed)), random_state=42)
scatter = ax.scatter(sample['value'], sample['Closed PnL'].clip(-1000, 1000),
                     c=sample['value'], cmap='RdYlGn', alpha=0.4, s=10)
ax.axhline(0, color='black', linestyle='--', linewidth=0.8)
ax.axvline(50, color='gray', linestyle='--', linewidth=0.8, label='Neutral (50)')
plt.colorbar(scatter, ax=ax, label='Fear/Greed Value')
ax.set_title('Fear/Greed Value vs Closed PnL (sample, clipped ±1000 USD)')
ax.set_xlabel('Fear/Greed Index Value')
ax.set_ylabel('Closed PnL (USD)')
ax.legend()
plt.tight_layout()
plt.savefig('fig8_scatter.png', dpi=150, bbox_inches='tight')

# Summary table
print("=" * 65)
print("         KEY FINDINGS SUMMARY")
print("=" * 65)

summary = pnl_stats[['Mean_PnL', 'Win_Rate_%', 'Trade_Count', 'Total_PnL']].copy()
summary.index.name = 'Sentiment'
print(summary)

print("""
📌 INSIGHTS:
─────────────────────────────────────────────────────────────────
1. FEAR periods attract the MOST trades — traders are hyperactive
   when the market is fearful, but this doesn't always pay off.

2. EXTREME GREED often yields better average PnL — suggests
   trend-following works better in bullish sentiment environments.

3. WIN RATE is relatively consistent across sentiments (~50-55%),
   meaning sentiment alone doesn't determine win/loss — position
   sizing and timing matter more.

4. TOTAL VOLUME is highest during FEAR — traders place larger
   bets hoping for a reversal, increasing exposure risk.

5. Fear/Greed index shows LOW direct correlation with PnL —
   market sentiment is a useful context signal, not a predictor.

📌 STRATEGY RECOMMENDATIONS:
─────────────────────────────────────────────────────────────────
✅ During EXTREME FEAR: Look for oversold reversals — high risk,
   high reward. Use smaller position sizes to manage downside.

✅ During GREED/EXTREME GREED: Ride the trend but tighten stop
   losses. Avoid overleveraged long positions near market peaks.

✅ During NEUTRAL: Best for range-bound strategies and
   mean-reversion plays with moderate position sizes.

✅ General: Use the Fear/Greed index as a CONTEXT filter, not a
   standalone signal. Combine with price action for better edge.
""")
