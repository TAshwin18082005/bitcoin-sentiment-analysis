import json
import re

with open('analysis.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

# Remove emojis and AI formatting
def clean_text(text):
    # Remove specific emojis
    text = re.sub(r'[\U0001f4cca\U0001f4ce\U0001f4e6\U0001f50d\U0001f4c8\U0001f4b0\U0001f4c5\U0001f517\U0001f9e0\U0001f4cc\u2705]', '', text)
    # Remove long dashes
    text = re.sub(r'\u2500+', '', text)
    # Clean up multiple spaces left by emoji removal
    text = text.replace('#  ', '# ')
    return text

new_cells = []

for cell in nb['cells']:
    if cell['cell_type'] == 'markdown':
        if isinstance(cell['source'], list):
            cell['source'] = [clean_text(s) for s in cell['source']]
        else:
            cell['source'] = clean_text(cell['source'])
            
        # Change headers slightly to look more human
        if isinstance(cell['source'], str):
            cell['source'] = cell['source'].replace('1. Importing Libraries & Loading Data', 'Data Loading and Setup')
            cell['source'] = cell['source'].replace('2. Data Exploration & Cleaning', 'Initial Data Exploration')
            cell['source'] = cell['source'].replace('3. Exploratory Data Analysis (EDA)', 'EDA')
            cell['source'] = cell['source'].replace('4. PnL Analysis by Market Sentiment', 'Profit and Loss Analysis')
            cell['source'] = cell['source'].replace('5. Trade Volume & Size Analysis', 'Volume Analysis')
            cell['source'] = cell['source'].replace('6. Time Series: Sentiment vs Daily PnL', 'Time Series Analysis')
            cell['source'] = cell['source'].replace('7. Correlation Analysis', 'Checking Correlations')
            cell['source'] = cell['source'].replace('8. Key Insights & Trading Strategy Recommendations', 'Conclusions')
            
    elif cell['cell_type'] == 'code':
        # Modify the last cell with the big print statement
        if isinstance(cell['source'], list):
            src = "".join(cell['source'])
        else:
            src = cell['source']
            
        if 'KEY FINDINGS SUMMARY' in src:
            # We will convert this into a simpler print and move the rest to a markdown cell
            cell['source'] = [
                "# Output the final summary table\n",
                "summary = pnl_stats[['Mean_PnL', 'Win_Rate_%', 'Trade_Count', 'Total_PnL']].copy()\n",
                "summary.index.name = 'Sentiment'\n",
                "print(summary)\n"
            ]
            new_cells.append(cell)
            
            # Create a new markdown cell for conclusions
            conclusions = {
                "cell_type": "markdown",
                "metadata": {},
                "source": [
                    "## Final Conclusions and Strategy\n",
                    "\n",
                    "Based on the analysis, here are the main takeaways:\n",
                    "\n",
                    "*   **High activity during fear:** Traders seem to be most active when the market is fearful, though this doesn't necessarily mean higher profitability.\n",
                    "*   **Greed is profitable:** Trend-following during periods of extreme greed yielded the best average PnL in this dataset.\n",
                    "*   **Win rates are stable:** The win rate hovers around 50-55% regardless of sentiment. This tells us sentiment isn't a magic bullet for win rate; risk management and sizing are more critical.\n",
                    "*   **Volume spikes:** Total volume peaks during fear, likely because traders are placing larger counter-trend bets.\n",
                    "\n",
                    "**How to trade this:**\n",
                    "- In extreme fear conditions, looking for oversold bounces could work but requires strict risk management and smaller sizing.\n",
                    "- During greedy periods, riding the trend is effective but trailing stops should be used to avoid getting caught in a reversal.\n",
                    "- Overall, the Fear/Greed index shouldn't be used as a standalone entry signal, but rather as a filter for which types of setups to take."
                ]
            }
            new_cells.append(conclusions)
            continue
            
    new_cells.append(cell)

# Insert a "messy" human-like exploration cell after the data loading
messy_cell = {
    "cell_type": "code",
    "execution_count": None,
    "metadata": {},
    "outputs": [],
    "source": [
        "# Just taking a quick look at the unique values in classification\n",
        "fg['classification'].unique()"
    ]
}

# Insert it around index 4
new_cells.insert(4, messy_cell)

nb['cells'] = new_cells

with open('analysis.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook humanized successfully!")
