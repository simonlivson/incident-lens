"""
Look at the data before training anything (EDA = Exploratory Data Analysis).

1. Class balance: how many issues each team has in train, validation and test.
2. Text length: how long the cleaned texts are, team by team.

Prints the numbers and saves two charts to reports/figures/.
The charts show only counts and lengths, never issue text, so they are safe to commit.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # draw straight into image files instead of opening a window
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

CLEAN_FILE = Path("data/processed/issues_clean.jsonl")
SPLITS_FILE = Path("data/splits/issue_splits.csv")
FIGURES_DIR = Path("reports/figures")
SPLIT_ORDER = ["train", "validation", "test"]
ROUGH_WORD_LIMIT = 400  # DistilBERT reads at most 512 word pieces; ~400 words is a rough line for that

issues = pd.read_json(CLEAN_FILE, lines=True)
splits = pd.read_csv(SPLITS_FILE)

# Attach each issue's split (train/validation/test), matching on the issue number
issues = issues.merge(splits[["issue_number", "split"]], on="issue_number", how="inner")
# By hand: split_by_number = dict(zip(splits["issue_number"], splits["split"]))
#          issues["split"] = [split_by_number[number] for number in issues["issue_number"]]
print(f"Issues with cleaned text and a split: {len(issues)}")

# Same team order in every chart and table: biggest team first
team_order = issues["team"].value_counts().index.tolist()
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 1. Class balance ----------
counts_per_split = pd.crosstab(issues["team"], issues["split"]).reindex(index=team_order, columns=SPLIT_ORDER)
print("\nIssues per team and split:")
print(counts_per_split)

share_percent = issues["team"].value_counts(normalize=True).mul(100).round(1)
# By hand: share_percent = issues["team"].value_counts() / len(issues) * 100
print("\nShare of all issues per team (%):")
print(share_percent)

plt.figure(figsize=(9, 5))
sns.countplot(data=issues, x="team", hue="split", order=team_order, hue_order=SPLIT_ORDER)
plt.title("Issues per team in each split")
plt.xlabel("Team")
plt.ylabel("Number of issues")
plt.tight_layout()
plt.savefig(FIGURES_DIR / "class_balance.png", dpi=150)
plt.close()

# ---------- 2. Text length ----------
issues["word_count"] = issues["text"].str.split().str.len()
# By hand: issues["word_count"] = [len(text.split()) for text in issues["text"]]

length_by_team = issues.groupby("team")["word_count"].describe()
print("\nWords per cleaned issue, by team:")
print(length_by_team[["count", "25%", "50%", "75%", "max"]].reindex(team_order).round(0))

share_over_limit = (issues["word_count"] > ROUGH_WORD_LIMIT).mean() * 100
# By hand: share_over_limit = sum(1 for n in issues["word_count"] if n > ROUGH_WORD_LIMIT) / len(issues) * 100
print(f"\nIssues longer than {ROUGH_WORD_LIMIT} words: {share_over_limit:.1f}%")

plt.figure(figsize=(9, 5))
sns.boxplot(data=issues, x="team", y="word_count", order=team_order, showfliers=False)
plt.axhline(ROUGH_WORD_LIMIT, color="red", linestyle="--", label=f"{ROUGH_WORD_LIMIT} words (rough DistilBERT limit)")
plt.title("Words per cleaned issue, by team (very long outliers hidden)")
plt.xlabel("Team")
plt.ylabel("Words")
plt.legend()
plt.tight_layout()
plt.savefig(FIGURES_DIR / "text_length.png", dpi=150)
plt.close()

print(f"\nSaved {FIGURES_DIR / 'class_balance.png'} and {FIGURES_DIR / 'text_length.png'}")