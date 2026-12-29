"""
Freeze the dataset: split the downloaded issues into train, validation and test,
and save only the issue numbers, teams and split names to data/splits/issue_splits.csv.
This small file is public, so anyone can rebuild exactly the same dataset.
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAW_FILE = Path("data/raw/issues.jsonl")
SPLITS_FILE = Path("data/splits/issue_splits.csv")
RANDOM_SEED = 42  # fixed seed: the "random" shuffle comes out the same every time

issues = pd.read_json(RAW_FILE, lines=True)  # one JSON record per line -> one table row
print(f"Loaded {len(issues)} issues")

# Step 1: keep 70% for training, hold back the other 30%
train_issues, held_back_issues = train_test_split(
    issues,
    test_size=0.30,
    stratify=issues["team"],  # keep each team's share the same in both parts
    random_state=RANDOM_SEED,
)

# Step 2: cut the held-back 30% in half: 15% validation, 15% test
validation_issues, test_issues = train_test_split(
    held_back_issues,
    test_size=0.50,
    stratify=held_back_issues["team"],
    random_state=RANDOM_SEED,
)

# By hand, a stratified split does this for each team separately, then joins the teams back together:
#   team_rows = issues[issues["team"] == team].sample(frac=1, random_state=RANDOM_SEED)  # shuffle that team
#   cut_point = int(len(team_rows) * 0.70)
#   team_train, team_held_back = team_rows[:cut_point], team_rows[cut_point:]

# Label each row with its split name, then stack the three tables into one
issue_splits = pd.concat([
    train_issues.assign(split="train"),
    validation_issues.assign(split="validation"),
    test_issues.assign(split="test"),
])

# Keep only the public columns (no issue text) and sort by issue number
issue_splits = issue_splits[["issue_number", "team", "split"]].sort_values("issue_number")

SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
issue_splits.to_csv(SPLITS_FILE, index=False)

# Visible check: how many issues of each team landed in each split
print(pd.crosstab(issue_splits["team"], issue_splits["split"], margins=True))
print(f"Saved {len(issue_splits)} issue IDs to {SPLITS_FILE}")