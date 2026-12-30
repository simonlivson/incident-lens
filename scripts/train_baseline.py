"""
Train the first model: TF-IDF + Logistic Regression.
This is the baseline, the simple score that DistilBERT has to beat.

1. Load the frozen splits and keep only train and validation issues.
2. Turn the cleaned text into numbers with TF-IDF.
3. Train Logistic Regression on the train issues.
4. Score it on the validation issues.

The test set is held back until the final evaluation.
Prints only counts and scores, never issue text, and saves no files.
"""

from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score

CLEAN_FILE = Path("data/processed/issues_clean.jsonl")
SPLITS_FILE = Path("data/splits/issue_splits.csv")
RANDOM_SEED = 42  # same fixed seed as the Day 1 splits

# ---------- 1. Load train and validation only ----------
splits = pd.read_csv(SPLITS_FILE)
dev_splits = splits[splits["split"].isin(["train", "validation"])]
# By hand: dev_splits = splits[[s == "train" or s == "validation" for s in splits["split"]]]

issues = pd.read_json(CLEAN_FILE, lines=True)
issues = dev_splits[["issue_number", "team", "split"]].merge(
    issues[["issue_number", "text"]], on="issue_number", how="inner"
)
# By hand: text_by_number = dict(zip(issues["issue_number"], issues["text"]))
#          then keep each train/validation row and attach text_by_number[...]
assert len(issues) == len(dev_splits), "Some train or validation issues have no cleaned text"

train = issues[issues["split"] == "train"]
validation = issues[issues["split"] == "validation"]
print(f"Train: {len(train)} issues, validation: {len(validation)} issues")
print(f"Test: {(splits['split'] == 'test').sum()} issues, held back and not used")

# ---------- 2. Text -> TF-IDF numbers ----------
# TF-IDF gives a word a high number when it appears often in this issue
# but rarely across all issues, so it says something specific.
tfidf = TfidfVectorizer(min_df=2)  # ignore words that appear in only one training issue

# Learn the word list and each word's rarity from train only, so validation stays unseen
X_train = tfidf.fit_transform(train["text"])
# By hand: tfidf.fit(train["text"])
#          X_train = tfidf.transform(train["text"])

# Use the same word list for validation, without learning anything new from it
X_validation = tfidf.transform(validation["text"])
print(f"\nTF-IDF table: {X_train.shape[0]} training issues x {X_train.shape[1]} different words")
print(f"Validation issues with no known words: {(X_validation.getnnz(axis=1) == 0).sum()}")

# ---------- 3. Train ----------
model = LogisticRegression(
    alpha=1.0,                # regularization: keeps weights from growing too large (larger alpha = stronger limit)
    class_weight="balanced",  # gives smaller teams more weight during training
    max_iter=1000,            # enough training steps for the model to settle
    random_state=RANDOM_SEED,
)
model.fit(X_train, train["team"])
print(f"\nLogistic Regression finished after {int(model.n_iter_.max())} training steps (limit {model.max_iter})")

team_counts = train["team"].value_counts()
print("Training issues and class weight per team:")
for team in model.classes_:
    weight = len(train) / (len(model.classes_) * team_counts[team])  # what class_weight="balanced" uses
    print(f"  {team}: {team_counts[team]} issues, weight {weight:.2f}")

# ---------- 4. Score on validation ----------
predictions = model.predict(X_validation)
# By hand: predictions = model.classes_[model.predict_proba(X_validation).argmax(axis=1)]

accuracy = accuracy_score(validation["team"], predictions)
# By hand: correct = sum(guess == actual for guess, actual in zip(predictions, validation["team"]))
#          accuracy = correct / len(validation)

# Macro-F1 gives every team the same say: compute F1 for each team, then take the plain average
team_f1 = f1_score(validation["team"], predictions, labels=model.classes_, average=None, zero_division=0)
macro_f1 = f1_score(validation["team"], predictions, average="macro", zero_division=0)
# By hand: macro_f1 = sum(team_f1) / len(team_f1)

# The simplest guess: always pick the team with the most training issues
biggest_team = team_counts.index[0]
simple_predictions = [biggest_team] * len(validation)
simple_accuracy = accuracy_score(validation["team"], simple_predictions)
simple_macro_f1 = f1_score(validation["team"], simple_predictions, average="macro", zero_division=0)

print("\nPer team, validation:")
print(classification_report(validation["team"], predictions, digits=3, zero_division=0))
print(f"Macro-F1 by hand: {team_f1.sum():.3f} / {len(team_f1)} teams = {team_f1.sum() / len(team_f1):.3f}")

print(f"\n{'Validation results':38} {'Accuracy':>9} {'Macro-F1':>9}")
print(f"{'Always ' + biggest_team:38} {simple_accuracy:9.3f} {simple_macro_f1:9.3f}")
print(f"{'TF-IDF + Logistic Regression':38} {accuracy:9.3f} {macro_f1:9.3f}")
print(f"Correct on validation: {int(round(accuracy * len(validation)))} of {len(validation)} issues")
print(f"Macro-F1 gain over always picking one team: {macro_f1 - simple_macro_f1:+.3f}")

train_macro_f1 = f1_score(train["team"], model.predict(X_train), average="macro", zero_division=0)
print(f"\nMacro-F1 on train: {train_macro_f1:.3f}, on validation: {macro_f1:.3f}, gap: {train_macro_f1 - macro_f1:.3f}")
