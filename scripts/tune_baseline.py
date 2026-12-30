"""Tune Logistic Regression on validation macro-F1. The test set is not used.
Prints and saves only counts, scores and team names, never issue text."""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # draw straight into an image file instead of opening a window
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score

# ---------- 1. Train and validation data ----------
splits = pd.read_csv("data/splits/issue_splits.csv")
splits = splits[splits["split"].isin(["train", "validation"])]  # leave the test set out
issues = pd.read_json("data/processed/issues_clean.jsonl", lines=True)
issues = splits.merge(issues[["issue_number", "text"]], on="issue_number", how="inner")  # attach each cleaned text to its split
assert len(issues) == len(splits), "Some train or validation issues have no cleaned text"
train = issues[issues["split"] == "train"]
validation = issues[issues["split"] == "validation"]
print(f"Train: {len(train)} issues, validation: {len(validation)} issues. Test set not used.")

# ---------- 2. Text -> TF-IDF numbers ----------
tfidf = TfidfVectorizer(min_df=2)  # ignore words that appear in only one training issue
X_train = tfidf.fit_transform(train["text"])  # learn the word list from train only
X_validation = tfidf.transform(validation["text"])  # use that same word list for validation
print(f"TF-IDF learned {X_train.shape[1]} different words from train")

# ---------- 3. Try each alpha ----------
ALPHAS = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0]  # small alpha = weak limit, large alpha = strong limit
rows = []  # one row of scores per alpha
best_macro_f1 = -1  # lower than any possible score, so the first model always replaces it

for alpha in ALPHAS:
    # alpha keeps the weights from growing too large; "balanced" gives smaller teams more weight
    model = LogisticRegression(alpha=alpha, class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(X_train, train["team"])
    steps = int(model.n_iter_.max())
    assert steps < 1000, f"alpha {alpha} did not settle within 1000 steps"

    predictions = model.predict(X_validation)
    accuracy = accuracy_score(validation["team"], predictions)
    # By hand: accuracy = number of correct predictions / len(validation)
    macro_f1 = f1_score(validation["team"], predictions, average="macro", zero_division=0)  # every team counts equally
    rows.append({
        "alpha": alpha,
        "steps": steps,
        "validation_correct": int(round(accuracy * len(validation))),
        "validation_issues": len(validation),
        "validation_accuracy": accuracy,
        "validation_macro_f1": macro_f1,
    })

    if macro_f1 > best_macro_f1:  # remember this model if it is the best so far
        best_macro_f1 = macro_f1
        best_model = model
        best_predictions = predictions

metrics = pd.DataFrame(rows).round(4)
print("\nValidation results for each alpha:")
print(metrics.to_string(index=False))  # show every column, without the row numbers
metrics.to_csv("reports/baseline_metrics.csv", index=False)

# ---------- 4. Compare with alpha 1.0 from stage 1 ----------
best_alpha = best_model.alpha
base = metrics[metrics["alpha"] == 1.0].iloc[0]  # the row from stage 1's alpha
is_correct = (best_predictions == validation["team"].to_numpy())
print(f"\nBest alpha: {best_alpha}")
print(f"Macro-F1: alpha 1.0 = {base['validation_macro_f1']:.4f}, best = {best_macro_f1:.4f}")
print(f"Correct: alpha 1.0 = {int(base['validation_correct'])}/{len(validation)}, "
      f"best = {is_correct.sum()}/{len(validation)}, "
      f"difference {is_correct.sum() - int(base['validation_correct']):+d}")

# ---------- 5. Confusion matrix ----------
figure, axes = plt.subplots(figsize=(9, 7))  # a wide figure so the team names do not overlap
display = ConfusionMatrixDisplay.from_predictions(
    validation["team"], best_predictions, labels=best_model.classes_, cmap="Blues", xticks_rotation=30, ax=axes
)
# By hand: cell [i][j] counts validation issues whose true team is i and whose predicted team is j
print("\nConfusion matrix on validation (rows = true team, columns = predicted team):")
short_names = [team.replace("sig/", "") for team in best_model.classes_]
print(pd.DataFrame(display.confusion_matrix, index=short_names, columns=short_names))
print(f"Wrong predictions: {len(validation) - is_correct.sum()} of {len(validation)}")
plt.title(f"Baseline confusion matrix on validation (alpha {best_alpha}, counts)")
plt.tight_layout()
plt.savefig("reports/figures/baseline_confusion_matrix.png", dpi=150)
plt.close()

# ---------- 6. Save and reload the chosen model ----------
Path("models").mkdir(exist_ok=True)  # models/ stays local (.gitignore)
joblib.dump({"tfidf": tfidf, "model": best_model, "alpha": best_alpha}, "models/baseline_tfidf_logreg.joblib")
saved = joblib.load("models/baseline_tfidf_logreg.joblib")
same = bool((saved["model"].predict(saved["tfidf"].transform(validation["text"])) == best_predictions).all())
print("\nSaved reports/baseline_metrics.csv, reports/figures/baseline_confusion_matrix.png")
print("Saved models/baseline_tfidf_logreg.joblib")
print(f"Reloaded model gives identical validation predictions: {same}")
assert same, "Reloaded model predictions differ"
