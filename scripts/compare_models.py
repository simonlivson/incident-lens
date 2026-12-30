"""Compare the two saved models on the same validation issues. Nothing is trained here.
The test set is not used. Prints and saves only counts, scores and team names, never issue text."""

import joblib
import matplotlib
matplotlib.use("Agg")  # draw straight into an image file instead of opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 256  # the same length used to train DistilBERT

# ---------- 1. Validation data only ----------
splits = pd.read_csv("data/splits/issue_splits.csv")
splits = splits[splits["split"].isin(["train", "validation"])]  # leave the test set out
issues = pd.read_json("data/processed/issues_clean.jsonl", lines=True)
issues = splits.merge(issues[["issue_number", "text"]], on="issue_number", how="inner")
validation = issues[issues["split"] == "validation"]
assert len(issues) == len(splits) and len(validation) == 413, "Expected all 413 validation issues"
texts = validation["text"].tolist()
actual = validation["team"].to_numpy()
print(f"Validation: {len(validation)} issues. Test set not used.")

# ---------- 2. Load both saved models and predict ----------
baseline = joblib.load("models/baseline_tfidf_logreg.joblib")
base_pred = baseline["model"].predict(baseline["tfidf"].transform(texts))

bert_dir = "models/distilbert"
tokenizer = AutoTokenizer.from_pretrained(bert_dir, local_files_only=True)
bert = AutoModelForSequenceClassification.from_pretrained(bert_dir, local_files_only=True)
bert.eval()  # prediction only, no learning
bert_pred = []
with torch.no_grad():
    for start in range(0, len(texts), 8):  # 8 issues at a time, as during training
        batch = tokenizer(texts[start:start + 8], truncation=True, max_length=MAX_LENGTH,
                          padding="max_length", return_tensors="pt")
        logits = bert(**batch).logits  # one score per team
        for number in logits.argmax(dim=1).tolist():  # the team with the highest score
            bert_pred.append(bert.config.id2label[number])
bert_pred = np.array(bert_pred)
teams = list(baseline["model"].classes_)

# ---------- 3. Scores and check against saved results ----------
rows = {}
for name, pred in [("Baseline", base_pred), ("DistilBERT", bert_pred)]:
    macro_f1 = f1_score(actual, pred, labels=teams, average="macro", zero_division=0)
    team_f1 = f1_score(actual, pred, labels=teams, average=None, zero_division=0)
    # By hand: macro_f1 = sum(team_f1) / len(teams)
    rows[name] = {"correct": int((pred == actual).sum()),
                  "accuracy": accuracy_score(actual, pred), "macro_f1": macro_f1}
    for team, score in zip(teams, team_f1):
        rows[name]["f1_" + team] = score
scores = pd.DataFrame(rows).round(4)
print("\nValidation scores:")
print(scores.to_string())

base_saved = pd.read_csv("reports/baseline_metrics.csv")
base_saved = base_saved[base_saved["alpha"] == baseline["alpha"]].iloc[0]
bert_saved = pd.read_csv("reports/distilbert_metrics.csv")
bert_saved = bert_saved[bert_saved["kept"]].iloc[0]
for name, saved in [("Baseline", base_saved), ("DistilBERT", bert_saved)]:
    assert scores.loc["accuracy", name] == saved["validation_accuracy"], f"{name} accuracy differs"
    assert scores.loc["macro_f1", name] == saved["validation_macro_f1"], f"{name} macro-F1 differs"
print("Both models match their recorded scores.")

# ---------- 4. Agreement between the models ----------
base_ok = base_pred == actual
bert_ok = bert_pred == actual
agreement = pd.Series({
    "same_prediction": int((base_pred == bert_pred).sum()),
    "both_correct": int((base_ok & bert_ok).sum()),
    "only_baseline_correct": int((base_ok & ~bert_ok).sum()),
    "only_distilbert_correct": int((~base_ok & bert_ok).sum()),
    "both_wrong": int((~base_ok & ~bert_ok).sum()),
})
# By hand: agree = [a == b for a, b in zip(base_pred, bert_pred)]
print("\nAgreement (number of validation issues):")
print(agreement.to_string())
print(f"Same prediction: {agreement['same_prediction']}/{len(validation)} "
      f"({agreement['same_prediction'] / len(validation):.1%})")
print(f"Net difference in correct issues, DistilBERT minus Baseline: {int(bert_ok.sum() - base_ok.sum()):+d}")

# ---------- 5. Observation: short and long validation issues ----------
# Count the tokens in each full issue, before DistilBERT cuts it at 256
lengths = [len(ids) for ids in tokenizer(texts, verbose=False)["input_ids"]]
long_issue = np.array(lengths) > MAX_LENGTH
length_rows = []
for label, group in [("up to 256 tokens", ~long_issue), ("over 256 tokens", long_issue)]:
    length_rows.append({
        "group": label,
        "issues": int(group.sum()),
        "baseline_correct": int(base_ok[group].sum()),
        "distilbert_correct": int(bert_ok[group].sum()),
        "baseline_accuracy": round(float(base_ok[group].mean()), 4),
        "distilbert_accuracy": round(float(bert_ok[group].mean()), 4),
    })
by_length = pd.DataFrame(length_rows)
print("\nObservation only: accuracy by validation issue length (does not prove length caused the difference):")
print(by_length.to_string(index=False))

# ---------- 6. Save numbers and side-by-side confusion matrices ----------
scores.to_csv("reports/model_comparison.csv", index_label="measure")
agreement.to_csv("reports/model_agreement.csv", index_label="measure", header=["issues"])
by_length.to_csv("reports/model_comparison_by_length.csv", index=False)

figure, axes = plt.subplots(1, 2, figsize=(16, 7))
short_names = [team.replace("sig/", "") for team in teams]
for ax, name, pred in [(axes[0], "Baseline", base_pred), (axes[1], "DistilBERT", bert_pred)]:
    display = ConfusionMatrixDisplay.from_predictions(
        actual, pred, labels=teams, display_labels=short_names, cmap="Blues",
        colorbar=False, xticks_rotation=30, ax=ax)
    # By hand: row = true team, column = predicted team, cell = number of issues
    ax.set_title(f"{name}: {int((pred == actual).sum())}/{len(validation)} correct")
figure.suptitle("Confusion matrices on validation (counts)")
plt.tight_layout()
plt.savefig("reports/figures/model_comparison_confusion_matrices.png", dpi=150)
plt.close()
print("\nSaved reports/model_comparison.csv, reports/model_agreement.csv, "
      "reports/model_comparison_by_length.csv and reports/figures/model_comparison_confusion_matrices.png")
