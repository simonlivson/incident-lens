"""
Tune the confidence cutoff of my saved TF-IDF and Logistic Regression classifier.
I use only the 413 validation issues. The test set is not used.
A case passes the gate when its confidence is greater than or equal to the cutoff.
Otherwise it is escalated to a human.
I run this file from the repository root: python scripts/tune_confidence_gate.py
"""

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # I draw straight into an image file instead of opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

CLASSIFIER_FILE = Path("models/baseline_tfidf_logreg.joblib")  # I saved this model on Day 2
SPLITS_FILE = Path("data/splits/issue_splits.csv")  # I froze these splits on Day 1
CLEAN_FILE = Path("data/processed/issues_clean.jsonl")  # I cleaned these texts on Day 1
CONFIDENCE_FILE = Path("data/processed/validation_confidence.csv")  # I keep issue text out of this file
CONFIG_FILE = Path("config/confidence_gate.json")  # My workflow will read the cutoff from here
TABLE_FILE = Path("reports/confidence_gate.csv")
FIGURE_FILE = Path("reports/figures/confidence_gate.png")
REPORT_FILE = Path("reports/confidence_gate_tuning.txt")

CLASSIFIER_NAME = "TF-IDF + Logistic Regression"
TARGET = 0.85  # I want the passed cases to be right at least 85% of the time
# I chose 0.90 after reviewing the validation table.
# At 0.90 on that run, I escalated 70 of 413 issues (17%) and caught 28 of the 40 wrong predictions.
CHOSEN_CUTOFF = 0.90
CHOSEN_RULE = "I chose 0.90 after reviewing the validation cutoff table."
DAY2_CORRECT = 373  # My Day 2 baseline got 373 of 413 validation issues right
DAY2_MACRO_F1 = 0.9005  # My Day 2 baseline validation macro-F1
TABLE_CUTOFFS = np.round(np.arange(0.30, 0.96, 0.05), 2)  # I print cutoffs from 0.30 to 0.95

lines = []  # I collect every printed line so I can save the same text as a report


def say(text=""):
    """Print a line and keep it for the report."""
    print(text)
    lines.append(text)


def score_cutoff(cutoff, confidence, correct):
    """Count what happens at one cutoff."""
    passed = confidence >= cutoff  # I let a case through when it reaches the cutoff
    passed_count = int(passed.sum())
    escalated_count = len(confidence) - passed_count
    wrong_caught = int((~correct & ~passed).sum())  # I count wrong predictions that I escalated
    wrong_passed = int((~correct & passed).sum())  # I count wrong predictions that still passed
    if passed_count == 0:
        pass_accuracy = None  # I cannot divide by zero passed cases
        pass_macro_f1 = None
    else:
        pass_accuracy = float(correct[passed].mean())
        pass_macro_f1 = float(f1_score(
            true_team[passed], predicted_team[passed], average="macro", zero_division=0
        ))
    return {
        "cutoff": float(cutoff),
        "passed": passed_count,
        "passed_share": passed_count / len(confidence),
        "escalated": escalated_count,
        "escalation_rate": escalated_count / len(confidence),
        "wrong_caught": wrong_caught,
        "wrong_passed": wrong_passed,
        "pass_through_accuracy": pass_accuracy,
        "pass_through_macro_f1": pass_macro_f1,
    }


def show(value):
    """Format a score, or say it is not defined."""
    return "not defined" if value is None else f"{value:.4f}"


# ---------- 1. Load the validation issues ----------
for path in [CLASSIFIER_FILE, SPLITS_FILE, CLEAN_FILE]:
    if not path.exists():
        raise FileNotFoundError(f"I could not find {path}. Run from the repository root and check the saved files.")

splits = pd.read_csv(SPLITS_FILE)
validation_ids = splits[splits["split"] == "validation"]  # I keep only the validation IDs, never the test IDs
issues = pd.read_json(CLEAN_FILE, lines=True)
validation = validation_ids.merge(issues[["issue_number", "text"]], on="issue_number", how="left")
assert len(validation) == len(validation_ids), "Some validation issues appear more than once"
assert validation["text"].notna().all(), "Some validation issues have no cleaned text"
say(f"Validation issues: {len(validation)}. Test set not used.")

# ---------- 2. Predict each validation issue ----------
saved = joblib.load(CLASSIFIER_FILE)  # I load the dictionary saved by scripts/tune_baseline.py
numbers = saved["tfidf"].transform(validation["text"])  # I reuse the word weights learned on Day 2
probabilities = saved["model"].predict_proba(numbers)  # I get one probability for each team
# By hand: for each issue I keep the largest of its five probabilities and the team at that position
best = np.argmax(probabilities, axis=1)
confidence = probabilities[np.arange(len(probabilities)), best]
predicted_team = saved["model"].classes_[best]
true_team = validation["team"].to_numpy()
correct = predicted_team == true_team

accuracy = accuracy_score(true_team, predicted_team)
macro_f1 = f1_score(true_team, predicted_team, average="macro", zero_division=0)
say(f"Correct: {int(correct.sum())}/{len(validation)}, accuracy {accuracy:.4f}, macro-F1 {macro_f1:.4f}")
reproduced = int(correct.sum()) == DAY2_CORRECT and round(macro_f1, 4) == DAY2_MACRO_F1
say(f"Same as my Day 2 validation result ({DAY2_CORRECT}/{len(validation)}, macro-F1 {DAY2_MACRO_F1}): {reproduced}")
assert reproduced, "My validation predictions do not match Day 2"
say(f"Confidence ranges from {confidence.min():.4f} to {confidence.max():.4f}.")

CONFIDENCE_FILE.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame({
    "issue_number": validation["issue_number"],
    "true_team": true_team,
    "predicted_team": predicted_team,
    "confidence": confidence,
    "correct": correct,
}).to_csv(CONFIDENCE_FILE, index=False)

# ---------- 3. Score each cutoff in the readable table ----------
table = pd.DataFrame([score_cutoff(cutoff, confidence, correct) for cutoff in TABLE_CUTOFFS])
say()
say("Cutoff table on validation (a case passes when confidence >= cutoff):")
say(f"{'cutoff':>6} {'passed':>6} {'passed%':>8} {'escal.':>6} {'escal.%':>8} "
    f"{'wrong caught':>12} {'wrong passed':>12} {'pass acc':>9} {'pass macro-F1':>13}")
for row in table.itertuples():
    say(f"{row.cutoff:>6.2f} {row.passed:>6} {row.passed_share:>8.4f} {row.escalated:>6} {row.escalation_rate:>8.4f} "
        f"{row.wrong_caught:>12} {row.wrong_passed:>12} {show(row.pass_through_accuracy):>9} "
        f"{show(row.pass_through_macro_f1):>13}")
TABLE_FILE.parent.mkdir(parents=True, exist_ok=True)
table.round(4).to_csv(TABLE_FILE, index=False)

# ---------- 4. Apply the cutoff I chose ----------
no_gate = score_cutoff(0.0, confidence, correct)  # I let every issue pass to see the result with no escalation
say()
say(f"With no escalation, {no_gate['passed']}/{len(validation)} issues pass and "
    f"{no_gate['passed'] - no_gate['wrong_passed']} are correct: "
    f"pass-through accuracy {no_gate['pass_through_accuracy']:.4f}, which is already at least {TARGET:.0%}.")
say("Using that target alone would never escalate an issue, so I picked a stricter cutoff from the table.")

chosen = score_cutoff(CHOSEN_CUTOFF, confidence, correct)  # I score my chosen cutoff on the same validation issues
assert chosen["pass_through_accuracy"] is not None and chosen["pass_through_accuracy"] >= TARGET, (
    "My chosen cutoff does not reach my target accuracy")
total_wrong = chosen["wrong_caught"] + chosen["wrong_passed"]
say()
say(CHOSEN_RULE)
say(f"Locked cutoff: {CHOSEN_CUTOFF:.2f}")
say(f"Passed: {chosen['passed']}/{len(validation)} ({chosen['passed_share']:.1%}).")
say(f"Escalated: {chosen['escalated']}/{len(validation)} ({chosen['escalation_rate']:.1%}).")
say(f"Wrong predictions caught: {chosen['wrong_caught']} of {total_wrong}. "
    f"Wrong predictions that still passed: {chosen['wrong_passed']}.")
say(f"Pass-through accuracy: {chosen['pass_through_accuracy']:.4f}. "
    f"Pass-through macro-F1: {chosen['pass_through_macro_f1']:.4f}.")

# ---------- 5. Draw the chart ----------
figure, axes = plt.subplots(figsize=(9, 6))
axes.plot(table["cutoff"], table["pass_through_accuracy"], marker="o", label="Pass-through accuracy")
axes.plot(table["cutoff"], table["escalation_rate"], marker="s", label="Escalation rate")
axes.axhline(TARGET, linestyle="--", color="grey", label=f"Target {TARGET:.0%}")
axes.axvline(CHOSEN_CUTOFF, linestyle=":", color="black", label=f"My cutoff {CHOSEN_CUTOFF:.2f}")  # I mark the cutoff I chose
axes.set_xlabel("Confidence cutoff")
axes.set_ylabel("Share of validation issues")
axes.set_ylim(0, 1.02)
axes.set_title("Confidence gate on the validation issues")
axes.legend()
figure.tight_layout()
FIGURE_FILE.parent.mkdir(parents=True, exist_ok=True)
figure.savefig(FIGURE_FILE, dpi=150)
plt.close(figure)

# ---------- 6. Save the cutoff I chose ----------
validation_results = {}
for key, value in chosen.items():
    if key != "cutoff":
        validation_results[key] = round(value, 4) if isinstance(value, float) else value  # I round decimals for the file
validation_results["issues"] = len(validation)

CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
CONFIG_FILE.write_text(json.dumps({
    "classifier": CLASSIFIER_NAME,
    "cutoff": CHOSEN_CUTOFF,
    "rule": CHOSEN_RULE,
    "validation": validation_results,
}, indent=2) + "\n", encoding="utf-8")
say(f"Saved {CONFIG_FILE.as_posix()}")

say()
say(f"Saved {CONFIDENCE_FILE.as_posix()}, {TABLE_FILE.as_posix()} and {FIGURE_FILE.as_posix()}")
say("Test set not used.")
REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Saved {REPORT_FILE.as_posix()}")
