"""Fine-tune DistilBERT to route Kubernetes bug reports to one of 5 teams.
Trains on train, scores on validation after each epoch, keeps the best epoch.
The test set is not used. Prints and saves only counts, scores and team names, never issue text."""

import os
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"  # no download bars in the log
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_NAME = "distilbert-base-uncased"
MODEL_DIR = Path("models/distilbert")  # models/ stays local (.gitignore)
METRICS_FILE = Path("reports/distilbert_metrics.csv")
MAX_LENGTH = 256   # read at most 256 tokens per issue to keep CPU training near an hour
EPOCHS = 3
BATCH_SIZE = 8
LEARNING_RATE = 5e-5  # a standard learning rate for fine-tuning BERT-style models
WEIGHT_DECAY = 0.01   # keeps weights from growing too large
SEED = 42

torch.manual_seed(SEED)
start_time = time.time()

# ---------- 1. Train and validation data ----------
splits = pd.read_csv("data/splits/issue_splits.csv")
splits = splits[splits["split"].isin(["train", "validation"])]  # leave the test set out
issues = pd.read_json("data/processed/issues_clean.jsonl", lines=True)
issues = splits.merge(issues[["issue_number", "text"]], on="issue_number", how="inner")  # attach each cleaned text to its split
assert len(issues) == len(splits), "Some train or validation issues have no cleaned text"
train = issues[issues["split"] == "train"]
validation = issues[issues["split"] == "validation"]
print(f"Train: {len(train)} issues, validation: {len(validation)} issues. Test set not used.")

teams = sorted(issues["team"].unique())  # fixed order: team number 0, 1, 2, 3, 4
team_to_id = {team: i for i, team in enumerate(teams)}
print("Teams:", ", ".join(f"{i} = {team}" for team, i in team_to_id.items()))

# ---------- 2. Text -> token numbers ----------
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def make_loader(frame, shuffle):
    """Cut each text into word pieces, keep at most MAX_LENGTH, and pad the rest."""
    encoded = tokenizer(frame["text"].tolist(), truncation=True, max_length=MAX_LENGTH,
                        padding="max_length", return_tensors="pt")
    labels = torch.tensor([team_to_id[team] for team in frame["team"]])
    data = TensorDataset(encoded["input_ids"], encoded["attention_mask"], labels)
    generator = torch.Generator().manual_seed(SEED)  # same shuffle every run
    return DataLoader(data, batch_size=BATCH_SIZE, shuffle=shuffle, generator=generator)

train_loader = make_loader(train, shuffle=True)
validation_loader = make_loader(validation, shuffle=False)

# ---------- 3. Model and loss ----------
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=len(teams),
    id2label=dict(enumerate(teams)), label2id=team_to_id,  # store team names inside the model
)
# Smaller teams get a bigger weight, so every team matters equally in the loss
team_counts = train["team"].value_counts()
weights = [len(train) / (len(teams) * team_counts[team]) for team in teams]  # fewer issues -> bigger weight
loss_function = torch.nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float))
print("Class weights:", ", ".join(f"{team} {w:.2f}" for team, w in zip(teams, weights)))
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)


def predict_validation():
    """Return the predicted team number for every validation issue."""
    model.eval()  # turn off training-only behaviour
    predictions = []
    with torch.no_grad():  # no learning here, so skip gradient bookkeeping
        for ids, mask, labels in validation_loader:
            logits = model(input_ids=ids, attention_mask=mask).logits  # one score per team
            predictions += logits.argmax(dim=1).tolist()
            # By hand: argmax picks the team with the highest score
    return predictions


# ---------- 4. Train, one epoch at a time ----------
rows = []
best_macro_f1 = -1  # lower than any possible score, so the first epoch is always kept

for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0
    for step, (ids, mask, labels) in enumerate(train_loader, start=1):
        optimizer.zero_grad()                                # clear gradients from the previous step
        logits = model(input_ids=ids, attention_mask=mask).logits
        loss = loss_function(logits, labels)                 # how wrong the scores are
        loss.backward()                                      # work out how to change each weight
        optimizer.step()                                     # change the weights a little
        total_loss += loss.item()
        if step % 20 == 0 or step == len(train_loader):
            minutes = (time.time() - start_time) / 60
            print(f"Epoch {epoch}, step {step}/{len(train_loader)}, loss {total_loss / step:.4f}, {minutes:.1f} min")

    predictions = predict_validation()
    actual = [team_to_id[team] for team in validation["team"]]
    accuracy = accuracy_score(actual, predictions)
    macro_f1 = f1_score(actual, predictions, average="macro", zero_division=0)
    rows.append({"epoch": epoch, "train_loss": total_loss / len(train_loader),
                 "validation_accuracy": accuracy, "validation_macro_f1": macro_f1})
    print(f"Epoch {epoch}: train loss {total_loss / len(train_loader):.4f}, "
          f"validation accuracy {accuracy:.4f}, validation macro-F1 {macro_f1:.4f}")

    if macro_f1 > best_macro_f1:  # keep this epoch if it is the best so far
        best_macro_f1 = macro_f1
        best_epoch = epoch
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(MODEL_DIR)
        tokenizer.save_pretrained(MODEL_DIR)
        best_predictions = predictions
        print(f"Saved epoch {epoch} to {MODEL_DIR}")

# ---------- 5. Results and reload check ----------
metrics = pd.DataFrame(rows).round(4)
metrics["kept"] = metrics["epoch"] == best_epoch
print("\nResults per epoch:")
print(metrics.to_string(index=False))
metrics.to_csv(METRICS_FILE, index=False)
print(f"Best epoch: {best_epoch}, validation macro-F1 {best_macro_f1:.4f}")
print(f"Saved {METRICS_FILE}")

saved_model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
saved_tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = saved_model
tokenizer = saved_tokenizer
validation_loader = make_loader(validation, shuffle=False)  # rebuild with the saved tokenizer
reloaded_predictions = predict_validation()
same = reloaded_predictions == best_predictions
print(f"Reloaded model gives identical validation predictions: {same}")
assert same, "Reloaded model predictions differ"
print(f"Total time: {(time.time() - start_time) / 60:.1f} min")
