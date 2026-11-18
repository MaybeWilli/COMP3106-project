from pathlib import Path
from statistics import mean, pstdev

import torch
from openpyxl import load_workbook
from torch import nn


EPOCHS = 200
HIDDEN_SIZE = 8
LEARNING_RATE = 0.01

#load training data
workbook_path = Path(__file__).with_name("election_model_results.xlsx")
workbook = load_workbook(workbook_path, read_only=True, data_only=True)
worksheet_rows = workbook["data"].values
headers = next(worksheet_rows)
rows = [dict(zip(headers, row)) for row in worksheet_rows if row[0] is not None]
workbook.close()

training = [
    row for row in rows
    if row["split"] == "train" and row["year"] < 2026
    and row["target_d"] in (0, 1)
]
holdout = sorted(
    (row for row in rows if row["split"] == "holdout" and row["year"] == 2026),
    key=lambda row: row["state"],
)

columns = {
    name: [float(row[name]) for row in training] for name in ("year", "inflation_yoy", "gas_usd_per_gallon")
}

#find mean and standard deviations
encoder = {
    "means": {name: mean(values) for name, values in columns.items()},
    "scales": {name: pstdev(values) or 1.0 for name, values in columns.items()},
    "categories": {
        name: sorted({row[name] for row in training}) for name in ("state", "election_type", "incumbent_party")
    },
}

#create feature vector
features = []
for row in training + holdout:
    numeric = [
        (float(row[name]) - encoder["means"][name]) / encoder["scales"][name]
        for name in ("year", "inflation_yoy", "gas_usd_per_gallon")
    ]
    one_hot = [
        float(row[name] == category)
        for name in ("state", "election_type", "incumbent_party")
        for category in encoder["categories"][name]
    ]
    features.append(numeric + one_hot)

feature_tensor = torch.tensor(features, dtype=torch.float32)
training_features = feature_tensor[:len(training)]
holdout_features = feature_tensor[len(training):]
training_targets = torch.tensor(
    [row["target_d"] for row in training], dtype=torch.float32
)

torch.set_num_threads(1)
model = nn.Sequential(
    nn.Linear(training_features.shape[1], HIDDEN_SIZE),
    nn.ReLU(),
    nn.Linear(HIDDEN_SIZE, 1),
)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
loss_fn = nn.BCEWithLogitsLoss()
for _ in range(EPOCHS):
    optimizer.zero_grad()
    logits = model(training_features).squeeze(1)
    loss = loss_fn(logits, training_targets)
    loss.backward()
    optimizer.step()

model.eval()
with torch.inference_mode():
    logits = model(holdout_features).squeeze(1)
    predictions = (logits >= 0).to(torch.int64).tolist()

print(f"Final model trained on {len(training)} rows.")
pairs = [
    (row["target_d"], prediction)
    for row, prediction in zip(holdout, predictions, strict=True)
    if row["target_d"] in (0, 1)
]
scores = []
for party in (0, 1):
    true_positives = sum(actual == predicted == party for actual, predicted in pairs)
    false_positives = sum(actual != party and predicted == party for actual, predicted in pairs)
    false_negatives = sum(actual == party and predicted != party for actual, predicted in pairs)
    denominator = 2 * true_positives + false_positives + false_negatives
    scores.append(2 * true_positives / denominator if denominator else 0.0)
print(
    f"2026 provisional holdout ({len(pairs)}/{len(holdout)} labeled): "
    f"R F1={scores[0]:.3f}, D F1={scores[1]:.3f}, macro F1={mean(scores):.3f}"
)

checkpoint_path = Path("election_model.pt")
torch.save({"weights": model.state_dict(), "encoder": encoder}, checkpoint_path)
print(f"Saved {checkpoint_path}")
