from pathlib import Path

import torch
from torch import nn

#load model
checkpoint_path = Path(__file__).with_name("election_model.pt")
checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
encoder = checkpoint["encoder"]
weights = checkpoint["weights"]

hidden_size, input_size = weights["0.weight"].shape
model = nn.Sequential(
    nn.Linear(input_size, hidden_size),
    nn.ReLU(),
    nn.Linear(hidden_size, 1),
)
model.load_state_dict(weights)
model.eval()

while True:
    print("Welcome to election predictor! Please enter a year (or enter q to quit): ")
    year = input()
    if (year == "q"):
        break;
    state = input("Please enter the state code: ")
    election_type = input("Please enter the election type (either 'U.S House' or 'Presidential'): ")
    inflation = input("Please enter the inflation yoy as a decimal: ")
    gas = input("Please enter the current gas price in USD per gallons: ")
    incumbent_party = input("Please enter the current incumbent party ('R' or 'D'): ")

    numeric = []
    numeric.append((float(year) - encoder["means"]["year"]) / encoder["scales"]["year"])
    numeric.append((float(inflation) - encoder["means"]["inflation_yoy"]) / encoder["scales"]["inflation_yoy"])
    numeric.append((float(gas) - encoder["means"]["gas_usd_per_gallon"]) / encoder["scales"]["gas_usd_per_gallon"])

    inputs = (
        (state, encoder["categories"]["state"]),
        (election_type, encoder["categories"]["election_type"]),
        (incumbent_party, encoder["categories"]["incumbent_party"]),
    )

    one_hot = [
        float(value == category)
        for value, categories in inputs
        for category in categories
    ]
    features = torch.tensor([numeric + one_hot], dtype=torch.float32)

    with torch.inference_mode():
        score = model(features).sigmoid().item()

    if score >= 0.5:
        print(f"Prediction for {state} in {year}: Democratic")
    else:
        print(f"Prediction for {state} in {year}: Republican")
    print(f"Democratic model score: {score:.1%}")
