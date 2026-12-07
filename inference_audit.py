
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import json

from web_predictor import forecast, load_data

torch.set_num_threads(1)

TARGET = "Clock_error_ns"
SATELLITE = "R09"
LAUNCH = pd.Timestamp("2020-11-27 01:00:00")

SEQ = 96
HOR = 96
PATCH = 8

HINTS = [
    "upload_age",
    "tod_sin",
    "tod_cos",
    "halfday_sin",
    "halfday_cos",
    "orbit_sin",
    "orbit_cos",
    "is_MEO",
    "is_GEO"
]

FEATURES = [TARGET] + HINTS


# Original Transformer architecture

class PatchTransformer(nn.Module):

    def __init__(self, nfeat):
        super().__init__()

        self.ntok = SEQ // PATCH

        self.embed = nn.Linear(PATCH * nfeat, 64)

        self.pos = nn.Parameter(
            torch.randn(1, self.ntok, 64) * 0.02
        )

        enc = nn.TransformerEncoderLayer(
            64,
            4,
            dim_feedforward=128,
            batch_first=True,
            dropout=0.1
        )

        self.tr = nn.TransformerEncoder(enc, 2)

        self.head = nn.Sequential(
            nn.Linear(64 * self.ntok, 256),
            nn.ReLU(),
            nn.Linear(256, HOR)
        )

    def forward(self, x):

        B = x.shape[0]

        x = x.reshape(B, self.ntok, -1)
        x = self.embed(x) + self.pos
        x = self.tr(x)

        return self.head(x.reshape(B, -1))


print("\n===== INFERENCE AUDIT =====")

df = load_data()

g = df[df["Satellite_ID"] == SATELLITE]
g = g.reset_index(drop=True)

matches = g.index[g["Timestamp_UTC"] == LAUNCH]

if len(matches) != 1:
    raise ValueError("Launch time not uniquely found")

i = matches[0]

# Load original scaler

with open(f"scaler_{TARGET}.json") as file:
    scalers = json.load(file)

mu, sd = scalers[SATELLITE]

print("Satellite:", SATELLITE)
print("Launch:", LAUNCH)
print("Scaler mean:", mu)
print("Scaler std:", sd)

# Prepare original input

history = g.iloc[i-95:i+1]

assert len(history) == 96

f = history[FEATURES].to_numpy(
    dtype=np.float32,
    copy=True
)

f[:, 0] = (f[:, 0] - mu) / sd

x = torch.from_numpy(f[None])

print("Input shape:", x.shape)

# Load original trained Transformer

model = PatchTransformer(len(FEATURES))

model.load_state_dict(
    torch.load(
        f"Transformer_{TARGET}.pt",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

with torch.no_grad():
    original = model(x)[0].numpy() * sd + mu

# Run website inference

website = forecast(
    g,
    i,
    TARGET,
    "Transformer",
    96
)

web_predictions = website["Prediction"].to_numpy()

actual = website["Actual"].to_numpy()

assert np.isfinite(actual).all()

# Compare predictions

difference = np.abs(original - web_predictions)

print("\n===== PREDICTION COMPARISON =====")

print("Original predictions:", len(original))
print("Website predictions:", len(web_predictions))

print("Maximum difference:", difference.max())
print("Average difference:", difference.mean())

print("\n===== ORIGINAL MODEL =====")

print("RMSE:", np.sqrt(np.mean((actual-original)**2)))
print("MAE:", np.mean(np.abs(actual-original)))

print("\n===== WEBSITE MODEL =====")

print("RMSE:", np.sqrt(np.mean((actual-web_predictions)**2)))
print("MAE:", np.mean(np.abs(actual-web_predictions)))

print("\n===== FINAL RESULT =====")

if np.allclose(original, web_predictions, atol=1e-5):
    print("PASS: Original and website predictions match.")
else:
    print("FAIL: Prediction mismatch detected.")

print("\n===== AUDIT COMPLETED =====")
