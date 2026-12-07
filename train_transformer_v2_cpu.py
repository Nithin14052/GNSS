
"""Step 6: Patch Transformer for all targets.
Reads 7 days of history as 84 patches of 2 hours each.
Predicts the next 24 hours.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import json
import time
import os
import sys

torch.manual_seed(42)
np.random.seed(42)
torch.set_num_threads(4)
BATCH = 16
EPOCHS = 2 if "--trial" in sys.argv else 20
TRIAL = "--trial" in sys.argv

TARGETS = [
    'Radial_error_m',
    'AlongTrack_error_m',
    'CrossTrack_error_m',
    'Clock_error_ns'
]

HINTS = [
    'upload_age',
    'tod_sin',
    'tod_cos',
    'halfday_sin',
    'halfday_cos',
    'orbit_sin',
    'orbit_cos',
    'is_MEO',
    'is_GEO'
]

SEQ, HOR, STRIDE = 672, 96, 12
PATCH = 8

TRAIN_END = pd.Timestamp('2020-11-12')
VAL_END = pd.Timestamp('2020-11-26')


class PatchTransformer(nn.Module):

    def __init__(self, nfeat, d=64, nhead=4, nlayers=2):
        super().__init__()

        self.ntok = SEQ // PATCH

        self.embed = nn.Linear(PATCH * nfeat, d)

        self.pos = nn.Parameter(
            torch.randn(1, self.ntok, d) * 0.02
        )

        enc = nn.TransformerEncoderLayer(
            d,
            nhead,
            dim_feedforward=128,
            batch_first=True,
            dropout=0.1
        )

        self.tr = nn.TransformerEncoder(enc, nlayers)

        self.head = nn.Sequential(
            nn.Linear(d * self.ntok, 256),
            nn.ReLU(),
            nn.Linear(256, HOR)
        )

    def forward(self, x):

        # Input shape: (B, 672, 10)
        B = x.shape[0]

        # Divide into 84 patches
        x = x.reshape(B, self.ntok, -1)

        # Patch embedding + positional encoding
        x = self.embed(x) + self.pos

        # Transformer attention
        x = self.tr(x)

        # Predict next 96 time steps
        return self.head(x.reshape(B, -1))


def run(TARGET):

    FEATURES = [TARGET] + HINTS

    path = f'Transformer_V2_{TARGET}{"_trial" if TRIAL else ""}.pt'

    if os.path.exists(path):
        print(f"[{TARGET}] already trained", flush=True)
        return

    cols = [
        'Satellite_ID',
        'Timestamp_UTC',
        'data_valid',
        'history_valid'
    ] + FEATURES

    df = pd.read_csv(
        'gnss_features.csv',
        usecols=cols,
        parse_dates=['Timestamp_UTC']
    )

    df = df.sort_values(
        ['Satellite_ID', 'Timestamp_UTC']
    )

    with open(f'scaler_{TARGET}.json') as file:
        scalers = json.load(file)

    def build(split):

        X, Y = [], []

        for sid, g in df.groupby('Satellite_ID'):

            g = g.reset_index(drop=True)

            mu, sd = scalers[sid]

            f = g[FEATURES].to_numpy(dtype=np.float32)

            f[:, 0] = (f[:, 0] - mu) / sd

            valid = g['data_valid'].to_numpy()
            ts = g['Timestamp_UTC']

            for i in range(SEQ - 1, len(g) - HOR, STRIDE):

                forecast_start = ts.iloc[i + 1]
                forecast_end = ts.iloc[i + HOR]

                # Training split
                if split == 'train':
                    if forecast_end >= TRAIN_END:
                        continue

                # Validation split
                if split == 'val':
                    if not (
                        TRAIN_END <= forecast_start
                        and forecast_end < VAL_END
                    ):
                        continue
