
"""Step 6: Patch Transformer for all targets.
Reads 7 days of history as 84 patches of 2 hours each.
Predicts the next 24 hours.
"""

print("Starting Transformer V2: loading libraries...", flush=True)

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

    print(f"Loading dataset for {TARGET}...", flush=True)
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
            print(f"Processing {split}: {sid}", flush=True)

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

                # Check data validity
                window = slice(i - SEQ + 1, i + HOR + 1)

                if not np.all(valid[window] == 1):
                    continue

                window_ts = ts.iloc[window]

                if not window_ts.diff().iloc[1:].eq(
                    pd.Timedelta(minutes=15)
                    ).all():
                    continue

                if not np.isfinite(f[window]).all():
                    continue

                # Seven days of historical input
                X.append(f[i - SEQ + 1:i + 1])

                # Next 24 hours of target values
                Y.append(f[i + 1:i + 1 + HOR, 0])

        if not X:
            raise ValueError(
                f"No valid samples for {TARGET}, split={split}"
            )

        return (
            torch.from_numpy(np.stack(X)),
            torch.from_numpy(np.stack(Y))
        )

    t0 = time.time()

    print('Preparing training windows...', flush=True)
    Xtr, Ytr = build('train')
    print('Preparing validation windows...', flush=True)
    Xva, Yva = build('val')

    print(f"\n===== {TARGET} =====")
    print("Training input:", Xtr.shape)
    print("Training target:", Ytr.shape)
    print("Validation input:", Xva.shape)
    print("Validation target:", Yva.shape)

    model = PatchTransformer(len(FEATURES))

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=1e-4
    )

    lossf = nn.MSELoss()

    best, wait = np.inf, 0

    for epoch in range(1, EPOCHS + 1):
        print(f"Starting epoch {epoch}/{EPOCHS}", flush=True)
        epoch_start = time.time()
        model.train()
        perm = torch.randperm(len(Xtr))
        total = 0.0
        for b in range(0, len(Xtr), BATCH):
            idx = perm[b:b + BATCH]
            opt.zero_grad()
            loss = lossf(model(Xtr[idx]), Ytr[idx])
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
            if b == 0 or (b // BATCH + 1) % 100 == 0 or b + BATCH >= len(Xtr):
                print(f"Epoch {epoch} | Samples {min(b+BATCH,len(Xtr))}/{len(Xtr)} | {time.time()-epoch_start:.1f}s", flush=True)
        model.eval()
        val_total = 0.0
        with torch.inference_mode():
            for b in range(0, len(Xva), BATCH):
                x, y = Xva[b:b+BATCH], Yva[b:b+BATCH]
                val_total += lossf(model(x), y).item() * len(x)
        vl = val_total / len(Xva)
        if not np.isfinite(vl):
            raise RuntimeError("Non-finite validation loss")
        print(f"Epoch {epoch:02d} | Training loss: {total/len(Xtr):.6f} | Validation loss: {vl:.6f} | {time.time()-epoch_start:.1f}s", flush=True)

        if vl < best - 1e-4:

            best, wait = vl, 0

            torch.save(model.state_dict(), path)

        else:

            wait += 1

            if wait >= 4:
                break

    print(
        f"[{TARGET}] Transformer: "
        f"stopped epoch {epoch}, "
        f"best validation loss {best:.4f} "
        f"({time.time() - t0:.0f}s)",
        flush=True
    )


if __name__ == "__main__":
    todo = [arg for arg in sys.argv[1:] if arg != "--trial"] or ["Clock_error_ns"]
    for t in todo:
        if t not in TARGETS:
            raise ValueError(f"Unknown target: {t}")
        run(t)
