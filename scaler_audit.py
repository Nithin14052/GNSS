
import pandas as pd
import numpy as np
import json

TRAIN_END = pd.Timestamp("2020-11-12")

df = pd.read_csv("gnss_features.csv")

df["Timestamp_UTC"] = pd.to_datetime(
    df["Timestamp_UTC"]
)

targets = [
    "Radial_error_m",
    "AlongTrack_error_m",
    "CrossTrack_error_m",
    "Clock_error_ns"
]

print("\n===== SCALER AUDIT =====")

for target in targets:

    print(f"\n===== {target} =====")

    with open(f"scaler_{target}.json") as file:
        saved = json.load(file)

    matches = 0
    mismatches = 0
    skipped = 0

    for satellite, g in df.groupby("Satellite_ID"):

        train = g[
            (g["Timestamp_UTC"] < TRAIN_END)
            & (g["data_valid"] == 1)
        ][target].dropna()

        if len(train) < 2 or satellite not in saved:
            skipped += 1
            continue

        expected_mean = train.mean()
        expected_std = train.std(ddof=1)

        saved_mean, saved_std = saved[satellite]

        mean_match = np.isclose(
            saved_mean,
            expected_mean,
            rtol=1e-4,
            atol=1e-6
        )

        std_match = np.isclose(
            saved_std,
            expected_std,
            rtol=1e-4,
            atol=1e-6
        )

        if mean_match and std_match:
            matches += 1

        else:
            mismatches += 1

            print(f"\nSatellite: {satellite}")
            print(f"Saved mean: {saved_mean:.6f}")
            print(f"Training mean: {expected_mean:.6f}")
            print(f"Saved std: {saved_std:.6f}")
            print(f"Training std: {expected_std:.6f}")

    print("\nMatching scalers:", matches)
    print("Mismatching scalers:", mismatches)
    print("Skipped satellites:", skipped)

print("\n===== AUDIT COMPLETED =====")
