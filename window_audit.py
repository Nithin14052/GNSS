
import pandas as pd
import numpy as np

SEQ = 672
HOR = 96
STRIDE = 12

TRAIN_END = pd.Timestamp("2020-11-12")
VAL_END = pd.Timestamp("2020-11-26")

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

hints = [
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

results = []

print("\n===== SEVEN-DAY WINDOW AUDIT =====")

for satellite, g in df.groupby("Satellite_ID"):

    g = g.sort_values("Timestamp_UTC")
    g = g.reset_index(drop=True)

    ts = g["Timestamp_UTC"]

    valid = g["data_valid"].eq(1).to_numpy()

    finite = np.isfinite(
        g[targets + hints].to_numpy(dtype=float)
    ).all(axis=1)

    train = 0
    val = 0
    test = 0
    rejected = 0

    for i in range(SEQ - 1, len(g) - HOR, STRIDE):

        start = i - SEQ + 1
        end = i + HOR + 1

        if not valid[start:end].all():
            rejected += 1
            continue

        if not finite[start:end].all():
            rejected += 1
            continue

        timestamps = ts.iloc[start:end]

        if not timestamps.diff().iloc[1:].eq(
            pd.Timedelta(minutes=15)
        ).all():
            rejected += 1
            continue

        forecast_start = ts.iloc[i + 1]
        forecast_end = ts.iloc[i + HOR]

        if forecast_end < TRAIN_END:
            train += 1

        elif (
            forecast_start >= TRAIN_END
            and forecast_end < VAL_END
        ):
            val += 1

        elif forecast_start >= VAL_END:
            test += 1

        else:
            rejected += 1

    results.append({
        "Satellite": satellite,
        "Train": train,
        "Validation": val,
        "Test": test,
        "Rejected": rejected
    })

result = pd.DataFrame(results)

print(result.to_string(index=False))

print("\n===== TOTAL AVAILABLE WINDOWS =====")

print(result[
    ["Train", "Validation", "Test", "Rejected"]
].sum())

print("\n===== SATELLITES WITHOUT TRAINING DATA =====")

print(result.loc[
    result["Train"] == 0, "Satellite"
].tolist())

print("\n===== SATELLITES WITHOUT TEST DATA =====")

print(result.loc[
    result["Test"] == 0, "Satellite"
].tolist())

print("\n===== TRAINING INPUT MEMORY ESTIMATE =====")

n = result["Train"].sum()

memory = n * SEQ * 10 * 4 / (1024 ** 2)

print(f"Input tensor memory: {memory:.2f} MB")

result.to_csv("window_audit_results.csv", index=False)

print("\n===== AUDIT COMPLETED =====")
