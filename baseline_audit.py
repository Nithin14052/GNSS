
import pandas as pd
import numpy as np

df = pd.read_csv("gnss_features.csv")

df["Timestamp_UTC"] = pd.to_datetime(df["Timestamp_UTC"])

sat = df[df["Satellite_ID"] == "R09"].copy()
sat = sat.sort_values("Timestamp_UTC")

target = "Clock_error_ns"
launch = pd.Timestamp("2020-11-27 01:00:00")

history = sat[
    (sat["Timestamp_UTC"] > launch - pd.Timedelta(hours=24))
    & (sat["Timestamp_UTC"] <= launch)
    & (sat["data_valid"] == 1)
][target].dropna()

actual = sat[
    (sat["Timestamp_UTC"] > launch)
    & (sat["Timestamp_UTC"] <= launch + pd.Timedelta(hours=24))
    & (sat["data_valid"] == 1)
][target].dropna().to_numpy()

print("\n===== BASELINE AUDIT =====")
print("Historical observations:", len(history))
print("Actual observations:", len(actual))

if len(history) != 96 or len(actual) != 96:
    raise ValueError("Expected 96 observations in each window")

baselines = {
    "Zero": np.zeros(len(actual)),
    "Historical Mean": np.full(len(actual), history.mean()),
    "Persistence": np.full(len(actual), history.iloc[-1]),
    "Historical Median": np.full(len(actual), history.median())
}

print("\n===== BASELINE PERFORMANCE =====")

for name, prediction in baselines.items():

    rmse = np.sqrt(np.mean((actual - prediction)**2))
    mae = np.mean(np.abs(actual - prediction))

    print(f"\n{name}")
    print(f"RMSE: {rmse:.4f}")
    print(f"MAE : {mae:.4f}")

    improvement = (1 - 1.182 / rmse) * 100 if rmse > 0 else np.nan

    print(f"Transformer improvement: {improvement:.2f}%")

print("\n===== CLOCK ERROR EXTREMES =====")

valid = df[df["data_valid"] == 1]

for limit in [10, 50, 100, 500, 1000]:
    count = (valid[target].abs() > limit).sum()
    percentage = count / len(valid) * 100

    print(f"Above {limit} ns: {count} ({percentage:.3f}%)")

print("\n===== SATELLITE-WISE CLOCK ERROR =====")

print(
    valid.groupby("Satellite_ID")[target]
    .agg(["mean", "std", "min", "max"])
    .round(3)
    .sort_values("std", ascending=False)
)

print("\n===== AUDIT COMPLETED =====")
