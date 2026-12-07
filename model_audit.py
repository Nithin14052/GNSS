
import pandas as pd
import numpy as np

df = pd.read_csv("gnss_features.csv")

df["Timestamp_UTC"] = pd.to_datetime(df["Timestamp_UTC"])

df = df.sort_values(["Satellite_ID", "Timestamp_UTC"])

targets = [
    "Radial_error_m",
    "AlongTrack_error_m",
    "CrossTrack_error_m",
    "Clock_error_ns"
]

print("\n===== DATASET OVERVIEW =====")
print("Total records:", len(df))
print("Total satellites:", df["Satellite_ID"].nunique())
print("Start date:", df["Timestamp_UTC"].min())
print("End date:", df["Timestamp_UTC"].max())

print("\n===== MISSING VALUES =====")
print(df[targets].isnull().sum())

print("\n===== INVALID OBSERVATIONS =====")
print(df["data_valid"].value_counts())

print("\n===== STATISTICAL SUMMARY =====")
print(df[targets].describe().round(4))

sat = df[df["Satellite_ID"] == "I1A"].copy()

sat = sat.set_index("Timestamp_UTC").asfreq("15min")

sat.loc[sat["data_valid"] != 1, targets] = np.nan

print("\n===== AUTOCORRELATION: I1A =====")

for col in targets:
    print("\nError component:", col)

    for lag in [1, 2, 4, 8, 24, 48, 96]:
        correlation = sat[col].autocorr(lag=lag)

        print(
            f"Lag {lag * 15:4} minutes: "
            f"{correlation:.4f}"
        )

print("\n===== AUDIT COMPLETED =====")
