
import pandas as pd
import numpy as np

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

results = []

print("\n===== SATELLITE AUTOCORRELATION =====")

for satellite, sat in df.groupby("Satellite_ID"):

    sat = sat.sort_values("Timestamp_UTC")
    sat = sat.set_index("Timestamp_UTC")
    sat = sat.asfreq("15min")

    sat.loc[sat["data_valid"] != 1, targets] = np.nan

    row = {"Satellite": satellite}

    for target in targets:

        correlations = [
            abs(sat[target].autocorr(lag=lag))
            for lag in [1, 2, 4, 8, 24, 48, 96]
        ]

        row[target] = np.nanmax(correlations)

    results.append(row)

result = pd.DataFrame(results)

print(result.round(4).to_string(index=False))

print("\n===== AVERAGE AUTOCORRELATION =====")

print(result[targets].mean().round(4))

print("\n===== CLOCK ERROR WITHOUT R26 =====")

valid = df[df["data_valid"] == 1]

without_r26 = valid[
    valid["Satellite_ID"] != "R26"
]

print("Original clock standard deviation:")
print(valid["Clock_error_ns"].std())

print("\nClock standard deviation without R26:")
print(without_r26["Clock_error_ns"].std())

print("\n===== R26 AUTOCORRELATION =====")

r26 = valid[valid["Satellite_ID"] == "R26"]

r26 = r26.sort_values("Timestamp_UTC")
r26 = r26.set_index("Timestamp_UTC")
r26 = r26.asfreq("15min")

for lag in [1, 2, 4, 8, 24, 48, 96]:

    corr = r26["Clock_error_ns"].autocorr(lag)

    print(f"Lag {lag * 15} min: {corr:.4f}")

result.to_csv("satellite_audit_results.csv", index=False)

print("\n===== AUDIT COMPLETED =====")
