import requests
import math
import pandas as pd

BASE = "http://127.0.0.1:5173"

targets = [
    "Clock_error_ns",
    "Radial_error_m",
    "AlongTrack_error_m",
    "CrossTrack_error_m"
]

horizons = {
    "15min": 1,
    "30min": 2,
    "1h": 4,
    "2h": 8,
    "6h": 24,
    "12h": 48,
    "24h": 96
}

results = []

for target in targets:
    response = requests.get(
        BASE + "/api/launches",
        params={
            "satellite": "R09",
            "target": target,
            "model": "Adaptive"
        },
        timeout=60
    )
    response.raise_for_status()
    data = response.json()

    dates = data if isinstance(data, list) else data["launches"]
    launch = dates[0]

    full = None

    for horizon, n in reversed(list(horizons.items())):
        try:
            response = requests.post(
                BASE + "/api/predict",
                json={
                    "satellite": "R09",
                    "target": target,
                    "model": "Adaptive",
                    "horizon": horizon,
                    "launch": launch
                },
                timeout=120
            )
            response.raise_for_status()
            r = response.json()
            points = r["points"]

            assert len(points) == n, "Wrong forecast length"
            assert len(r["history"]) == 672, "Wrong history length"

            times = pd.to_datetime(
                [p["Timestamp_UTC"] for p in points],
                utc=True
            )

            start = pd.to_datetime(launch, utc=True)
            expected = pd.date_range(
                start + pd.Timedelta(minutes=15),
                periods=n,
                freq="15min"
            )

            assert times.equals(expected), "Timestamp mismatch"

            for p in points:
                keys = [
                    "Prediction",
                    "Lower90", "Upper90",
                    "Lower95", "Upper95"
                ]

                assert all(
                    math.isfinite(p[k]) for k in keys
                ), "Non-finite forecast"

                assert (
                    p["Lower95"] <= p["Lower90"]
                    <= p["Prediction"]
                    <= p["Upper90"] <= p["Upper95"]
                ), "Invalid interval nesting"

            if full is None:
                assert n == 96
                full = points
            else:
                for a, b in zip(points, full[:n]):
                    for k in keys:
                        assert math.isclose(
                            a[k], b[k],
                            rel_tol=1e-7,
                            abs_tol=1e-7
                        ), "Horizon consistency failure"

            errors = [
                p["Prediction"] - p["Actual"]
                for p in points
                if p.get("Actual") is not None
            ]

            assert r["matched"] == len(errors)

            if errors:
                rmse = math.sqrt(
                    sum(e*e for e in errors)/len(errors)
                )
                mae = sum(abs(e) for e in errors)/len(errors)

                assert math.isclose(
                    rmse, r["rmse"], abs_tol=1e-6
                )
                assert math.isclose(
                    mae, r["mae"], abs_tol=1e-6
                )

            status = "PASS"
            detail = ""

        except Exception as e:
            status = "FAIL"
            detail = str(e)

        results.append({
            "Target": target,
            "Horizon": horizon,
            "ExpectedPoints": n,
            "Status": status,
            "Detail": detail
        })

        print(f"{target:22} {horizon:6} {status} {detail}")

df = pd.DataFrame(results)
df.to_csv("final_e2e_results.csv", index=False)

passed = int((df["Status"] == "PASS").sum())

print("\n" + "="*50)
print(f"PASSED: {passed}/{len(df)}")
print(f"FAILED: {len(df)-passed}")
print("Saved: final_e2e_results.csv")
print("="*50)
