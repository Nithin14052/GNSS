# GNSS Intelligence — local React + FastAPI application

## Windows setup
1. Extract the complete ZIP. Open the GNSS_Project folder in VS Code.
2. Install Python 3.10 or 3.11 and Node.js 22 LTS if not already installed.
3. Open a PowerShell terminal in GNSS_Project. Run:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements_web.txt
.\.venv\Scripts\python.exe -m uvicorn web_api:app --host 127.0.0.1 --port 8000
```

If using Python 3.11, replace `-3.10` with `-3.11`. If using Miniconda, use an environment with Python 3.10/3.11 and run `python -m pip install -r requirements_web.txt` and `python -m uvicorn web_api:app --host 127.0.0.1 --port 8000` instead.

4. Keep the backend terminal running. Open a second terminal in GNSS_Project:

```powershell
cd web
npm install
npm run dev
```

5. Open http://localhost:5173 in your browser. API documentation: http://127.0.0.1:8000/docs. Keep both terminals running. Stop each with Ctrl+C.

## Usage
Open Prediction, select a satellite, target, model, horizon and valid UTC launch. Click Generate prediction. Download the forecast CSV if desired. Historical launches are restricted to the original test period starting 2020-11-26. The preceding 96 observations are used for inference. Actuals are compared only where available. The original evaluation tables are displayed separately from individual forecast metrics. GP uses the stored kernel parameters and fits the selected history window; GAN uses a fixed seed and 30 draws. GP/GAN bands are uncalibrated, not guaranteed 95% intervals. No live data or retraining is included.

## Files
- web_api.py: API and input validation
- web_predictor.py: model architectures and inference
- web/: React UI and Vite proxy
- requirements_web.txt: Python dependencies
- Original project files: unchanged

## Verification and limitations
Backend smoke test passed for all 20 model/target combinations on satellite I1A, with 96 forecast points each. Frontend dependency installation and browser testing were not performed in the build environment. Internet is needed for first-time package installation. No authentication is included; keep this application local. The source-only ZIP can be extracted into the original GNSS_Project folder instead of downloading the full archive.

## Troubleshooting
- `py` not found: install Python or use your existing conda environment.
- `npm` not recognized: install Node.js and restart VS Code.
- PowerShell blocks npm.ps1: use `npm.cmd install` and `npm.cmd run dev`.
- API connection error: verify the backend is running on port 8000; reload the browser. First dataset load may take several seconds.
- Missing data or weights: ensure original files remain beside web_api.py.
- Port in use: stop the other process on port 8000 or 5173 before restarting.
