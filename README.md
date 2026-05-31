# Customer Intelligence Portal

A small Flask app that loads the e-commerce sales dataset, runs Spark SQL aggregations, and exposes simple API endpoints for stats, top customers, and spend prediction.

## Files included
- `app.py` — Flask application using PySpark and MLlib
- `E-Commerce Customer Behavior & Sales 2020–2026.csv` — dataset file used by the app
- `requirements.txt` — Python dependencies
- `.gitignore` — ignored files for GitHub

## Setup
1. Install Python 3.10+ and Git.
2. Open a terminal in this folder.
3. Create a virtual environment and activate it:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

4. Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the app

```powershell
python app.py
```

Then open `http://localhost:5001` or call the API endpoints:
- `/api/stats`
- `/api/top-customers`
- `/api/predict`


## Notes
- The app uses the local CSV file if it exists.
- If you remove the CSV file, the app will attempt to download the dataset via `kagglehub`.
- Keep `requirements.txt` updated if you add packages.
