# ChurnAI | Customer Retention Intelligence
Project 02: binary classification on IBM Telco Customer Churn. This package trains locally; no fabricated metrics or pre-trained model included.

## Windows quick start
Extract, open this folder in VS Code, then run `powershell -ExecutionPolicy Bypass -File .\run_all.ps1`. The script uses your existing Python 3.12 installation, installs dependencies, downloads data, runs EDA, trains, logs MLflow, tests and launches Streamlit. Internet is required. If download fails, obtain IBM Telco Customer Churn CSV (21-column version) and save as `data/raw/churn.csv`. Source: https://github.com/IBM/telco-customer-churn-on-icp4d ; check dataset redistribution terms before publishing.

## Individual commands (after installing requirements)
```
.\.venv\Scripts\python.exe -m src.eda
.\.venv\Scripts\python.exe -m src.train --mlflow
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```
In a separate terminal: `.\.venv\Scripts\python.exe -m mlflow ui --backend-store-uri ./mlruns --port 5000` (open http://localhost:5000). Jupyter: `.\.venv\Scripts\python.exe -m jupyterlab`.

## Method
Stratified 80/20 split, training-only five-fold CV by ROC-AUC, preprocessing inside pipelines, five candidates including weighted logistic regression. Held-out metrics, confusion matrix, ROC and PR curves, global permutation importance. No SHAP or SMOTE implementation; no causal claims or temporal validation. Fixed 0.5 threshold. Review fairness, calibration and business costs before real deployment.

## Deployment
After training, commit source, reports, model and permitted data. Do not commit .venv or secrets. Streamlit Cloud: main branch, app.py, Python 3.12. Use the same package versions used to train the joblib model (record `pip freeze` for reproducibility; avoid Windows-only dependencies on Linux). Cloud deployment is not tested here. Only load trusted joblib files.

## Power BI
See powerbi/README.md. Exports are generated during training.
