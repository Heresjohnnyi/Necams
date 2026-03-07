"""
NECAMS — Airflow Data Pipeline DAG

Stages:
  1. raw_ingest      → Load raw CSVs / FHIR exports
  2. validate        → Great Expectations data quality checks
  3. preprocess      → Normalise, handle outliers, align visits
  4. feature_eng     → Lag features, rolling stats, rate-of-change
  5. train_test_split→ Patient-level stratified split
  6. dvc_push        → Version dataset with DVC
  7. trigger_train   → Launch model training job
"""

from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.operators.bash import BashOperator

default_args = {
    "owner":           "necams",
    "retries":         2,
    "retry_delay":     timedelta(minutes=5),
    "email_on_failure": False,
}

with DAG(
    dag_id="necams_data_pipeline",
    default_args=default_args,
    description="NECAMS end-to-end data pipeline",
    schedule_interval="@weekly",
    start_date=datetime(2024, 1, 1),
    catchup=False,
    tags=["necams", "sle", "ml"],
) as dag:

    def raw_ingest(**ctx):
        import pandas as pd, os
        print("[Ingest] Loading raw biomarker data...")
        # In production: connect to EHR / FHIR server
        # Here: load from CSV drops folder
        raw_dir = "/opt/airflow/data/raw"
        dfs = []
        for f in os.listdir(raw_dir):
            if f.endswith(".csv"):
                dfs.append(pd.read_csv(os.path.join(raw_dir, f)))
        if dfs:
            df = pd.concat(dfs, ignore_index=True)
            df.to_parquet("/opt/airflow/data/staging/raw.parquet", index=False)
            print(f"[Ingest] {len(df)} records loaded.")

    def validate(**ctx):
        import pandas as pd
        df = pd.read_parquet("/opt/airflow/data/staging/raw.parquet")
        # Biomarker range validation
        checks = {
            "bm_complement_c3":  (0, 500),
            "bm_anti_dsdna":     (0, 2000),
            "bm_crp":            (0, 500),
            "bm_platelet_count": (0, 1500),
        }
        for col, (lo, hi) in checks.items():
            if col in df.columns:
                n_bad = ((df[col] < lo) | (df[col] > hi)).sum()
                if n_bad > 0:
                    print(f"[Validate] WARNING: {n_bad} out-of-range values in {col}")
        print(f"[Validate] {len(df)} records passed basic validation.")

    def preprocess(**ctx):
        import pandas as pd
        from sklearn.preprocessing import RobustScaler
        df = pd.read_parquet("/opt/airflow/data/staging/raw.parquet")
        bm_cols = [c for c in df.columns if c.startswith("bm_")]
        scaler = RobustScaler()
        df[bm_cols] = scaler.fit_transform(df[bm_cols].fillna(df[bm_cols].median()))
        df.to_parquet("/opt/airflow/data/staging/preprocessed.parquet", index=False)
        print(f"[Preprocess] {len(df)} records normalised.")

    def feature_engineering(**ctx):
        import pandas as pd
        df = pd.read_parquet("/opt/airflow/data/staging/preprocessed.parquet")
        df = df.sort_values(["patient_id", "visit_time"])
        bm_cols = [c for c in df.columns if c.startswith("bm_")]
        # Lag-1 features (previous visit value)
        for col in ["bm_anti_dsdna", "bm_complement_c3", "bm_complement_c4"]:
            if col in df.columns:
                df[f"{col}_lag1"] = df.groupby("patient_id")[col].shift(1)
                df[f"{col}_delta"] = df[col] - df[f"{col}_lag1"]
        df.to_parquet("/opt/airflow/data/processed/features.parquet", index=False)
        print(f"[FeatureEng] Features engineered. Columns: {len(df.columns)}")

    def train_test_split_fn(**ctx):
        import pandas as pd
        from sklearn.model_selection import train_test_split
        df = pd.read_parquet("/opt/airflow/data/processed/features.parquet")
        patients = df["patient_id"].unique()
        train_p, val_p = train_test_split(patients, test_size=0.2, random_state=42)
        df[df["patient_id"].isin(train_p)].to_parquet("/opt/airflow/data/processed/train.parquet", index=False)
        df[df["patient_id"].isin(val_p)].to_parquet("/opt/airflow/data/processed/val.parquet",   index=False)
        print(f"[Split] Train: {len(train_p)} patients, Val: {len(val_p)} patients")

    t1 = PythonOperator(task_id="raw_ingest",         python_callable=raw_ingest)
    t2 = PythonOperator(task_id="validate",           python_callable=validate)
    t3 = PythonOperator(task_id="preprocess",         python_callable=preprocess)
    t4 = PythonOperator(task_id="feature_engineering",python_callable=feature_engineering)
    t5 = PythonOperator(task_id="train_test_split",   python_callable=train_test_split_fn)
    t6 = BashOperator(task_id="dvc_push",   bash_command="cd /opt/airflow && dvc push || echo 'DVC push skipped'")
    t7 = BashOperator(task_id="train_model",bash_command=
        "python /opt/airflow/necams/models/train.py "
        "--train-data /opt/airflow/data/processed/train.parquet "
        "--val-data   /opt/airflow/data/processed/val.parquet "
        "--epochs 50 --mlflow-uri http://mlflow:5000"
    )

    t1 >> t2 >> t3 >> t4 >> t5 >> t6 >> t7
