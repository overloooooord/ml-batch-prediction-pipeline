"""Batch Prediction Script: reads input_data, runs ML model, writes predictions."""
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "batch_pipeline.db"
DEFAULT_MODEL = ROOT / "model.joblib"


def run_batch_prediction(db_path: Path = DEFAULT_DB, model_path: Path = DEFAULT_MODEL) -> dict:
    """Score all unscored input_data rows and persist timestamped predictions."""
    artifact = joblib.load(model_path)
    model = artifact["model"]
    features = artifact["feature_names"]

    with sqlite3.connect(db_path) as conn:
        query = f"""
            SELECT i.id, {', '.join('i.' + col for col in features)}
            FROM input_data i
            LEFT JOIN predictions p ON p.input_id = i.id
            WHERE p.input_id IS NULL
            ORDER BY i.id ASC
        """
        pending_df = pd.read_sql_query(query, conn)
        if pending_df.empty:
            print("No new unscored rows in input_data.")
            return {"processed": 0, "rows": []}

        X = pending_df[features]
        preds = model.predict(X)
        probs = model.predict_proba(X)[:, 1]
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        inserted_rows = []
        for input_id, pred, prob in zip(pending_df["id"], preds, probs):
            prob_val = round(float(prob), 4)
            tier = "HIGH" if prob_val >= 0.7 else ("MEDIUM" if prob_val >= 0.35 else "LOW")
            inserted_rows.append((int(input_id), int(pred), prob_val, tier, now_iso))

        conn.executemany(
            """
            INSERT INTO predictions (input_id, prediction, fraud_probability, risk_tier, prediction_timestamp)
            VALUES (?, ?, ?, ?, ?)
            """,
            inserted_rows,
        )
        conn.commit()

    print(f"[{now_iso}] Batch scoring complete: {len(inserted_rows)} predictions written.")
    return {"processed": len(inserted_rows), "timestamp": now_iso, "rows": inserted_rows}


if __name__ == "__main__":
    run_batch_prediction()
