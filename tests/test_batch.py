"""Automated integration tests for Practical Task 7 Batch Prediction Pipeline (real PaySim data)."""
import sqlite3
from pathlib import Path
from batch_predict import run_batch_prediction
from init_db import init_database
from train import train_model


def test_end_to_end_batch_pipeline(tmp_path: Path):
    db_file = tmp_path / "test_batch.db"
    model_file = train_model(tmp_path)
    init_database(db_file, seed_samples=True)

    # First batch run scores all 10 seeded real PaySim rows (5 fraud + 5 legit)
    res1 = run_batch_prediction(db_file, model_file)
    assert res1["processed"] == 10

    # Second immediate run should be idempotent (0 unscored rows left)
    res2 = run_batch_prediction(db_file, model_file)
    assert res2["processed"] == 0

    with sqlite3.connect(db_file) as conn:
        rows = conn.execute(
            "SELECT id, input_id, prediction, fraud_probability, risk_tier, prediction_timestamp FROM predictions"
        ).fetchall()
        assert len(rows) == 10
        for row in rows:
            assert row[2] in (0, 1)
            assert row[5].endswith("Z")
