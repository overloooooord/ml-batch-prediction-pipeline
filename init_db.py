"""Initialize SQLite storage (input_data and predictions tables) seeded from real PaySim rows."""
import sqlite3
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "batch_pipeline.db"
CSV_PATH = ROOT / "data" / "paysim_transactions.csv"
FEATURE_NAMES = [
    "step",
    "is_transfer",
    "is_cash_out",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "oldbalanceDest",
    "newbalanceDest",
]


def load_real_batch_rows(limit_per_class: int = 5) -> list[tuple]:
    df = pd.read_csv(CSV_PATH)
    fraud_rows = df[df["isFraud"] == 1].tail(limit_per_class)
    legit_rows = df[df["isFraud"] == 0].tail(limit_per_class)
    sample = pd.concat([fraud_rows, legit_rows], ignore_index=True)
    return [tuple(row[c] for c in FEATURE_NAMES) for _, row in sample.iterrows()]


def init_database(db_path: Path = DB_PATH, seed_samples: bool = True) -> Path:
    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS input_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                step INTEGER NOT NULL,
                is_transfer INTEGER NOT NULL,
                is_cash_out INTEGER NOT NULL,
                amount REAL NOT NULL,
                oldbalanceOrg REAL NOT NULL,
                newbalanceOrig REAL NOT NULL,
                oldbalanceDest REAL NOT NULL,
                newbalanceDest REAL NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input_id INTEGER NOT NULL UNIQUE,
                prediction INTEGER NOT NULL,
                fraud_probability REAL NOT NULL,
                risk_tier TEXT NOT NULL,
                prediction_timestamp TEXT NOT NULL,
                FOREIGN KEY (input_id) REFERENCES input_data(id)
            )
            """
        )
        if seed_samples:
            count = cur.execute("SELECT COUNT(*) FROM input_data").fetchone()[0]
            if count == 0:
                rows = load_real_batch_rows(limit_per_class=5)
                cur.executemany(
                    """
                    INSERT INTO input_data (
                        step, is_transfer, is_cash_out, amount,
                        oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )
        conn.commit()
    print(f"Database initialized at {db_path}")
    return db_path


if __name__ == "__main__":
    init_database()
