"""Initialize SQLite storage (input_data and predictions tables) with sample rows."""
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "batch_pipeline.db"

SAMPLE_INPUTS = [
    (4200.0, 1, 0, 0.95, 1100, 0, 0, 0.08),
    (345000.0, 7, 4, 0.14, 6, 1, 1, 0.89),
    (18500.0, 2, 0, 0.84, 540, 0, 0, 0.15),
    (520000.0, 9, 5, 0.09, 3, 1, 1, 0.92),
    (95000.0, 3, 2, 0.42, 45, 1, 0, 0.65),
    (1200.0, 1, 0, 0.91, 780, 0, 0, 0.10),
]


def init_database(db_path: Path = DB_PATH, seed_samples: bool = True) -> Path:
    with sqlite3.connect(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS input_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                amount_kzt REAL NOT NULL,
                velocity_1h INTEGER NOT NULL,
                failed_auth_24h INTEGER NOT NULL,
                device_trust_score REAL NOT NULL,
                account_age_days INTEGER NOT NULL,
                is_foreign_ip INTEGER NOT NULL,
                is_night_tx INTEGER NOT NULL,
                merchant_risk_index REAL NOT NULL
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
                cur.executemany(
                    """
                    INSERT INTO input_data (
                        amount_kzt, velocity_1h, failed_auth_24h, device_trust_score,
                        account_age_days, is_foreign_ip, is_night_tx, merchant_risk_index
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    SAMPLE_INPUTS,
                )
        conn.commit()
    print(f"Database initialized at {db_path}")
    return db_path


if __name__ == "__main__":
    init_database()
