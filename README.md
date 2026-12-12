# QALQAN Guard - Batch Prediction Pipeline (Practical Task 7)

Author: **Yeraly Abutalifuly** (`24B030973`, `e_abutalifuly@kbtu.kz`)

Automated offline batch ML pipeline trained on real PaySim financial transactions (`data/paysim_transactions.csv`, `10,000` rows, `8.21%` fraud):
1. **Database Storage (`init_db.py`)**: SQLite database `batch_pipeline.db` with `input_data` (`id` + 8 PaySim transaction features) and `predictions` (`id`, `input_id`, `prediction`, `fraud_probability`, `risk_tier`, `prediction_timestamp`).
2. **Batch Scoring (`batch_predict.py`)**: Queries only unscored rows from `input_data`, runs `model.joblib`, and writes timestamped predictions idempotently back into `predictions`.
3. **Automatic Scheduling**:
   - Python daemon (`scheduler.py`): executes every `5` minutes via `schedule` (or `--once` for immediate trigger).
   - Cron schedule (`cron/batch_pipeline.cron`): `*/5 * * * *` Linux cron job template.

## Quick Start
```bash
pip install -r requirements.txt
python train.py
python scheduler.py --once
pytest -v
```
