"""Periodic Python scheduler running batch_predict every N minutes (default: 5 min)."""
import argparse
import time
import schedule
from batch_predict import run_batch_prediction
from init_db import init_database


def main():
    parser = argparse.ArgumentParser(description="Scheduled Batch Prediction Pipeline")
    parser.add_argument("--interval-minutes", type=int, default=5, help="Run interval in minutes (default: 5)")
    parser.add_argument("--once", action="store_true", help="Initialize DB, run one batch cycle immediately, and exit")
    args = parser.parse_args()

    init_database()
    if args.once:
        run_batch_prediction()
        return

    print(f"Scheduler started: executing batch prediction every {args.interval_minutes} minutes...")
    run_batch_prediction()  # immediate warm run
    schedule.every(args.interval_minutes).minutes.do(run_batch_prediction)
    while True:
        schedule.run_pending()
        time.sleep(1)


if __name__ == "__main__":
    main()
