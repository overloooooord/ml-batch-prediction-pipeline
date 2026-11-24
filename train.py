"""Train and export model.joblib for Practical Task 7 Batch Prediction Pipeline."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

FEATURE_NAMES = [
    "amount_kzt",
    "velocity_1h",
    "failed_auth_24h",
    "device_trust_score",
    "account_age_days",
    "is_foreign_ip",
    "is_night_tx",
    "merchant_risk_index",
]


def train_model(base_dir: Path | None = None) -> Path:
    root = base_dir or Path(__file__).resolve().parent
    rng = np.random.default_rng(42)
    n = 2500
    amount_kzt = np.round(rng.lognormal(mean=9.4, sigma=1.15, size=n), 2)
    velocity_1h = rng.poisson(lam=1.6, size=n)
    failed_auth_24h = rng.poisson(lam=0.45, size=n)
    device_trust_score = np.round(rng.beta(a=5.0, b=1.8, size=n), 4)
    account_age_days = rng.integers(1, 1800, size=n)
    is_foreign_ip = rng.binomial(1, 0.14, size=n)
    is_night_tx = rng.binomial(1, 0.18, size=n)
    merchant_risk_index = np.round(rng.beta(a=2.0, b=5.0, size=n), 4)

    logit = (
        -2.20
        + 0.85 * np.log1p(amount_kzt / 25000.0)
        + 0.55 * np.maximum(velocity_1h - 1, 0)
        + 0.95 * failed_auth_24h
        - 2.20 * device_trust_score
        - 0.50 * np.log1p(account_age_days / 180.0)
        + 1.65 * is_foreign_ip
        + 1.05 * is_night_tx
        + 2.80 * merchant_risk_index
        + rng.normal(0.0, 0.35, size=n)
    )
    y = ((1.0 / (1.0 + np.exp(-logit))) >= 0.5).astype(int)
    X = pd.DataFrame({
        "amount_kzt": amount_kzt,
        "velocity_1h": velocity_1h,
        "failed_auth_24h": failed_auth_24h,
        "device_trust_score": device_trust_score,
        "account_age_days": account_age_days,
        "is_foreign_ip": is_foreign_ip,
        "is_night_tx": is_night_tx,
        "merchant_risk_index": merchant_risk_index,
    })

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced", random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    metrics = {"accuracy": round(float(accuracy_score(y_test, preds)), 4), "f1_score": round(float(f1_score(y_test, preds)), 4)}

    out_path = root / "model.joblib"
    joblib.dump({"model": clf, "feature_names": FEATURE_NAMES, "metrics": metrics}, out_path)
    print(f"Trained {out_path} metrics={metrics}")
    return out_path


if __name__ == "__main__":
    train_model()
