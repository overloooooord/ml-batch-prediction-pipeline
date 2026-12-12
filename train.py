"""Train and export model.joblib on real PaySim mobile-money dataset (Practical Task 7)."""
from pathlib import Path
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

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


def train_model(base_dir: Path | None = None) -> Path:
    root = base_dir or Path(__file__).resolve().parent
    csv_path = root / "data" / "paysim_transactions.csv"
    if not csv_path.exists():
        csv_path = Path(__file__).resolve().parent / "data" / "paysim_transactions.csv"
    df = pd.read_csv(csv_path)

    X = df[FEATURE_NAMES]
    y = df["isFraud"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=150, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, preds)), 4),
        "f1_score": round(float(f1_score(y_test, preds)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
    }

    out_path = root / "model.joblib"
    joblib.dump({"model": clf, "feature_names": FEATURE_NAMES, "metrics": metrics}, out_path)
    print(f"Trained {out_path} metrics={metrics}")
    return out_path


if __name__ == "__main__":
    train_model()
