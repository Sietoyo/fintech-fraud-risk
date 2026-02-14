# src/train.py
import joblib
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

def precision_at_k(y_true, scores, k):
    # Look at the top-k highest risk scores, compute precision among them
    idx = np.argsort(scores)[::-1][:k]
    return float(np.mean(y_true.iloc[idx]))

def main():
    df = pd.read_csv("data/transactions.csv", parse_dates=["ts"]).sort_values("ts")

    cutoff = df["ts"].quantile(0.8)
    train = df[df["ts"] <= cutoff]
    test = df[df["ts"] > cutoff]

    y_train = train["is_fraud"]
    y_test = test["is_fraud"]

    features = [
        "channel",
        "amount",
        "tenure_days",
        "device_change",
        "beneficiary_novel",
        "night",
        "txn_count_15m",
        "txn_amt_15m",
        "txn_count_60m",
        "txn_amt_60m",
    ]
    X_train = train[features]
    X_test = test[features]

    cat = ["channel"]
    num = [c for c in features if c not in cat]

    num_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
            ("num", num_pipe, num),
        ]
    )

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        solver="lbfgs"
    )

    pipe = Pipeline([("pre", pre), ("model", model)])
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]

    print("\n=== Evaluation (Test) ===")
    print("Fraud rate (test):", float(y_test.mean()))
    print("ROC-AUC:", roc_auc_score(y_test, proba))
    print("PR-AUC :", average_precision_score(y_test, proba))

    for k in [100, 200, 500, 1000]:
        print(f"Precision@{k}: {precision_at_k(y_test, proba, k):.4f}")

    joblib.dump(pipe, "reports/fraud_logreg_scaled.joblib")

    out = test.copy()
    out["risk_score"] = proba
    out.to_csv("reports/scored_test.csv", index=False)

    print("\nSaved: reports/fraud_logreg_scaled.joblib")
    print("Saved: reports/scored_test.csv\n")

if __name__ == "__main__":
    main()
