# src/make_data.py
import numpy as np
import pandas as pd

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def generate(n_txn=200_000, seed=42):
    rng = np.random.default_rng(seed)

    n_customers = 30_000
    n_merchants = 5_000
    n_agents = 1_500
    n_devices = 45_000
    n_beneficiaries = 70_000

    customer_id = rng.integers(1, n_customers + 1, size=n_txn)
    merchant_id = rng.integers(1, n_merchants + 1, size=n_txn)
    agent_id = rng.integers(1, n_agents + 1, size=n_txn)
    device_id = rng.integers(1, n_devices + 1, size=n_txn)
    beneficiary_id = rng.integers(1, n_beneficiaries + 1, size=n_txn)

    channels = np.array(["POS", "TRANSFER"])
    channel = rng.choice(channels, size=n_txn, p=[0.62, 0.38])

    start = pd.Timestamp("2025-12-01")
    minutes = rng.integers(0, 60 * 24 * 60, size=n_txn)  # 60 days
    ts = start + pd.to_timedelta(minutes, unit="m")

    base = np.where(
        channel == "POS",
        rng.lognormal(mean=8.8, sigma=0.65, size=n_txn),
        rng.lognormal(mean=9.2, sigma=0.75, size=n_txn),
    )
    amount = np.clip(base, 50, 2_500_000).round(0)

    lat = rng.uniform(4.0, 13.9, size=n_txn)
    lon = rng.uniform(2.5, 14.7, size=n_txn)

    tenure_days = rng.integers(0, 1500, size=n_txn)

    device_change = ((tenure_days < 30) & (rng.random(n_txn) < 0.25)) | (rng.random(n_txn) < 0.02)
    beneficiary_novel = (channel == "TRANSFER") & (rng.random(n_txn) < 0.15)

    hour = pd.Series(ts).dt.hour.to_numpy()
    night = (hour <= 5) | (hour >= 23)

    df = pd.DataFrame({
        "ts": ts,
        "customer_id": customer_id,
        "merchant_id": merchant_id,
        "agent_id": agent_id,
        "device_id": device_id,
        "beneficiary_id": beneficiary_id,
        "channel": channel,
        "amount": amount,
        "lat": lat,
        "lon": lon,
        "tenure_days": tenure_days,
        "device_change": device_change.astype(int),
        "beneficiary_novel": beneficiary_novel.astype(int),
        "hour": hour,
        "night": night.astype(int),
    }).sort_values("ts").reset_index(drop=True)

    # velocity features per customer over time
    for window, out_c, out_a in [
        ("15min", "txn_count_15m", "txn_amt_15m"),
        ("60min", "txn_count_60m", "txn_amt_60m"),
    ]:
        df[out_c] = 0
        df[out_a] = 0.0

        parts = []
        for _, sub in df.groupby("customer_id", sort=False):
            s = sub.set_index("ts")["amount"].sort_index()
            c = s.rolling(window=window).count().shift(1).fillna(0)
            a = s.rolling(window=window).sum().shift(1).fillna(0)
            parts.append(pd.DataFrame({out_c: c.values, out_a: a.values}, index=sub.index))

        parts = pd.concat(parts).sort_index()
        df[out_c] = parts[out_c].astype(int)
        df[out_a] = parts[out_a].astype(float)

    # fraud probability (injected patterns)
    z = (
        0.000002 * df["amount"]
        + 0.35 * (df["channel"] == "TRANSFER").astype(int)
        + 0.55 * df["device_change"]
        + 0.45 * df["beneficiary_novel"]
        + 0.40 * df["night"]
        + 0.12 * np.log1p(df["txn_count_15m"])
        + 0.18 * np.log1p(df["txn_count_60m"])
        + 0.0000008 * df["txn_amt_60m"]
        - 0.00035 * np.log1p(df["tenure_days"])
    )

    p = sigmoid(-5.2 + z)  # ~1% base rate
    fraud = (rng.random(n_txn) < p).astype(int)

    # collusion cluster: small set of merchants with higher fraud
    bad_merchants = rng.choice(df["merchant_id"].unique(), size=25, replace=False)
    collusion = df["merchant_id"].isin(bad_merchants) & (df["channel"] == "POS") & (rng.random(n_txn) < 0.06)
    fraud = np.where(collusion, 1, fraud)

    df["is_fraud"] = fraud
    return df

if __name__ == "__main__":
    df = generate()
    df.to_csv("data/transactions.csv", index=False)
    print("Wrote data/transactions.csv", df.shape, "fraud_rate=", float(df["is_fraud"].mean()))
