# src/score.py
# Purpose:
# - Use scored_test.csv to find which merchants/agents look consistently risky.
# - Output top risky merchants/agents for investigation.

import pandas as pd

def main():
    df = pd.read_csv("reports/scored_test.csv", parse_dates=["ts"])

    # Average risk_score per merchant/agent (simple but useful)
    top_merchants = (
        df.groupby("merchant_id")["risk_score"]
        .mean()
        .sort_values(ascending=False)
        .head(20)
        .reset_index()
    )

    top_agents = (
        df.groupby("agent_id")["risk_score"]
        .mean()
        .sort_values(ascending=False)
        .head(20)
        .reset_index()
    )

    top_merchants.to_csv("reports/top_risky_merchants.csv", index=False)
    top_agents.to_csv("reports/top_risky_agents.csv", index=False)

    print("Saved: reports/top_risky_merchants.csv")
    print("Saved: reports/top_risky_agents.csv")

    print("\nTop 5 risky merchants:")
    print(top_merchants.head(5).to_string(index=False))

    print("\nTop 5 risky agents:")
    print(top_agents.head(5).to_string(index=False))

if __name__ == "__main__":
    main()
