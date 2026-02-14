# Real-time Fraud Risk Scoring for POS + Transfers (Nigeria Fintech-style)

This project simulates a Nigerian fintech payments environment (POS + Transfers) and builds a baseline fraud risk scoring pipeline.  
It focuses on **fraud detection signals**, **risk scoring**, and **operational outputs** (who to investigate: risky merchants/agents).

## What problem this solves (plain English)
Fraud teams need to spot suspicious transactions early (velocity fraud, account takeover, rapid cash-out, collusion patterns) while keeping false alarms manageable.  
This repo shows a practical end-to-end approach: **generate transaction data → build features → train a model → score transactions → rank risky entities → monitor performance**.

## Workflow
![Workflow Diagram](docs/diagrams/workflow.png)

## Evidence (screenshots)
- Dataset generated: `docs/screenshots/01_data_generated.png`
- Baseline training metrics: `docs/screenshots/02_train_metrics.png`
- Improved training metrics + Precision@K: `docs/screenshots/03_train_improved_metrics.png`
- Top risky merchants/agents output: `docs/screenshots/04_top_entities.png`
- Workflow diagram screenshot: `docs/screenshots/05_workflow_diagram.png`

## Data (synthetic, fintech-like)
We generate a realistic transaction table with:
- Channels: POS and TRANSFER
- Velocity features: txn count/amount in last 15m and 60m
- Risk signals: device change, beneficiary novelty, night transactions
- Label: `is_fraud` (injected patterns + collusion cluster)

Output file:
- `data/transactions.csv`

## How to run (Windows PowerShell)

### 1) Create and activate virtual environment
```powershell
cd "$HOME\Projects\fintech-fraud-risk"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip
pip install pandas numpy scikit-learn matplotlib joblib
