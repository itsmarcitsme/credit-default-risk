# Credit Default Risk — ML Project (Portfolio)

**Goal:** predict probability of loan default (binary classification) using tabular features (income, DTI, credit score, delinquencies, etc.).

## What this shows
- End-to-end ML pipeline (preprocessing + model) with scikit-learn
- Data simulation (or replaceable by real dataset)
- Evaluation with ROC-AUC
- Professional report (PDF) for stakeholders

## Repo structure
- `src/train.py` : trains a logistic regression model and exports artifacts
- `src/predict.py` : loads model and predicts on new rows
- `reports/` : PDF report

## How to run
```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py
```

## Notes
This repo uses synthetic data for demonstration purposes. Swap `data/credit.csv` with real data (same schema).
