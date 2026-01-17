import joblib
import pandas as pd

model = joblib.load("models/model.joblib")

row = pd.DataFrame([{
    "age": 34,
    "annual_income": 42000,
    "loan_amount": 15000,
    "term_months": 48,
    "interest_rate": 7.2,
    "prior_delinquencies": 0,
    "dti": 0.29,
    "credit_score": 710,
    "employment": "Salaried",
    "province": "Barcelona"
}])

p = model.predict_proba(row)[:,1][0]
print("Default probability:", round(float(p), 4))
