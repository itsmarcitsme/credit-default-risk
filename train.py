import os, joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

def simulate(n=4000, seed=42):
    rng=np.random.default_rng(seed)
    age=rng.integers(18,75,n)
    income=rng.normal(32000,14000,n).clip(6000,180000)
    loan_amount=rng.normal(18000,12000,n).clip(500,120000)
    loan_term=rng.choice([12,24,36,48,60,72],n,p=[0.12,0.18,0.25,0.18,0.20,0.07])
    rate=rng.normal(7.5,3.0,n).clip(1.5,22)
    employment=rng.choice(["Salaried","Self-employed","Public servant","Unemployed"],n,p=[0.56,0.25,0.12,0.07])
    province=rng.choice(["Girona","Barcelona","Tarragona","Lleida","Other"],n,p=[0.18,0.40,0.12,0.08,0.22])
    delinq=np.clip(rng.poisson(0.25,n),0,5)
    dti=np.clip((loan_amount/(income+1))*rng.normal(0.65,0.15,n),0.02,2.5)
    credit_score=rng.normal(660,80,n).clip(300,850)
    logit=(-4.2+0.012*(loan_amount/1000)+1.1*np.maximum(dti-0.45,0)+0.35*delinq
           -0.004*(credit_score-650)-0.00001*(income-30000)
           +np.where(employment=="Unemployed",1.2,0)
           +np.where(employment=="Self-employed",0.25,0)
           +np.where(loan_term>=72,0.3,0))
    prob=1/(1+np.exp(-logit))
    y=rng.binomial(1,prob)
    df=pd.DataFrame({
        "age":age,"annual_income":income.round(0),"loan_amount":loan_amount.round(0),
        "term_months":loan_term,"interest_rate":rate.round(2),"employment":employment,
        "province":province,"prior_delinquencies":delinq,"dti":dti.round(3),
        "credit_score":credit_score.round(0),"default":y
    })
    for col in ["annual_income","credit_score","employment"]:
        df.loc[rng.choice(n,int(0.03*n),replace=False),col]=np.nan
    return df

def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    df = simulate()
    df.to_csv("data/credit.csv", index=False)

    X=df.drop(columns=["default"])
    y=df["default"]

    num=["age","annual_income","loan_amount","term_months","interest_rate","prior_delinquencies","dti","credit_score"]
    cat=["employment","province"]

    pre=ColumnTransformer([
        ("num",Pipeline([("imp",SimpleImputer(strategy="median"))]),num),
        ("cat",Pipeline([("imp",SimpleImputer(strategy="most_frequent")),
                         ("ohe",OneHotEncoder(handle_unknown="ignore"))]),cat)
    ])

    model=Pipeline([("pre",pre),("clf",LogisticRegression(max_iter=700))])
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    model.fit(Xtr,ytr)

    proba=model.predict_proba(Xte)[:,1]
    auc=roc_auc_score(yte, proba)
    print(f"ROC-AUC: {auc:.3f}")

    joblib.dump(model, "models/model.joblib")
    with open("models/metrics.json","w",encoding="utf-8") as f:
        f.write('{"roc_auc": %.6f}'%auc)

if __name__=="__main__":
    main()
