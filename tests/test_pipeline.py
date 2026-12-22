import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.train import pipeline
from src.data import NUM,CAT

def test_pipeline():
    x=pd.DataFrame([{**{k:i+1 for k in NUM},**{k:str(i%2) for k in CAT}} for i in range(12)])
    p=pipeline(LogisticRegression()).fit(x,[i%2 for i in range(12)]).predict_proba(x)
    assert p.shape==(12,2)
    assert ((p>=0)&(p<=1)).all()
