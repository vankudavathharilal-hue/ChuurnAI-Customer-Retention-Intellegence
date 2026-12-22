from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT/'data/raw/churn.csv'
URL = 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv'
NUM = ['tenure','MonthlyCharges','TotalCharges','SeniorCitizen']
CAT = ['gender','Partner','Dependents','PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod']
FEATURES = NUM + CAT

def load():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True,exist_ok=True)
        try: pd.read_csv(URL).to_csv(RAW,index=False)
        except Exception as e: raise RuntimeError('Download the IBM Telco Customer Churn CSV manually and save as data/raw/churn.csv') from e
    df = pd.read_csv(RAW)
    missing = set(FEATURES+['Churn','customerID'])-set(df.columns)
    if missing: raise ValueError(f'Missing columns: {missing}')
    df = df.drop_duplicates('customerID').copy()
    for c in NUM: df[c] = pd.to_numeric(df[c],errors='coerce')
    df['Churn'] = df['Churn'].map({'Yes':1,'No':0,1:1,0:0})
    if df.Churn.isna().any(): raise ValueError('Invalid churn labels')
    df['Churn'] = df.Churn.astype(int)
    return df

if __name__=='__main__': print(load().shape)
