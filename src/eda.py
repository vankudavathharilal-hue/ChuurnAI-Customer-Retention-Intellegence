from src.data import load, ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

def main():
    d=load(); out=ROOT/'reports'; out.mkdir(exist_ok=True)
    d.to_csv(ROOT/'data/processed/cleaned.csv',index=False)
    d.isna().sum().to_csv(out/'missing_values.csv',header=['missing'])
    d.describe(include='all').to_csv(out/'summary.csv')
    for c in ['Contract','InternetService','PaymentMethod']:
        ax=d.groupby(c).Churn.mean().sort_values().plot.barh(title=f'Observed churn rate by {c}',xlim=(0,1)); ax.set_xlabel('Churn rate'); plt.tight_layout(); plt.savefig(out/f'churn_by_{c}.png'); plt.close()
    print(f'Customers: {len(d)} | Churn rate: {d.Churn.mean():.2%}')
if __name__=='__main__': main()
