import argparse, json, time
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix, roc_curve, precision_recall_curve
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from src.data import load, ROOT, FEATURES, NUM, CAT

def pipeline(model):
    pre=ColumnTransformer([('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),NUM),('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),CAT)])
    return Pipeline([('preprocess',pre),('model',model)])

def main(track=False):
    d=load(); X=d[FEATURES]; y=d.Churn
    a,b,c,e=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    models={'Logistic Regression':LogisticRegression(max_iter=1000),'Random Forest':RandomForestClassifier(n_estimators=180,min_samples_leaf=5,random_state=42,n_jobs=2),'Histogram Gradient Boosting':HistGradientBoostingClassifier(random_state=42),'XGBoost':XGBClassifier(n_estimators=180,max_depth=3,learning_rate=.05,random_state=42,n_jobs=2),'Weighted Logistic Regression':LogisticRegression(max_iter=1000,class_weight='balanced')}
    if track:
        import mlflow
        mlflow.set_tracking_uri((ROOT/'mlruns').as_uri()); mlflow.set_experiment('Customer Churn')
    rows=[]
    for name,model in models.items():
        t=time.time(); scores=cross_validate(pipeline(model),a,c,cv=StratifiedKFold(5,shuffle=True,random_state=42),scoring=['roc_auc','average_precision','f1'],n_jobs=1)
        row={'Model':name,'CV_ROC_AUC':float(scores['test_roc_auc'].mean()),'CV_ROC_AUC_SD':float(scores['test_roc_auc'].std()),'CV_PR_AUC':float(scores['test_average_precision'].mean()),'CV_F1':float(scores['test_f1'].mean()),'Seconds':time.time()-t}; rows.append(row); print(row,flush=True)
        if track:
            with mlflow.start_run(run_name=name): mlflow.log_params({'model':name,'folds':5}); mlflow.log_metrics({k:v for k,v in row.items() if k!='Model'})
    comparison=pd.DataFrame(rows).sort_values('CV_ROC_AUC',ascending=False); name=comparison.iloc[0].Model
    best=pipeline(models[name]); best.fit(a,c); p=best.predict_proba(b)[:,1]; pred=(p>=.5).astype(int)
    metrics={'Model':name,'Accuracy':accuracy_score(e,pred),'Precision':precision_score(e,pred,zero_division=0),'Recall':recall_score(e,pred,zero_division=0),'F1':f1_score(e,pred,zero_division=0),'ROC_AUC':roc_auc_score(e,p),'PR_AUC':average_precision_score(e,p),'Threshold':.5}
    out=ROOT/'reports'; out.mkdir(exist_ok=True); (ROOT/'models').mkdir(exist_ok=True)
    joblib.dump(best,ROOT/'models/churn.joblib'); (out/'metrics.json').write_text(json.dumps(metrics,indent=2)); comparison.to_csv(out/'model_comparison.csv',index=False)
    predictions=d.loc[b.index,['customerID','Contract','tenure','MonthlyCharges']].assign(Actual=e,Probability=p,Predicted=pred); predictions.to_csv(out/'test_predictions.csv',index=False)
    pd.DataFrame(confusion_matrix(e,pred),index=['Actual 0','Actual 1'],columns=['Predicted 0','Predicted 1']).to_csv(out/'confusion_matrix.csv')
    fpr,tpr,_=roc_curve(e,p); pd.DataFrame({'FPR':fpr,'TPR':tpr}).to_csv(out/'roc.csv',index=False)
    pr,re,_=precision_recall_curve(e,p); pd.DataFrame({'Recall':re,'Precision':pr}).to_csv(out/'pr.csv',index=False)
    imp=permutation_importance(best,b,e,scoring='roc_auc',n_repeats=3,random_state=42,n_jobs=1); pd.DataFrame({'Feature':FEATURES,'Importance':imp.importances_mean}).sort_values('Importance',ascending=False).to_csv(out/'importance.csv',index=False)
    power=ROOT/'powerbi'; power.mkdir(exist_ok=True); d.to_csv(power/'customers.csv',index=False); predictions.to_csv(power/'test_predictions.csv',index=False); comparison.to_csv(power/'model_comparison.csv',index=False); pd.DataFrame([metrics]).to_csv(power/'test_metrics.csv',index=False)
    if track:
        with mlflow.start_run(run_name='Selected model holdout'):
            mlflow.log_param('model',name); mlflow.log_metrics({k:float(v) for k,v in metrics.items() if k!='Model'}); mlflow.log_artifacts(str(out)); mlflow.log_artifact(str(ROOT/'models/churn.joblib'))
    print(metrics)
if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--mlflow',action='store_true'); main(parser.parse_args().mlflow)
