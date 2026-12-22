import json
import pandas as pd
import streamlit as st
import joblib
from src.data import ROOT, load, FEATURES, NUM, CAT
st.set_page_config(page_title='ChurnAI | Retention Intelligence',layout='wide')
st.title('ChurnAI | Customer Retention Intelligence')
@st.cache_data
def dataset(): return load()
@st.cache_resource
def model(): return joblib.load(ROOT/'models/churn.joblib')
try: d=dataset()
except Exception as exc: st.error(str(exc)); st.stop()
a,b,c=st.tabs(['Executive overview','Churn prediction','Model evaluation & explainability'])
with a:
    x,y,z=st.columns(3); x.metric('Customers',f'{len(d):,}'); y.metric('Observed churn',f'{d.Churn.mean():.1%}'); z.metric('Retained',f'{(d.Churn==0).sum():,}')
    for col in ['Contract','InternetService','PaymentMethod']: st.subheader(f'Observed churn by {col}'); st.bar_chart(d.groupby(col).Churn.mean())
if not (ROOT/'models/churn.joblib').exists(): st.warning('Train first: python -m src.train --mlflow'); st.stop()
with b:
    st.caption('Estimated probability for a customer profile, not a guaranteed outcome.')
    selected=st.selectbox('Example customer',d.customerID); row=d.loc[d.customerID==selected,FEATURES].iloc[0]; values={}
    with st.form('prediction'):
        cols=st.columns(3)
        for i,k in enumerate(FEATURES):
            with cols[i%3]:
                if k in NUM: values[k]=st.number_input(k,min_value=0.0,value=float(row[k]) if pd.notna(row[k]) else 0.0,key=f'{selected}-{k}')
                else:
                    opts=sorted(d[k].dropna().unique().tolist()); values[k]=st.selectbox(k,opts,index=opts.index(row[k]) if row[k] in opts else 0,key=f'{selected}-{k}')
        submitted=st.form_submit_button('Predict churn')
    if submitted:
        p=float(model().predict_proba(pd.DataFrame([values]))[0,1]); st.metric('Estimated churn probability',f'{p:.1%}'); st.progress(p); st.write('Flagged for review' if p>=.5 else 'Below review threshold'); st.caption('Default threshold 0.5; probabilities have not been independently calibrated.')
        st.info('Suggested action: review service concerns and offer relevant support or contract options. These are business suggestions, not proven causal interventions.')
with c:
    r=ROOT/'reports'; m=json.loads((r/'metrics.json').read_text()); st.subheader(m['Model']); cols=st.columns(4)
    for col,k in zip(cols,['ROC_AUC','PR_AUC','F1','Recall']): col.metric(k,f'{m[k]:.3f}')
    st.dataframe(pd.DataFrame([m])); st.dataframe(pd.read_csv(r/'model_comparison.csv')); st.subheader('Confusion matrix'); st.dataframe(pd.read_csv(r/'confusion_matrix.csv',index_col=0)); st.subheader('ROC curve'); st.line_chart(pd.read_csv(r/'roc.csv').set_index('FPR')); st.subheader('Precision-recall curve'); st.line_chart(pd.read_csv(r/'pr.csv').set_index('Recall').sort_index()); st.subheader('Global permutation importance'); st.bar_chart(pd.read_csv(r/'importance.csv').set_index('Feature')); st.caption('Importance is associative, not causal. Random stratified holdout is not a future-period validation.')
