import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from preprocess import preprocess
from load_data import ROOT,OUT
from sklearn.metrics import accuracy_score,precision_recall_fscore_support
def train_baseline():
    Xtr,Xte,ytr,yte=preprocess()
    model=make_pipeline(SimpleImputer(strategy='median'),DecisionTreeClassifier(random_state=42))
    model.fit(Xtr,ytr);joblib.dump(model,ROOT/'model'/'dt_base.pkl')
    pred=model.predict(Xte)
    metrics=precision_recall_fscore_support(yte,pred,average='macro',zero_division=0)
    import pandas as pd
    pd.DataFrame([{'model':'baseline','accuracy':accuracy_score(yte,pred),'precision_macro':metrics[0],'recall_macro':metrics[1],'f1_macro':metrics[2]}]).to_csv(OUT/'04_baseline_metrics.csv',index=False)
    return model
if __name__=='__main__':train_baseline()
