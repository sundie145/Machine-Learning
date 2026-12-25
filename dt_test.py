import joblib
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,precision_recall_fscore_support,ConfusionMatrixDisplay,classification_report
from preprocess import preprocess,FEATURES
from load_data import ROOT,OUT
def test_models():
    _,Xte,_,yte=preprocess();rows=[]
    for key in ['base','best']:
        model=joblib.load(ROOT/'model'/f'dt_{key}.pkl')
        pred=model.predict(Xte);p,r,f,_=precision_recall_fscore_support(yte,pred,average='macro',zero_division=0)
        rows.append({'model':key,'accuracy':accuracy_score(yte,pred),'precision_macro':p,'recall_macro':r,'f1_macro':f})
        pd.DataFrame(classification_report(yte,pred,output_dict=True,zero_division=0)).T.to_csv(OUT/f'06_{key}_class_report.csv')
        fig,ax=plt.subplots(figsize=(5,4));ConfusionMatrixDisplay.from_predictions(yte,pred,ax=ax,cmap='Blues');ax.set_title(f'Stress classification: {key}');fig.tight_layout();fig.savefig(ROOT/'result_plot'/f'06_{key}_confusion_matrix.png',dpi=160);plt.close(fig)
        if key=='best':
            importance=model.named_steps['decisiontreeclassifier'].feature_importances_
            fig,ax=plt.subplots(figsize=(6,4));ax.barh(FEATURES,importance);ax.set(xlabel='Feature importance',title='Decision Tree feature importance');fig.tight_layout();fig.savefig(ROOT/'result_plot'/'06_feature_importance.png',dpi=160);plt.close(fig)
    result=pd.DataFrame(rows);result.to_csv(OUT/'06_model_comparison.csv',index=False);print(result.to_string(index=False));return result
if __name__=='__main__':
    from decision_tree import train_baseline
    from fine_tune import fine_tune
    train_baseline();fine_tune();test_models()
