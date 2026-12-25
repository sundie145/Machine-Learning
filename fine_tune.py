import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV,StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from preprocess import preprocess
from load_data import ROOT,OUT
def fine_tune():
    Xtr,_,ytr,_=preprocess()
    pipe=make_pipeline(SimpleImputer(strategy='median'),DecisionTreeClassifier(random_state=42))
    grid={'decisiontreeclassifier__criterion':['gini','entropy'],'decisiontreeclassifier__max_depth':[3,5,8,12,None],'decisiontreeclassifier__min_samples_leaf':[1,5,10,20],'decisiontreeclassifier__min_samples_split':[2,10]}
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    search=GridSearchCV(pipe,grid,scoring='accuracy',cv=cv,n_jobs=-1,refit=True)
    search.fit(Xtr,ytr);joblib.dump(search.best_estimator_,ROOT/'model'/'dt_best.pkl')
    pd.DataFrame(search.cv_results_).to_csv(OUT/'05_gridsearch_results.csv',index=False)
    pd.DataFrame([{'best_cv_accuracy':search.best_score_,**search.best_params_}]).to_csv(OUT/'05_best_params.csv',index=False)
    print('Best CV:',search.best_score_,search.best_params_)
    return search.best_estimator_
if __name__=='__main__':fine_tune()
