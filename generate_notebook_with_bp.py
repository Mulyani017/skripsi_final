#!/usr/bin/env python3
"""Generate 4_Train_Risk_Model_with_BP.ipynb."""
import nbformat as nbf

nb = nbf.v4.new_notebook()

nb.cells.append(nbf.v4.new_markdown_cell("""# 4. Training Model Prediksi Hipertensi dengan Tekanan Darah

## Catatan Penting
Model ini menggunakan **tekanan darah (sistolik & diastolik) sebagai fitur input**.
Label dibuat dari aturan klinis:
```python
hipertensi = (sistolik >= 140) OR (diastolik >= 90)
```

Dengan demikian, model sebenarnya belajar mendeteksi threshold tekanan darah dari input. Ini bukan prediksi risiko, melainkan **klasifikasi/diagnosis berbasis pengukuran klinis**. Performa akan sangat tinggi karena informasi target sudah tersedia di fitur.

## Pipeline
- Split train/val/test stratified sebelum preprocessing
- Imputasi + scaling hanya di train
- SMOTE hanya di train
- Baseline + tuning + ensemble
"""))

nb.cells.append(nbf.v4.new_code_cell("""import os, json, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    roc_auc_score, average_precision_score,
    RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import joblib

warnings.filterwarnings('ignore')
RANDOM_STATE = 42
FEATURES = ['usia','jenis_kelamin','tekanan_darah_sistolik','tekanan_darah_diastolik','indeks_masa_tubuh','kebiasaan_merokok']
NUMERIC = ['usia','tekanan_darah_sistolik','tekanan_darah_diastolik','indeks_masa_tubuh','kebiasaan_merokok']
CATEGORICAL = ['jenis_kelamin']
LABEL = 'hipertensi'
RESULTS_DIR = 'results_risk_model_with_bp'
MODELS_DIR = 'models'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)"""))

nb.cells.append(nbf.v4.new_markdown_cell("## 1. Load & Clean Data"))
nb.cells.append(nbf.v4.new_code_cell("""def load_and_clean():
    df_kaggle = pd.read_csv('dataset_hipertensi.csv')
    df_rs_clean = pd.read_csv('dataset_hipertensi_rs.csv')
    df_rs_raw = pd.read_csv('data_puskesmas_muara_satu.csv')
    for df in [df_kaggle, df_rs_clean, df_rs_raw]:
        df['indeks_masa_tubuh'] = df['indeks_masa_tubuh'].astype(str).str.replace(',','.').astype(float)
    df_kaggle['source']='kaggle'; df_rs_clean['source']='rs_clean'; df_rs_raw['source']='rs_raw'
    df = pd.concat([df_kaggle, df_rs_clean, df_rs_raw], ignore_index=True)
    valid = (
        (df['usia']>=18)&(df['usia']<=100)&
        (df['tekanan_darah_sistolik']>=70)&(df['tekanan_darah_sistolik']<=250)&
        (df['tekanan_darah_diastolik']>=40)&(df['tekanan_darah_diastolik']<=150)&
        (df['indeks_masa_tubuh']>=10)&(df['indeks_masa_tubuh']<=60)&
        (df['kebiasaan_merokok'].isin([0,1]))&
        (df['jenis_kelamin'].isin(['LK','PR']))
    )
    df = df[valid].copy()
    df[LABEL] = ((df['tekanan_darah_sistolik']>=140)|(df['tekanan_darah_diastolik']>=90)).astype(int)
    df = df[FEATURES+[LABEL]].copy().dropna().drop_duplicates()
    print(df[LABEL].value_counts())
    return df

df = load_and_clean()"""))

nb.cells.append(nbf.v4.new_markdown_cell("## 2. Train/Val/Test Split"))
nb.cells.append(nbf.v4.new_code_cell("""X = df[FEATURES]; y = df[LABEL]
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE)
print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")"""))

nb.cells.append(nbf.v4.new_markdown_cell("## 3. Pipeline"))
nb.cells.append(nbf.v4.new_code_cell("""def build_preprocessor():
    num = Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())])
    cat = Pipeline([('imputer', SimpleImputer(strategy='most_frequent')),
                    ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))])
    return ColumnTransformer([('num', num, NUMERIC), ('cat', cat, CATEGORICAL)])

def make_pipeline(model):
    return ImbPipeline([
        ('preprocessor', build_preprocessor()),
        ('smote', SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
        ('classifier', model)
    ])"""))

nb.cells.append(nbf.v4.new_markdown_cell("## 4. Training & Evaluation"))
nb.cells.append(nbf.v4.new_code_cell("""def evaluate(name, pipeline):
    pipeline.fit(X_train, y_train)
    y_val_proba = pipeline.predict_proba(X_val)[:,1]
    y_test_proba = pipeline.predict_proba(X_test)[:,1]
    best_f1, best_t = 0, 0.5
    for t in np.arange(0.1, 0.9, 0.05):
        s = f1_score(y_val, (y_val_proba>=t).astype(int))
        if s > best_f1: best_f1, best_t = s, t
    y_test_pred = (y_test_proba>=best_t).astype(int)
    metrics = {
        'model': name, 'best_threshold': float(best_t),
        'val_roc_auc': roc_auc_score(y_val, y_val_proba),
        'val_pr_auc': average_precision_score(y_val, y_val_proba),
        'test_accuracy': np.mean(y_test_pred==y_test),
        'test_roc_auc': roc_auc_score(y_test, y_test_proba),
        'test_pr_auc': average_precision_score(y_test, y_test_proba),
        'test_f1': f1_score(y_test, y_test_pred)
    }
    print(f"\\n{name}: threshold={best_t:.2f}, test_acc={metrics['test_accuracy']:.4f}, test_roc={metrics['test_roc_auc']:.4f}, test_pr={metrics['test_pr_auc']:.4f}")
    print(classification_report(y_test, y_test_pred, target_names=['Tidak','Hipertensi'], digits=4))
    return pipeline, metrics, best_t

base = {
    'logistic_regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE),
    'knn': KNeighborsClassifier(n_neighbors=11),
    'naive_bayes': GaussianNB(),
    'mlp': MLPClassifier(hidden_layer_sizes=(16,8), early_stopping=True, max_iter=500, random_state=RANDOM_STATE)
}
trained={}; thresholds={}; metrics_list=[]
for n,m in base.items():
    p, met, t = evaluate(n, make_pipeline(m))
    trained[n]=p; thresholds[n]=t; metrics_list.append(met)

param_grids = {
    'logistic_regression': {'classifier__C':[0.001,0.01,0.1,1,10,100],'classifier__penalty':['l1','l2'],'classifier__solver':['liblinear','saga'],'classifier__class_weight':['balanced',None]},
    'random_forest': {'classifier__n_estimators':[100,200,500],'classifier__max_depth':[3,5,7,None],'classifier__min_samples_leaf':[1,2,5,10],'classifier__class_weight':['balanced','balanced_subsample',None]},
    'gradient_boosting': {'classifier__n_estimators':[50,100,200],'classifier__max_depth':[2,3,5],'classifier__learning_rate':[0.01,0.05,0.1,0.2],'classifier__min_samples_leaf':[1,3,5]},
    'svm': {'classifier__C':[0.1,1,10,100],'classifier__gamma':['scale','auto',0.01,0.001],'classifier__class_weight':['balanced',None],'classifier__probability':[True]}
}
tuned = {
    'random_forest': RandomForestClassifier(random_state=RANDOM_STATE),
    'gradient_boosting': GradientBoostingClassifier(random_state=RANDOM_STATE),
    'svm': SVC(random_state=RANDOM_STATE),
    'logistic_regression_tuned': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
}
for n,m in tuned.items():
    key = n.replace('_tuned','')
    search = RandomizedSearchCV(make_pipeline(m), param_grids[key], n_iter=20, scoring='roc_auc',
                                cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                                random_state=RANDOM_STATE, n_jobs=-1)
    search.fit(X_train, y_train)
    print(f"\\n[{n}] best CV ROC-AUC={search.best_score_:.4f}, params={search.best_params_}")
    p, met, t = evaluate(n, search.best_estimator_)
    trained[n]=p; thresholds[n]=t; metrics_list.append(met)

sorted_m = sorted(metrics_list, key=lambda x:x['test_pr_auc'], reverse=True)
print("\\nRanking by PR-AUC:")
for m in sorted_m: print(f"  {m['model']:30s} {m['test_pr_auc']:.4f}")"""))

nb.cells.append(nbf.v4.new_markdown_cell("## 5. Ensemble"))
nb.cells.append(nbf.v4.new_code_cell("""top3 = [m['model'] for m in sorted_m[:3]]
ensemble = VotingClassifier([(n,trained[n]) for n in top3], voting='soft')
ensemble.fit(X_train, y_train)
val_p = ensemble.predict_proba(X_val)[:,1]
test_p = ensemble.predict_proba(X_test)[:,1]
best_f1, best_t = 0, 0.5
for t in np.arange(0.1,0.9,0.05):
    s = f1_score(y_val, (val_p>=t).astype(int))
    if s>best_f1: best_f1, best_t = s, t
y_pred = (test_p>=best_t).astype(int)
print(f"Ensemble threshold={best_t:.2f}")
print(classification_report(y_test, y_pred, target_names=['Tidak','Hipertensi'], digits=4))

fig, ax = plt.subplots(figsize=(6,5))
CalibrationDisplay.from_predictions(y_test, test_p, ax=ax, name='ensemble', n_bins=10)
plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR,'ensemble_calibration.png'), dpi=150); plt.show()

ensemble_metrics = {
    'model':'ensemble_soft','best_threshold':float(best_t),
    'test_accuracy':np.mean(y_pred==y_test),
    'test_roc_auc':roc_auc_score(y_test, test_p),
    'test_pr_auc':average_precision_score(y_test, test_p),
    'test_f1':f1_score(y_test, y_pred)
}
metrics_list.append(ensemble_metrics)
trained['ensemble_soft']=ensemble; thresholds['ensemble_soft']=best_t

best = max(metrics_list, key=lambda x:x['test_f1'])
print(f"\\nBEST: {best['model']} | F1={best['test_f1']:.4f} | PR-AUC={best['test_pr_auc']:.4f}")"""))

nb.cells.append(nbf.v4.new_markdown_cell("## 6. Save Model"))
nb.cells.append(nbf.v4.new_code_cell("""best_name = best['model']
best_pipeline = trained[best_name]
best_threshold = thresholds[best_name]
joblib.dump(best_pipeline, os.path.join(MODELS_DIR, 'risk_model_with_bp.joblib'))
metadata = {
    'features': FEATURES, 'with_blood_pressure': True,
    'target_rule': 'sistolik >= 140 OR diastolik >= 90',
    'best_model': best_name, 'best_threshold': best_threshold,
    'all_metrics': metrics_list, 'random_state': RANDOM_STATE,
    'n_train': len(X_train), 'n_val': len(X_val), 'n_test': len(X_test)
}
with open(os.path.join(MODELS_DIR, 'risk_model_with_bp_metadata.json'), 'w') as f:
    json.dump(metadata, f, indent=2)
print('Saved model and metadata.')"""))

nbf.write(nb, '4_Train_Risk_Model_with_BP.ipynb')
print("Notebook saved: 4_Train_Risk_Model_with_BP.ipynb")
