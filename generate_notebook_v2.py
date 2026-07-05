#!/usr/bin/env python3
"""Generate 4_Train_Risk_Model_v2.ipynb from train_risk_model_v2.py sections."""
import nbformat as nbf

nb = nbf.v4.new_notebook()

nb.cells.append(nbf.v4.new_markdown_cell("""# 4. Training Model Prediksi Risiko Hipertensi v2

## Tujuan
Memaksimalkan model prediksi risiko hipertensi **tanpa tekanan darah** sebagai fitur input.

## Improvement dari v1
- Feature engineering:
  - `bmi_category` (underweight / normal / overweight / obese)
  - `age_group` (young / middle / elderly)
  - Interaksi numerik: `usia_x_bmi`, `usia_x_merokok`, `bmi_x_merokok`
  - Polynomial features (degree=2) untuk Logistic Regression
- Hyperparameter tuning dengan `RandomizedSearchCV`
- Algoritma tambahan: SVM, KNN, Naive Bayes
- Ensemble soft voting dari top-3 model
- Threshold tuning berdasarkan validation F1-score

## Catatan
Label masih dibuat dari threshold tekanan darah (proxy diagnosis). Model memprediksi risiko dari faktor risiko saja.
"""))

nb.cells.append(nbf.v4.new_code_cell("""import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    roc_auc_score, average_precision_score,
    RocCurveDisplay, PrecisionRecallDisplay,
    ConfusionMatrixDisplay, make_scorer
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import joblib
from feature_engineer import FeatureEngineer

warnings.filterwarnings('ignore')

RANDOM_STATE = 42
TARGET_BP_RULE = "sistolik >= 140 OR diastolik >= 90"
BASE_FEATURES = ['usia', 'jenis_kelamin', 'indeks_masa_tubuh', 'kebiasaan_merokok']
NUMERIC_BASE = ['usia', 'indeks_masa_tubuh', 'kebiasaan_merokok']
CATEGORICAL_BASE = ['jenis_kelamin']
LABEL = 'hipertensi'
RESULTS_DIR = 'results_risk_model_v2'
MODELS_DIR = 'models'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)"""))

nb.cells.append(nbf.v4.new_markdown_cell("""## 1. Load & Clean Data"""))

nb.cells.append(nbf.v4.new_code_cell("""def load_and_clean():
    df_kaggle = pd.read_csv('dataset_hipertensi.csv')
    df_rs_clean = pd.read_csv('dataset_hipertensi_rs.csv')
    df_rs_raw = pd.read_csv('data_puskesmas_muara_satu.csv')

    for df in [df_kaggle, df_rs_clean, df_rs_raw]:
        df['indeks_masa_tubuh'] = (
            df['indeks_masa_tubuh']
            .astype(str)
            .str.replace(',', '.', regex=False)
            .astype(float)
        )

    df_kaggle['source'] = 'kaggle'
    df_rs_clean['source'] = 'rs_clean'
    df_rs_raw['source'] = 'rs_raw'

    df = pd.concat([df_kaggle, df_rs_clean, df_rs_raw], ignore_index=True)

    valid = (
        (df['usia'] >= 18) & (df['usia'] <= 100) &
        (df['tekanan_darah_sistolik'] >= 70) & (df['tekanan_darah_sistolik'] <= 250) &
        (df['tekanan_darah_diastolik'] >= 40) & (df['tekanan_darah_diastolik'] <= 150) &
        (df['indeks_masa_tubuh'] >= 10) & (df['indeks_masa_tubuh'] <= 60) &
        (df['kebiasaan_merokok'].isin([0, 1])) &
        (df['jenis_kelamin'].isin(['LK', 'PR']))
    )
    df = df[valid].copy()

    df[LABEL] = (
        (df['tekanan_darah_sistolik'] >= 140) |
        (df['tekanan_darah_diastolik'] >= 90)
    ).astype(int)

    df = df[BASE_FEATURES + [LABEL]].copy()
    df = df.dropna().drop_duplicates()
    print(f"Final rows: {len(df)}")
    print(df[LABEL].value_counts())
    return df

df = load_and_clean()"""))

nb.cells.append(nbf.v4.new_markdown_cell("""## 2. Train / Validation / Test Split"""))

nb.cells.append(nbf.v4.new_code_cell("""X = df[BASE_FEATURES]
y = df[LABEL]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
)

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
print(f"Train pos%: {y_train.mean()*100:.2f} | Val pos%: {y_val.mean()*100:.2f} | Test pos%: {y_test.mean()*100:.2f}")"""))

nb.cells.append(nbf.v4.new_markdown_cell("""## 3. Preprocessor & Pipeline"""))

nb.cells.append(nbf.v4.new_code_cell("""def build_preprocessor(with_poly=False):
    numeric_features = ['usia', 'indeks_masa_tubuh', 'kebiasaan_merokok',
                        'usia_x_bmi', 'usia_x_merokok', 'bmi_x_merokok']
    categorical_features = ['jenis_kelamin', 'bmi_category', 'age_group']

    numeric_steps = [('imputer', SimpleImputer(strategy='median'))]
    if with_poly:
        numeric_steps.append(('poly', PolynomialFeatures(degree=2, include_bias=False)))
    numeric_steps.append(('scaler', StandardScaler()))

    numeric_transformer = Pipeline(steps=numeric_steps)
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    return preprocessor


def make_pipeline(model, with_poly=False):
    preprocessor = build_preprocessor(with_poly=with_poly)
    pipeline = ImbPipeline(steps=[
        ('engineer', FeatureEngineer()),
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
        ('classifier', model)
    ])
    return pipeline

print("Pipeline ready.")"""))

nb.cells.append(nbf.v4.new_markdown_cell("""## 4. Model Definitions & Hyperparameter Grids"""))

nb.cells.append(nbf.v4.new_code_cell("""base_models = {
    'logistic_regression': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE),
    'knn': KNeighborsClassifier(n_neighbors=11),
    'naive_bayes': GaussianNB(),
    'mlp': MLPClassifier(hidden_layer_sizes=(16, 8), activation='relu', solver='adam',
                         early_stopping=True, validation_fraction=0.15, max_iter=500, random_state=RANDOM_STATE)
}

def get_param_grids():
    return {
        'logistic_regression': {
            'classifier__C': [0.001, 0.01, 0.1, 1, 10, 100],
            'classifier__penalty': ['l1', 'l2'],
            'classifier__solver': ['liblinear', 'saga'],
            'classifier__class_weight': ['balanced', None]
        },
        'random_forest': {
            'classifier__n_estimators': [100, 200, 500],
            'classifier__max_depth': [3, 5, 7, None],
            'classifier__min_samples_leaf': [1, 2, 5, 10],
            'classifier__class_weight': ['balanced', 'balanced_subsample', None]
        },
        'gradient_boosting': {
            'classifier__n_estimators': [50, 100, 200],
            'classifier__max_depth': [2, 3, 5],
            'classifier__learning_rate': [0.01, 0.05, 0.1, 0.2],
            'classifier__min_samples_leaf': [1, 3, 5]
        },
        'svm': {
            'classifier__C': [0.1, 1, 10, 100],
            'classifier__gamma': ['scale', 'auto', 0.01, 0.001],
            'classifier__class_weight': ['balanced', None],
            'classifier__probability': [True]
        }
    }

param_grids = get_param_grids()"""))

nb.cells.append(nbf.v4.new_markdown_cell("""## 5. Training, Tuning & Evaluasi"""))

nb.cells.append(nbf.v4.new_code_cell("""def evaluate_model(name, pipeline, X_train, y_train, X_val, y_val, X_test, y_test):
    pipeline.fit(X_train, y_train)
    y_val_proba = pipeline.predict_proba(X_val)[:, 1]
    y_test_proba = pipeline.predict_proba(X_test)[:, 1]

    # threshold tuning by validation F1
    best_f1, best_thresh = 0, 0.5
    for t in np.arange(0.1, 0.9, 0.05):
        score = f1_score(y_val, (y_val_proba >= t).astype(int))
        if score > best_f1:
            best_f1, best_thresh = score, t

    y_test_pred = (y_test_proba >= best_thresh).astype(int)
    metrics = {
        'model': name,
        'best_threshold': float(best_thresh),
        'val_roc_auc': roc_auc_score(y_val, y_val_proba),
        'val_pr_auc': average_precision_score(y_val, y_val_proba),
        'test_accuracy': np.mean(y_test_pred == y_test),
        'test_roc_auc': roc_auc_score(y_test, y_test_proba),
        'test_pr_auc': average_precision_score(y_test, y_test_proba),
        'test_f1': f1_score(y_test, y_test_pred)
    }

    print(f"\\n{'='*60}")
    print(f"MODEL: {name}")
    print(f"Best threshold: {best_thresh:.2f}")
    print("Test:", {k: round(v, 4) for k, v in metrics.items() if k.startswith('test_')})
    print(classification_report(y_test, y_test_pred, target_names=['Tidak', 'Hipertensi'], digits=4))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_test_pred, ax=axes[0], cmap='Blues', display_labels=['Tidak', 'Hipertensi'])
    axes[0].set_title('Confusion Matrix')
    RocCurveDisplay.from_predictions(y_test, y_test_proba, ax=axes[1], name=name)
    axes[1].plot([0,1],[0,1],'k--'); axes[1].set_title('ROC')
    PrecisionRecallDisplay.from_predictions(y_test, y_test_proba, ax=axes[2], name=name)
    axes[2].set_title('PR')
    plt.tight_layout(); plt.savefig(os.path.join(RESULTS_DIR, f'{name}_metrics.png'), dpi=150); plt.show()

    fig, ax = plt.subplots(figsize=(6,5))
    CalibrationDisplay.from_predictions(y_test, y_test_proba, ax=ax, name=name, n_bins=10)
    ax.set_title('Calibration'); plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{name}_calibration.png'), dpi=150); plt.show()
    return pipeline, metrics, best_thresh


def tune_model(name, model, param_grid, X_train, y_train, with_poly=False):
    pipeline = make_pipeline(model, with_poly=with_poly)
    search = RandomizedSearchCV(
        pipeline, param_grid, n_iter=20, scoring='roc_auc',
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE, n_jobs=-1
    )
    search.fit(X_train, y_train)
    print(f"[{name}] Best CV ROC-AUC: {search.best_score_:.4f}")
    print(f"[{name}] Best params: {search.best_params_}")
    return search.best_estimator_


trained = {}
thresholds = {}
metrics_list = []

# Base models
for name, model in base_models.items():
    fitted, metrics, thresh = evaluate_model(name, make_pipeline(model), X_train, y_train, X_val, y_val, X_test, y_test)
    trained[name] = fitted; thresholds[name] = thresh; metrics_list.append(metrics)

# Tuned models
tuned_specs = {
    'random_forest': RandomForestClassifier(random_state=RANDOM_STATE),
    'gradient_boosting': GradientBoostingClassifier(random_state=RANDOM_STATE),
    'svm': SVC(random_state=RANDOM_STATE),
    'logistic_regression_tuned': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
}
for name, model in tuned_specs.items():
    pg_key = name.replace('_tuned', '')
    tuned = tune_model(name, model, param_grids[pg_key], X_train, y_train)
    fitted, metrics, thresh = evaluate_model(name, tuned, X_train, y_train, X_val, y_val, X_test, y_test)
    trained[name] = fitted; thresholds[name] = thresh; metrics_list.append(metrics)

# Polynomial LR
poly_lr = tune_model('logistic_regression_poly', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                     param_grids['logistic_regression'], X_train, y_train, with_poly=True)
fitted, metrics, thresh = evaluate_model('logistic_regression_poly', poly_lr, X_train, y_train, X_val, y_val, X_test, y_test)
trained['logistic_regression_poly'] = fitted; thresholds['logistic_regression_poly'] = thresh; metrics_list.append(metrics)

sorted_models = sorted(metrics_list, key=lambda x: x['test_pr_auc'], reverse=True)
print("\\nModel ranking by test PR-AUC:")
for m in sorted_models:
    print(f"  {m['model']:30s} PR-AUC: {m['test_pr_auc']:.4f}  ROC-AUC: {m['test_roc_auc']:.4f}  F1: {m['test_f1']:.4f}")"""))

nb.cells.append(nbf.v4.new_markdown_cell("""## 6. Ensemble Soft Voting"""))

nb.cells.append(nbf.v4.new_code_cell("""top3_names = [m['model'] for m in sorted_models[:3]]
top3_models = {name: trained[name] for name in top3_names}
estimators = [(name, model) for name, model in top3_models.items()]
ensemble = VotingClassifier(estimators=estimators, voting='soft')
ensemble.fit(X_train, y_train)

val_ensemble_proba = ensemble.predict_proba(X_val)[:, 1]
test_ensemble_proba = ensemble.predict_proba(X_test)[:, 1]

best_f1, best_thresh = 0, 0.5
for t in np.arange(0.1, 0.9, 0.05):
    score = f1_score(y_val, (val_ensemble_proba >= t).astype(int))
    if score > best_f1:
        best_f1, best_thresh = score, t

y_test_pred = (test_ensemble_proba >= best_thresh).astype(int)
print(f"Ensemble threshold: {best_thresh:.2f}")
print(classification_report(y_test, y_test_pred, target_names=['Tidak', 'Hipertensi'], digits=4))

fig, ax = plt.subplots(figsize=(6,5))
CalibrationDisplay.from_predictions(y_test, test_ensemble_proba, ax=ax, name='ensemble', n_bins=10)
ax.set_title('Ensemble Calibration'); plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'ensemble_calibration.png'), dpi=150); plt.show()

ensemble_metrics = {
    'model': 'ensemble_soft',
    'best_threshold': float(best_thresh),
    'test_roc_auc': roc_auc_score(y_test, test_ensemble_proba),
    'test_pr_auc': average_precision_score(y_test, test_ensemble_proba),
    'test_f1': f1_score(y_test, y_test_pred)
}
metrics_list.append(ensemble_metrics)
trained['ensemble_soft'] = ensemble
thresholds['ensemble_soft'] = best_thresh

best = max(metrics_list, key=lambda x: x['test_f1'])
print(f"\\nBEST MODEL: {best['model']} | F1: {best['test_f1']:.4f} | PR-AUC: {best['test_pr_auc']:.4f}")"""))

nb.cells.append(nbf.v4.new_markdown_cell("""## 7. Save Model & Metadata"""))

nb.cells.append(nbf.v4.new_code_cell("""best_name = best['model']
best_pipeline = trained[best_name]
best_threshold = thresholds[best_name]

joblib.dump(best_pipeline, os.path.join(MODELS_DIR, 'risk_model_best_v2.joblib'))

metadata = {
    'features': BASE_FEATURES,
    'engineered_features': True,
    'target_rule': TARGET_BP_RULE,
    'best_model': best_name,
    'best_threshold': best_threshold,
    'all_metrics': metrics_list,
    'random_state': RANDOM_STATE,
    'n_train': int(len(X_train)), 'n_val': int(len(X_val)), 'n_test': int(len(X_test)),
    'train_pos_pct': float(y_train.mean()),
    'val_pos_pct': float(y_val.mean()),
    'test_pos_pct': float(y_test.mean()),
}
with open(os.path.join(MODELS_DIR, 'risk_model_metadata_v2.json'), 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"Saved: models/risk_model_best_v2.joblib")
print(f"Saved: models/risk_model_metadata_v2.json")"""))

nbf.write(nb, '4_Train_Risk_Model_v2.ipynb')
print("Notebook saved: 4_Train_Risk_Model_v2.ipynb")
