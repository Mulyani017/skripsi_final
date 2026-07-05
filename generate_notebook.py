#!/usr/bin/env python3
"""Generate 4_Train_Risk_Model.ipynb from train_risk_model.py sections."""
import nbformat as nbf

nb = nbf.v4.new_notebook()

# --- Markdown: intro ---
nb.cells.append(nbf.v4.new_markdown_cell("""# 4. Training Model Prediksi Risiko Hipertensi (Tanpa Tekanan Darah)

## Tujuan
Membangun model prediksi risiko hipertensi yang **tidak menggunakan tekanan darah sebagai fitur input**.

## Mengapa menghapus tekanan darah?
Di notebook sebelumnya, label `hipertensi` didefinisikan langsung dari threshold tekanan darah:
```python
hipertensi = (sistolik >= 140) | (diastolik >= 90)
```
Padahal tekanan darah juga menjadi fitur input. Ini disebut **target leakage**: model "belajar" mendeteksi threshold yang sudah diberikan kepadanya, bukan memprediksi risiko dari faktor-faktor klinis lainnya. Akibatnya akurasi tinggi (97%) tapi tidak klinis bermakna.

## Metodologi
- **Fitur input:** `usia`, `jenis_kelamin`, `indeks_masa_tubuh`, `kebiasaan_merokok`
- **Label:** masih dibuat dari aturan BP sebagai *proxy diagnosis* (karena dataset belum ada label gold-standard dokter)
- **Split:** train / validation / test stratified **sebelum** preprocessing
- **Preprocessing:** imputasi + scaling hanya di-fit pada training set
- **Imbalance:** SMOTE hanya di training set
- **Model:** Logistic Regression, Random Forest, Gradient Boosting, MLP
- **Evaluasi:** accuracy, ROC-AUC, PR-AUC, confusion matrix, classification report, calibration plot
"""))

# --- Code: imports ---
nb.cells.append(nbf.v4.new_code_cell("""import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, average_precision_score,
    RocCurveDisplay, PrecisionRecallDisplay,
    ConfusionMatrixDisplay, make_scorer
)
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import joblib

warnings.filterwarnings('ignore')

RANDOM_STATE = 42
TARGET_BP_RULE = "sistolik >= 140 OR diastolik >= 90"
FEATURES = ['usia', 'jenis_kelamin', 'indeks_masa_tubuh', 'kebiasaan_merokok']
NUMERIC_FEATURES = ['usia', 'indeks_masa_tubuh', 'kebiasaan_merokok']
CATEGORICAL_FEATURES = ['jenis_kelamin']
LABEL = 'hipertensi'

RESULTS_DIR = 'results_risk_model'
MODELS_DIR = 'models'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)"""))

# --- Markdown: data ---
nb.cells.append(nbf.v4.new_markdown_cell("""## 1. Load & Clean Data

Gabungkan 3 sumber data:
- `dataset_hipertensi.csv` (Kaggle)
- `dataset_hipertensi_rs.csv` (RS clean)
- `data_puskesmas_muara_satu.csv` (RS raw)

Cleaning:
- Standardisasi desimal koma pada BMI
- Validasi range klinis
- Buat label dari aturan BP
- Hapus duplikat"""))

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
    n_initial = len(df)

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

    df = df[FEATURES + [LABEL] + ['source']].copy()
    df = df.dropna().drop_duplicates()

    print(f"Initial rows: {n_initial}")
    print(f"Final rows: {len(df)}")
    print(f"\\nSource distribution:\\n{df['source'].value_counts()}")
    print(f"\\nLabel distribution:\\n{df[LABEL].value_counts()}")
    print(f"\\nLabel %:\\n{df[LABEL].value_counts(normalize=True).round(4)}")
    return df

df = load_and_clean()"""))

# --- Markdown: split ---
nb.cells.append(nbf.v4.new_markdown_cell("""## 2. Train / Validation / Test Split

Split dilakukan **sebelum** preprocessing untuk menghindari data leakage."""))

nb.cells.append(nbf.v4.new_code_cell("""X = df[FEATURES]
y = df[LABEL]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
)

print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
print(f"Train pos%: {y_train.mean()*100:.2f} | Val pos%: {y_val.mean()*100:.2f} | Test pos%: {y_test.mean()*100:.2f}")"""))

# --- Markdown: pipeline ---
nb.cells.append(nbf.v4.new_markdown_cell("""## 3. Pipeline Preprocessing & Model

- Numeric: impute median + StandardScaler
- Categorical: impute modus + OneHotEncoder
- SMOTE hanya pada training set
"""))

nb.cells.append(nbf.v4.new_code_cell("""def build_preprocessor():
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, NUMERIC_FEATURES),
            ('cat', categorical_transformer, CATEGORICAL_FEATURES)
        ]
    )
    return preprocessor

def make_pipeline(model):
    preprocessor = build_preprocessor()
    pipeline = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote', SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
        ('classifier', model)
    ])
    return pipeline

def get_models(y_train):
    neg, pos = np.bincount(y_train)
    scale_pos_weight = neg / pos if pos > 0 else 1.0
    return {
        'logistic_regression': LogisticRegression(
            max_iter=1000, class_weight='balanced', random_state=RANDOM_STATE),
        'random_forest': RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=5,
            class_weight='balanced', random_state=RANDOM_STATE),
        'gradient_boosting': GradientBoostingClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.1, random_state=RANDOM_STATE),
        'mlp': MLPClassifier(
            hidden_layer_sizes=(16, 8), activation='relu', solver='adam',
            early_stopping=True, validation_fraction=0.15, max_iter=500, random_state=RANDOM_STATE)
    }

models = get_models(y_train)
print("Models:", list(models.keys()))"""))

# --- Markdown: training ---
nb.cells.append(nbf.v4.new_markdown_cell("""## 4. Training, Cross-Validation & Evaluasi"""))

nb.cells.append(nbf.v4.new_code_cell("""def evaluate_model(name, pipeline, X_train, y_train, X_val, y_val, X_test, y_test):
    pipeline.fit(X_train, y_train)

    y_val_proba = pipeline.predict_proba(X_val)[:, 1]
    y_val_pred = pipeline.predict(X_val)
    y_test_proba = pipeline.predict_proba(X_test)[:, 1]
    y_test_pred = pipeline.predict(X_test)

    metrics = {
        'model': name,
        'val_accuracy': np.mean(y_val_pred == y_val),
        'val_roc_auc': roc_auc_score(y_val, y_val_proba),
        'val_pr_auc': average_precision_score(y_val, y_val_proba),
        'test_accuracy': np.mean(y_test_pred == y_test),
        'test_roc_auc': roc_auc_score(y_test, y_test_proba),
        'test_pr_auc': average_precision_score(y_test, y_test_proba),
    }

    print(f"\\n{'='*60}")
    print(f"MODEL: {name}")
    print(f"{'='*60}")
    print("Validation:", {k: round(v, 4) for k, v in metrics.items() if k.startswith('val_')})
    print("Test      :", {k: round(v, 4) for k, v in metrics.items() if k.startswith('test_')})
    print("\\nTest Classification Report:")
    print(classification_report(
        y_test, y_test_pred,
        target_names=['Tidak Hipertensi', 'Hipertensi'], digits=4
    ))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_test_pred, ax=axes[0], cmap='Blues',
        display_labels=['Tidak', 'Hipertensi']
    )
    axes[0].set_title(f'{name} - Confusion Matrix')
    RocCurveDisplay.from_predictions(y_test, y_test_proba, ax=axes[1], name=name)
    axes[1].plot([0, 1], [0, 1], 'k--')
    axes[1].set_title('ROC Curve')
    PrecisionRecallDisplay.from_predictions(y_test, y_test_proba, ax=axes[2], name=name)
    axes[2].set_title('Precision-Recall Curve')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{name}_metrics.png'), dpi=150)
    plt.show()

    fig, ax = plt.subplots(figsize=(6, 5))
    CalibrationDisplay.from_predictions(y_test, y_test_proba, ax=ax, name=name, n_bins=10)
    ax.set_title(f'{name} - Calibration Plot')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{name}_calibration.png'), dpi=150)
    plt.show()

    return pipeline, metrics

def cross_validate_model(name, pipeline, X_train, y_train):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        'roc_auc': 'roc_auc',
        'pr_auc': make_scorer(average_precision_score, response_method='predict_proba'),
        'accuracy': 'accuracy', 'f1': 'f1'
    }
    scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    print(f"\\n5-Fold CV for {name}:")
    for k in scoring.keys():
        print(f"  {k:12s}: {scores[f'test_{k}'].mean():.4f} (+/- {scores[f'test_{k}'].std():.4f})")
    return scores

trained = {}
metrics_list = []
for name, model in models.items():
    pipeline = make_pipeline(model)
    cross_validate_model(name, pipeline, X_train, y_train)
    fitted, metrics = evaluate_model(name, pipeline, X_train, y_train, X_val, y_val, X_test, y_test)
    trained[name] = fitted
    metrics_list.append(metrics)

best = max(metrics_list, key=lambda x: x['test_pr_auc'])
best_name = best['model']
print(f"\\nBEST MODEL (by test PR-AUC): {best_name}")"""))

# --- Markdown: feature importance ---
nb.cells.append(nbf.v4.new_markdown_cell("""## 5. Feature Importance Model Terbaik"""))

nb.cells.append(nbf.v4.new_code_cell("""best_pipeline = trained[best_name]
classifier = best_pipeline.named_steps['classifier']
preprocessor = best_pipeline.named_steps['preprocessor']
feature_names = preprocessor.get_feature_names_out()

if hasattr(classifier, 'coef_'):
    importance = classifier.coef_.flatten()
elif hasattr(classifier, 'feature_importances_'):
    importance = classifier.feature_importances_

importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importance
}).sort_values('importance', key=lambda x: np.abs(x), ascending=False)

plt.figure(figsize=(8, 5))
colors = ['green' if v >= 0 else 'red' for v in importance_df['importance']]
plt.barh(importance_df['feature'], importance_df['importance'], color=colors)
plt.axvline(0, color='black', linewidth=0.8)
plt.xlabel('Coefficient / Importance')
plt.title(f'{best_name} - Feature Importance')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, f'{best_name}_feature_importance.png'), dpi=150)
plt.show()
print(importance_df.to_string(index=False))"""))

# --- Markdown: calibration ---
nb.cells.append(nbf.v4.new_markdown_cell("""## 6. Kalibrasi Probabilitas

Kalibrasi model terbaik dengan Platt scaling & isotonic regression pada validation set."""))

nb.cells.append(nbf.v4.new_code_cell("""def calibrate_and_save(best_pipeline, X_val, y_val, X_test, y_test):
    print(f"\\nCALIBRATING BEST MODEL: {best_name}")
    results = {}
    for method in ['sigmoid', 'isotonic']:
        calibrated = CalibratedClassifierCV(best_pipeline, method=method, cv='prefit')
        calibrated.fit(X_val, y_val)
        y_test_proba_cal = calibrated.predict_proba(X_test)[:, 1]
        y_test_pred_cal = calibrated.predict(X_test)
        acc = np.mean(y_test_pred_cal == y_test)
        roc = roc_auc_score(y_test, y_test_proba_cal)
        pr = average_precision_score(y_test, y_test_proba_cal)
        results[method] = {'model': calibrated, 'accuracy': acc, 'roc_auc': roc, 'pr_auc': pr}
        print(f"[{method}] Accuracy: {acc:.4f}, ROC-AUC: {roc:.4f}, PR-AUC: {pr:.4f}")

    best_method = max(results, key=lambda m: results[m]['roc_auc'])
    calibrated = results[best_method]['model']
    print(f"Best calibration method: {best_method}")

    fig, ax = plt.subplots(figsize=(6, 5))
    CalibrationDisplay.from_predictions(
        y_test, calibrated.predict_proba(X_test)[:, 1],
        ax=ax, name=f'calibrated ({best_method})', n_bins=10
    )
    ax.set_title('Calibration Plot - Calibrated Best Model')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'best_calibrated_calibration.png'), dpi=150)
    plt.show()
    return calibrated, best_method

calibrated, best_cal_method = calibrate_and_save(best_pipeline, X_val, y_val, X_test, y_test)"""))

# --- Markdown: save ---
nb.cells.append(nbf.v4.new_markdown_cell("""## 7. Simpan Model & Metadata"""))

nb.cells.append(nbf.v4.new_code_cell("""joblib.dump(best_pipeline, os.path.join(MODELS_DIR, 'risk_model_best.joblib'))
joblib.dump(calibrated, os.path.join(MODELS_DIR, 'risk_model_best_calibrated.joblib'))

metadata = {
    'features': FEATURES,
    'numeric_features': NUMERIC_FEATURES,
    'categorical_features': CATEGORICAL_FEATURES,
    'target_rule': TARGET_BP_RULE,
    'best_model': best_name,
    'best_calibration_method': best_cal_method,
    'all_metrics': metrics_list,
    'random_state': RANDOM_STATE,
    'n_train': int(len(X_train)),
    'n_val': int(len(X_val)),
    'n_test': int(len(X_test)),
    'train_pos_pct': float(y_train.mean()),
    'val_pos_pct': float(y_val.mean()),
    'test_pos_pct': float(y_test.mean()),
}
with open(os.path.join(MODELS_DIR, 'risk_model_metadata.json'), 'w') as f:
    json.dump(metadata, f, indent=2)

print("Saved:")
print(f"  {MODELS_DIR}/risk_model_best.joblib")
print(f"  {MODELS_DIR}/risk_model_best_calibrated.joblib")
print(f"  {MODELS_DIR}/risk_model_metadata.json")"""))

# Write notebook
nbf.write(nb, '4_Train_Risk_Model.ipynb')
print("Notebook saved: 4_Train_Risk_Model.ipynb")
