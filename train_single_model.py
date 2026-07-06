#!/usr/bin/env python3
"""
train_single_model.py
Single hypertension prediction model that combines:
- Demographics: age, gender
- Lifestyle: BMI, smoking
- Blood pressure: systolic, diastolic + clinically derived features
- Interactions between BP and risk factors

Model: regularized Logistic Regression (L2)
- Strong regularization prevents overfitting to BP thresholds
- Uses all features so predictions are modulated by age/BMI/smoking/gender
- Calibrated probabilities via isotonic regression

Output:
- models/single_risk_model.joblib
- models/single_risk_model_metadata.json
- results_single_model/ plots and coefficients
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.metrics import (
    classification_report, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
    RocCurveDisplay, PrecisionRecallDisplay, ConfusionMatrixDisplay
)
import joblib
from feature_engineer import SingleModelFeatureEngineer

warnings.filterwarnings('ignore')

RANDOM_STATE = 42
RESULTS_DIR = 'results_single_model'
MODELS_DIR = 'models'


def load_and_clean():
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

    df['hipertensi'] = (
        (df['tekanan_darah_sistolik'] >= 140) |
        (df['tekanan_darah_diastolik'] >= 90)
    ).astype(int)

    df = df.dropna().drop_duplicates()
    return df


def build_preprocessor():
    numeric_features = [
        'usia', 'tekanan_darah_sistolik', 'tekanan_darah_diastolik',
        'indeks_masa_tubuh', 'kebiasaan_merokok',
        'pulse_pressure', 'mean_arterial_pressure',
        'sistolik_x_usia', 'sistolik_x_bmi', 'sistolik_x_merokok',
        'diastolik_x_usia', 'diastolik_x_bmi'
    ]
    categorical_features = ['jenis_kelamin', 'bmi_category', 'age_group']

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
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )
    return preprocessor


def train_model(X_train, y_train):
    """Train regularized Logistic Regression."""
    preprocessor = build_preprocessor()
    base = LogisticRegression(max_iter=2000, C=0.5, class_weight='balanced', random_state=RANDOM_STATE)
    pipeline = Pipeline([
        ('engineer', SingleModelFeatureEngineer()),
        ('preprocessor', preprocessor),
        ('classifier', base)
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


def evaluate(name, model, X_val, y_val, X_test, y_test):
    # Calibrate on validation set
    calibrated = CalibratedClassifierCV(model, method='isotonic', cv='prefit')
    calibrated.fit(X_val, y_val)

    y_val_proba = calibrated.predict_proba(X_val)[:, 1]
    y_test_proba = calibrated.predict_proba(X_test)[:, 1]

    # Tune threshold on validation F1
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
        'test_accuracy': float(np.mean(y_test_pred == y_test)),
        'test_roc_auc': roc_auc_score(y_test, y_test_proba),
        'test_pr_auc': average_precision_score(y_test, y_test_proba),
        'test_f1': f1_score(y_test, y_test_pred),
        'test_brier': brier_score_loss(y_test, y_test_proba)
    }

    print(f"\n{'='*60}")
    print(f"MODEL: {name}")
    print(f"Best threshold (val F1): {best_thresh:.2f}")
    print("Validation:", {k: round(v, 4) for k, v in metrics.items() if k.startswith('val_')})
    print("Test      :", {k: round(v, 4) for k, v in metrics.items() if k.startswith('test_')})
    print("\nTest Classification Report:")
    print(classification_report(y_test, y_test_pred, target_names=['Tidak', 'Hipertensi'], digits=4))

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ConfusionMatrixDisplay.from_predictions(y_test, y_test_pred, ax=axes[0], cmap='Blues', display_labels=['Tidak', 'Hipertensi'])
    axes[0].set_title('Confusion Matrix')
    RocCurveDisplay.from_predictions(y_test, y_test_proba, ax=axes[1], name=name)
    axes[1].plot([0, 1], [0, 1], 'k--')
    axes[1].set_title('ROC')
    PrecisionRecallDisplay.from_predictions(y_test, y_test_proba, ax=axes[2], name=name)
    axes[2].set_title('PR')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{name}_metrics.png'), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 5))
    CalibrationDisplay.from_predictions(y_test, y_test_proba, ax=ax, name=name, n_bins=10)
    ax.set_title('Calibration')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, f'{name}_calibration.png'), dpi=150)
    plt.close()

    return calibrated, metrics, best_thresh


def plot_coefficients(model, title, filename):
    """Plot top positive/negative coefficients."""
    lr = model.named_steps['classifier']
    preprocessor = model.named_steps['preprocessor']
    feature_names = list(preprocessor.get_feature_names_out())
    coefs = lr.coef_[0]

    df_coef = pd.DataFrame({'feature': feature_names, 'coef': coefs})
    df_coef['abs_coef'] = df_coef['coef'].abs()
    df_coef = df_coef.sort_values('abs_coef', ascending=True).tail(15)

    colors = ['green' if c < 0 else 'red' for c in df_coef['coef']]
    plt.figure(figsize=(8, 7))
    plt.barh(df_coef['feature'], df_coef['coef'], color=colors, alpha=0.7)
    plt.title(title)
    plt.xlabel('Log-odds coefficient')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename), dpi=150)
    plt.close()

    print("\nTop 15 coefficients (by absolute value):")
    for _, row in df_coef.iterrows():
        print(f"  {row['feature']:40s}: {row['coef']:8.4f}")
    return df_coef


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    df = load_and_clean()
    print(f"Total cleaned rows: {len(df)}")
    print(f"Hypertension prevalence: {df['hipertensi'].mean()*100:.2f}%")

    base_features = ['usia', 'jenis_kelamin', 'tekanan_darah_sistolik', 'tekanan_darah_diastolik', 'indeks_masa_tubuh', 'kebiasaan_merokok']
    X = df[base_features]
    y = df['hipertensi']

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=RANDOM_STATE
    )

    print(f"\nTrain: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    print("\nTraining regularized Logistic Regression...")
    model = train_model(X_train, y_train)

    calibrated, metrics, threshold = evaluate('single_logistic', model, X_val, y_val, X_test, y_test)
    coef_df = plot_coefficients(model, 'Coefficients - Single Model', 'coefficients.png')

    # Save model
    joblib.dump(calibrated, os.path.join(MODELS_DIR, 'single_risk_model.joblib'))

    metadata = {
        'model_type': 'single_risk_model',
        'description': 'Model tunggal prediksi hipertensi dengan regularisasi, fitur turunan klinis, dan interaksi BP × faktor risiko. Probabilitas well-calibrated; model mempertimbangkan tekanan darah BERSAMA faktor risiko lain.',
        'base_features': base_features,
        'engineered_features': True,
        'target_rule': 'sistolik >= 140 OR diastolik >= 90',
        'best_threshold': threshold,
        'metrics': metrics,
        'top_coefficients': coef_df.tail(15).to_dict('records'),
        'random_state': RANDOM_STATE,
        'n_train': int(len(X_train)),
        'n_val': int(len(X_val)),
        'n_test': int(len(X_test)),
    }
    with open(os.path.join(MODELS_DIR, 'single_risk_model_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved: models/single_risk_model.joblib")
    print(f"Saved: models/single_risk_model_metadata.json")
    print(f"\nFinal test ROC-AUC: {metrics['test_roc_auc']:.4f} | F1: {metrics['test_f1']:.4f} | Brier: {metrics['test_brier']:.4f}")


if __name__ == '__main__':
    main()
