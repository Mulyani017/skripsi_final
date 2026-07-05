#!/usr/bin/env python3
"""
predict_risk_v2.py
Inference untuk model risiko hipertensi v2 (dengan feature engineering).

Usage:
    python predict_risk_v2.py --usia 55 --jenis_kelamin LK --bmi 24.5 --merokok 0
"""
import argparse
import json
import os
import joblib
import pandas as pd
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feature_engineer import FeatureEngineer

MODEL_PATH = 'models/risk_model_best_v2.joblib'
METADATA_PATH = 'models/risk_model_metadata_v2.json'


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}. Jalankan train_risk_model_v2.py dulu.")
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, 'r') as f:
        metadata = json.load(f)
    return model, metadata


def normalize_input(data):
    jk = data['jenis_kelamin']
    data['jenis_kelamin'] = 'LK' if jk in [0, '0', 'LK'] else 'PR'
    data['kebiasaan_merokok'] = int(data['kebiasaan_merokok'])
    data['usia'] = float(data['usia'])
    data['indeks_masa_tubuh'] = float(str(data['indeks_masa_tubuh']).replace(',', '.'))
    return data


def validate_input(data):
    errors = []
    if not (18 <= data['usia'] <= 100):
        errors.append("usia harus 18-100")
    if not (10 <= data['indeks_masa_tubuh'] <= 60):
        errors.append("BMI harus 10-60")
    if data['kebiasaan_merokok'] not in [0, 1]:
        errors.append("merokok harus 0/1")
    if errors:
        raise ValueError("; ".join(errors))


def predict(model, data, threshold):
    df = pd.DataFrame([data])
    proba = model.predict_proba(df)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        'prob_hipertensi': float(proba[0]),
        'pred_label': int(pred[0]),
        'pred_text': 'Hipertensi' if pred[0] == 1 else 'Tidak Hipertensi',
        'threshold': threshold,
        'input': data
    }


def main():
    parser = argparse.ArgumentParser(description='Prediksi risiko hipertensi - model v2')
    parser.add_argument('--usia', type=float, required=True)
    parser.add_argument('--jenis_kelamin', type=str, required=True)
    parser.add_argument('--bmi', '--indeks_masa_tubuh', dest='indeks_masa_tubuh', type=str, required=True)
    parser.add_argument('--merokok', '--kebiasaan_merokok', dest='kebiasaan_merokok', type=str, required=True)
    parser.add_argument('--threshold', type=float, default=None, help='Override threshold dari metadata')
    parser.add_argument('--json', type=str, default=None)
    args = parser.parse_args()

    if args.json:
        data = json.loads(args.json)
    else:
        data = {
            'usia': args.usia,
            'jenis_kelamin': args.jenis_kelamin,
            'indeks_masa_tubuh': args.indeks_masa_tubuh,
            'kebiasaan_merokok': args.kebiasaan_merokok,
        }

    data = normalize_input(data)
    validate_input(data)

    model, metadata = load_model()
    threshold = args.threshold if args.threshold is not None else metadata.get('best_threshold', 0.5)
    result = predict(model, data, threshold)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
