#!/usr/bin/env python3
"""
predict_risk.py
Script inference untuk model prediksi risiko hipertensi tanpa tekanan darah.

Usage:
    python predict_risk.py --usia 55 --jenis_kelamin LK --bmi 24.5 --merokok 0
    python predict_risk.py --json '{"usia":55,"jenis_kelamin":"LK","indeks_masa_tubuh":24.5,"kebiasaan_merokok":0}'
"""
import argparse
import json
import joblib
import numpy as np
import pandas as pd
import os

MODEL_PATH = 'models/risk_model_best.joblib'
CALIBRATED_MODEL_PATH = 'models/risk_model_best_calibrated.joblib'
METADATA_PATH = 'models/risk_model_metadata.json'


def load_model(model_path=MODEL_PATH, metadata_path=METADATA_PATH):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model tidak ditemukan: {model_path}. Jalankan train_risk_model.py dulu.")
    model = joblib.load(model_path)
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    return model, metadata


def load_calibrated_model():
    if not os.path.exists(CALIBRATED_MODEL_PATH):
        raise FileNotFoundError(f"Model kalibrasi tidak ditemukan: {CALIBRATED_MODEL_PATH}")
    return joblib.load(CALIBRATED_MODEL_PATH)


def validate_input(data):
    """Validasi range input klinis."""
    errors = []
    if not (18 <= data['usia'] <= 100):
        errors.append("usia harus antara 18-100")
    if data['jenis_kelamin'] not in ['LK', 'PR', 0, 1, '0', '1']:
        errors.append("jenis_kelamin harus LK/PR atau 0/1")
    if not (10 <= data['indeks_masa_tubuh'] <= 60):
        errors.append("BMI harus antara 10-60")
    if data['kebiasaan_merokok'] not in [0, 1, '0', '1']:
        errors.append("kebiasaan_merokok harus 0 atau 1")
    if errors:
        raise ValueError("; ".join(errors))


def normalize_input(data):
    """Normalisasi jenis_kelamin ke LK/PR dan rokok ke int."""
    jk = data['jenis_kelamin']
    if jk in [0, '0', 'LK']:
        data['jenis_kelamin'] = 'LK'
    else:
        data['jenis_kelamin'] = 'PR'
    data['kebiasaan_merokok'] = int(data['kebiasaan_merokok'])
    data['usia'] = float(data['usia'])
    data['indeks_masa_tubuh'] = float(str(data['indeks_masa_tubuh']).replace(',', '.'))
    return data


def predict(model, data, threshold=0.5):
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
    parser = argparse.ArgumentParser(description='Prediksi risiko hipertensi tanpa tekanan darah')
    parser.add_argument('--usia', type=float, required=True)
    parser.add_argument('--jenis_kelamin', type=str, required=True)
    parser.add_argument('--bmi', '--indeks_masa_tubuh', dest='indeks_masa_tubuh', type=str, required=True)
    parser.add_argument('--merokok', '--kebiasaan_merokok', dest='kebiasaan_merokok', type=str, required=True)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--calibrated', action='store_true', help='Gunakan model kalibrasi (isotonic/sigmoid)')
    parser.add_argument('--json', type=str, default=None, help='Input sebagai JSON string')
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

    if args.calibrated:
        model = load_calibrated_model()
    else:
        model, metadata = load_model()
    result = predict(model, data, threshold=args.threshold)

    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
