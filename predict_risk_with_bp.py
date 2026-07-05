#!/usr/bin/env python3
"""
predict_risk_with_bp.py
Inference model hipertensi DENGAN tekanan darah sebagai fitur input.

Usage:
    python predict_risk_with_bp.py --usia 55 --jenis_kelamin LK \
        --sistolik 146 --diastolik 76 --bmi 24.5 --merokok 0
"""
import argparse
import json
import os
import joblib
import pandas as pd

MODEL_PATH = 'models/risk_model_with_bp.joblib'
METADATA_PATH = 'models/risk_model_with_bp_metadata.json'


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}. Jalankan train_risk_model_with_bp.py dulu.")
    model = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, 'r') as f:
        metadata = json.load(f)
    return model, metadata


def normalize_input(data):
    jk = data['jenis_kelamin']
    data['jenis_kelamin'] = 'LK' if jk in [0, '0', 'LK'] else 'PR'
    data['kebiasaan_merokok'] = int(data['kebiasaan_merokok'])
    data['usia'] = float(data['usia'])
    data['tekanan_darah_sistolik'] = float(data['tekanan_darah_sistolik'])
    data['tekanan_darah_diastolik'] = float(data['tekanan_darah_diastolik'])
    data['indeks_masa_tubuh'] = float(str(data['indeks_masa_tubuh']).replace(',', '.'))
    return data


def validate_input(data):
    errors = []
    if not (18 <= data['usia'] <= 100):
        errors.append("usia harus 18-100")
    if not (70 <= data['tekanan_darah_sistolik'] <= 250):
        errors.append("sistolik harus 70-250")
    if not (40 <= data['tekanan_darah_diastolik'] <= 150):
        errors.append("diastolik harus 40-150")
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
    parser = argparse.ArgumentParser(description='Prediksi hipertensi dengan tekanan darah')
    parser.add_argument('--usia', type=float, required=True)
    parser.add_argument('--jenis_kelamin', type=str, required=True)
    parser.add_argument('--sistolik', '--tekanan_darah_sistolik', dest='tekanan_darah_sistolik', type=float, required=True)
    parser.add_argument('--diastolik', '--tekanan_darah_diastolik', dest='tekanan_darah_diastolik', type=float, required=True)
    parser.add_argument('--bmi', '--indeks_masa_tubuh', dest='indeks_masa_tubuh', type=str, required=True)
    parser.add_argument('--merokok', '--kebiasaan_merokok', dest='kebiasaan_merokok', type=str, required=True)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--json', type=str, default=None)
    args = parser.parse_args()

    if args.json:
        data = json.loads(args.json)
    else:
        data = {
            'usia': args.usia,
            'jenis_kelamin': args.jenis_kelamin,
            'tekanan_darah_sistolik': args.tekanan_darah_sistolik,
            'tekanan_darah_diastolik': args.tekanan_darah_diastolik,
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
