#!/usr/bin/env python3
"""
predict_single.py
Inference untuk model tunggal prediksi hipertensi.
Menggunakan semua fitur: demografi, gaya hidup, tekanan darah + fitur turunan.
"""
import argparse
import json
import os
import joblib
import pandas as pd

MODEL_PATH = 'models/single_risk_model.joblib'
METADATA_PATH = 'models/single_risk_model_metadata.json'


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}. Jalankan train_single_model.py dulu.")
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


def bp_category(sys, dia):
    if sys >= 180 or dia >= 120:
        return 'Krisis hipertensi'
    elif sys >= 140 or dia >= 90:
        return 'Hipertensi'
    elif sys >= 130 or dia >= 80:
        return 'Hipertensi tahap 1'
    elif sys >= 120 and dia < 80:
        return 'Elevasi'
    else:
        return 'Normal'


def risk_band(prob):
    if prob < 0.25:
        return 'Rendah'
    elif prob < 0.60:
        return 'Sedang'
    else:
        return 'Tinggi'


def predict(model, data, threshold):
    df = pd.DataFrame([data])
    proba = model.predict_proba(df)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        'prob_hipertensi': float(proba[0]),
        'pred_label': int(pred[0]),
        'pred_text': 'Hipertensi' if pred[0] == 1 else 'Tidak Hipertensi',
        'risk_band': risk_band(prob=proba[0]),
        'bp_category': bp_category(data['tekanan_darah_sistolik'], data['tekanan_darah_diastolik']),
        'threshold': threshold,
        'input': data
    }


def main():
    parser = argparse.ArgumentParser(description='Prediksi hipertensi - model tunggal')
    parser.add_argument('--usia', type=float, default=None)
    parser.add_argument('--jenis_kelamin', type=str, default=None)
    parser.add_argument('--sistolik', '--tekanan_darah_sistolik', dest='tekanan_darah_sistolik', type=float, default=None)
    parser.add_argument('--diastolik', '--tekanan_darah_diastolik', dest='tekanan_darah_diastolik', type=float, default=None)
    parser.add_argument('--bmi', '--indeks_masa_tubuh', dest='indeks_masa_tubuh', type=str, default=None)
    parser.add_argument('--merokok', '--kebiasaan_merokok', dest='kebiasaan_merokok', type=str, default=None)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--json', type=str, default=None)
    args = parser.parse_args()

    if args.json:
        data = json.loads(args.json)
    else:
        required = {
            'usia': args.usia, 'jenis_kelamin': args.jenis_kelamin,
            'tekanan_darah_sistolik': args.tekanan_darah_sistolik,
            'tekanan_darah_diastolik': args.tekanan_darah_diastolik,
            'indeks_masa_tubuh': args.indeks_masa_tubuh,
            'kebiasaan_merokok': args.kebiasaan_merokok
        }
        missing = [k for k, v in required.items() if v is None]
        if missing:
            parser.error(f"Missing required arguments: {', '.join(missing)}")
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
