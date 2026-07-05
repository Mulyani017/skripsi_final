# fix_all_preprocessors.py
import pickle
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

print("="*70)
print("🔄 MEMBUAT ULANG SCALER DAN LABEL ENCODER")
print("="*70)

# 1. Buat Scaler dari data training
print("\n📦 1. Membuat Scaler...")
X_train = pd.read_csv('X_train.csv')
scaler = StandardScaler()
scaler.fit(X_train)

with open('scaler_hipertensi.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("✅ Scaler saved: scaler_hipertensi.pkl")

# 2. Buat Label Encoder
print("\n📦 2. Membuat Label Encoder...")
le = LabelEncoder()
le.classes_ = np.array(['Tidak Positif', 'Positif'])

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)
print("✅ Label encoder saved: label_encoder.pkl")
print(f"📋 Classes: {le.classes_}")

print("\n" + "="*70)
print("🎉 SEMUA PREPROCESSOR TELAH DIPERBAIKI!")
print("="*70)