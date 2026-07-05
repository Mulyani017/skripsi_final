import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder

print("🔄 Membuat label encoder baru...")

# Buat label encoder dengan kelas yang benar
le = LabelEncoder()
le.classes_ = np.array(['Tidak Positif', 'Positif'])

# Simpan
with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("✅ Label encoder berhasil dibuat!")
print(f"📋 Classes: {le.classes_}")
print(f"📋 0 -> '{le.inverse_transform([0])[0]}'")
print(f"📋 1 -> '{le.inverse_transform([1])[0]}'")