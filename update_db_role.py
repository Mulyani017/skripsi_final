# update_db_role.py
import sqlite3

conn = sqlite3.connect('database.db')
cursor = conn.cursor()

# Tambahkan kolom role
try:
    cursor.execute("ALTER TABLE riwayat_prediksi ADD COLUMN role TEXT DEFAULT 'user'")
    print("✅ Kolom 'role' berhasil ditambahkan!")
except Exception as e:
    print(f"⚠️ Error: {e}")

conn.commit()
conn.close()
print("✅ Update selesai!")