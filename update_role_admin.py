# update_role_admin.py
import sqlite3

conn = sqlite3.connect('database.db')
cursor = conn.cursor()

# Update data admin (ID 1-7)
cursor.execute("UPDATE riwayat_prediksi SET role = 'admin' WHERE id IN (1,2,3,4,5,6,7)")
conn.commit()

# Cek hasil
cursor.execute("SELECT id, role FROM riwayat_prediksi")
data = cursor.fetchall()
print("📋 Data setelah update:")
for row in data:
    print(f"  ID: {row[0]}, Role: {row[1]}")

conn.close()
print("✅ Data admin berhasil diupdate!")