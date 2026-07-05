# update_database.py
import sqlite3

print("="*60)
print("📊 UPDATE DATABASE - TAMBAH KOLOM BARU")
print("="*60)

conn = sqlite3.connect('database.db')
cursor = conn.cursor()

# 1. Cek struktur tabel saat ini
cursor.execute("PRAGMA table_info(riwayat_prediksi)")
columns = cursor.fetchall()
print("\n📋 Struktur tabel saat ini:")
for col in columns:
    print(f"  - {col[1]} ({col[2]})")

# 2. Tambahkan kolom baru
print("\n🔄 Menambahkan kolom baru...")

try:
    cursor.execute("ALTER TABLE riwayat_prediksi ADD COLUMN jenis_kelamin INTEGER")
    print("✅ Kolom 'jenis_kelamin' ditambahkan")
except Exception as e:
    print(f"⚠️ Kolom 'jenis_kelamin' sudah ada atau error: {e}")

try:
    cursor.execute("ALTER TABLE riwayat_prediksi ADD COLUMN kebiasaan_merokok INTEGER")
    print("✅ Kolom 'kebiasaan_merokok' ditambahkan")
except Exception as e:
    print(f"⚠️ Kolom 'kebiasaan_merokok' sudah ada atau error: {e}")

# 3. Update data lama dengan nilai default
print("\n🔄 Mengupdate data lama...")
cursor.execute("UPDATE riwayat_prediksi SET jenis_kelamin = 0 WHERE jenis_kelamin IS NULL")
cursor.execute("UPDATE riwayat_prediksi SET kebiasaan_merokok = 0 WHERE kebiasaan_merokok IS NULL")
print("✅ Data lama diupdate (default: 0)")

# 4. Cek struktur tabel setelah update
cursor.execute("PRAGMA table_info(riwayat_prediksi)")
columns = cursor.fetchall()
print("\n📋 Struktur tabel setelah update:")
for col in columns:
    print(f"  - {col[1]} ({col[2]})")

conn.commit()
conn.close()

print("\n" + "="*60)
print("🎉 UPDATE DATABASE SELESAI!")
print("="*60)