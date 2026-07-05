# create_users_table.py
import sqlite3

conn = sqlite3.connect('database.db')
cursor = conn.cursor()

# Buat tabel users
cursor.execute('''
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL,
        role TEXT DEFAULT 'user'
    )
''')

# Tambahkan user default (admin dan user)
cursor.execute('INSERT OR IGNORE INTO users (username, password, role) VALUES ("admin", "admin123", "admin")')
cursor.execute('INSERT OR IGNORE INTO users (username, password, role) VALUES ("user", "user123", "user")')

conn.commit()
conn.close()

print("✅ Tabel users berhasil dibuat!")
print("   - admin / admin123 (Admin)")
print("   - user / user123 (User)")