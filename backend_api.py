from flask import Flask, request, jsonify, send_file
import pickle
import numpy as np
import sqlite3
from datetime import datetime
import os
import tensorflow as tf
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ========== CORS MANUAL ==========
@app.after_request
def after_request(response):
    response.headers.add('Access-Control-Allow-Origin', '*')
    response.headers.add('Access-Control-Allow-Headers', 'Content-Type,Authorization')
    response.headers.add('Access-Control-Allow-Methods', 'GET,PUT,POST,DELETE,OPTIONS')
    return response

@app.route('/', methods=['OPTIONS'])
@app.route('/api/predict', methods=['OPTIONS'])
@app.route('/api/health', methods=['OPTIONS'])
@app.route('/api/history', methods=['OPTIONS'])
@app.route('/api/stats', methods=['OPTIONS'])
@app.route('/api/download-laporan', methods=['OPTIONS'])
def handle_options():
    return '', 200

# ========== LOAD MODEL ==========
print("🔄 Loading model...")

if not os.path.exists('model_hipertensi.h5'):
    print("❌ File model_hipertensi.h5 tidak ditemukan!")
    exit()

if not os.path.exists('scaler_hipertensi.pkl'):
    print("❌ File scaler_hipertensi.pkl tidak ditemukan!")
    exit()

if not os.path.exists('label_encoder.pkl'):
    print("❌ File label_encoder.pkl tidak ditemukan!")
    exit()

try:
    model = load_model('model_hipertensi.h5')
    print("✅ Model H5 loaded successfully!")
    
    with open('scaler_hipertensi.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("✅ Scaler loaded!")
    
    try:
        with open('label_encoder.pkl', 'rb') as f:
            label_encoder = pickle.load(f)
        print("✅ Label encoder loaded!")
        print(f"📋 Classes: {label_encoder.classes_}")
    except Exception as e:
        print(f"⚠️ Error loading label encoder: {e}")
        from sklearn.preprocessing import LabelEncoder
        label_encoder = LabelEncoder()
        label_encoder.classes_ = np.array(['Tidak Positif', 'Positif'])
        print("✅ Fallback label encoder created!")
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# ========== DATABASE ==========
def get_db_connection():
    conn = sqlite3.connect('database.db')
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    try:
        conn = get_db_connection()
        conn.execute('''
            CREATE TABLE IF NOT EXISTS riwayat_prediksi (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                umur INTEGER,
                tekanan_darah INTEGER,
                kolesterol INTEGER,
                gula_darah REAL,
                berat_badan REAL,
                tinggi_badan REAL,
                hasil TEXT,
                probabilitas REAL,
                created_at TIMESTAMP,
                jenis_kelamin INTEGER,
                kebiasaan_merokok INTEGER,
                role TEXT DEFAULT 'user'
            )
        ''')
        conn.commit()
        conn.close()
        print("✅ Database ready!")
    except Exception as e:
        print(f"⚠️ DB error: {e}")

init_db()


# ============================================================
# KELOLA AKUN USER (SIMPAN)
# ============================================================
@app.route('/api/users', methods=['POST'])
def tambah_user():
    try:
        data = request.json
        username = data.get('username')
        password = data.get('password')
        role = data.get('role', 'user')
        
        if not username or not password:
            return jsonify({'error': 'Username dan password wajib diisi'}), 400
        
        conn = get_db_connection()
        
        # Cek apakah username sudah ada
        existing = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        if existing:
            conn.close()
            return jsonify({'error': 'Username sudah terdaftar'}), 400
        
        # Simpan user (password disimpan plain text untuk sementara)
        conn.execute('''
            INSERT INTO users (username, password, role)
            VALUES (?, ?, ?)
        ''', (username, password, role))
        conn.commit()
        conn.close()
        
        return jsonify({
            'success': True,
            'message': f'Akun {username} berhasil ditambahkan'
        })
        
    except Exception as e:
        print(f"❌ Tambah user error: {e}")
        return jsonify({'error': str(e)}), 400

# ============================================================
# AMBIL DAFTAR USER
# ============================================================
@app.route('/api/users', methods=['GET'])
def get_users():
    try:
        conn = get_db_connection()
        users = conn.execute('SELECT id, username, role FROM users ORDER BY id').fetchall()
        conn.close()
        
        result = []
        for row in users:
            result.append({
                'id': row[0],
                'username': row[1],
                'role': row[2]
            })
        
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ Get users error: {e}")
        return jsonify([]), 200

# ============================================================
# HAPUS USER
# ============================================================
@app.route('/api/users/<username>', methods=['DELETE'])
def hapus_user(username):
    try:
        if username == 'admin':
            return jsonify({'error': 'Tidak dapat menghapus akun admin'}), 400
        
        conn = get_db_connection()
        conn.execute('DELETE FROM users WHERE username = ?', (username,))
        conn.commit()
        conn.close()
        
        return jsonify({'success': True, 'message': f'Akun {username} berhasil dihapus'})
        
    except Exception as e:
        print(f"❌ Hapus user error: {e}")
        return jsonify({'error': str(e)}), 400

# ========== API ENDPOINTS ==========
@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        print(f"📥 Received data: {data}")
        
        # Ekstrak fitur
        if 'features' in data:
            features = np.array(data['features']).reshape(1, -1)
        else:
            features = np.array([
                float(data.get('umur', 0)),
                float(data.get('jenis_kelamin', 0)),
                float(data.get('tekanan_darah', 0)),
                float(data.get('kolesterol', 0)),
                float(data.get('gula_darah', 0)),
                float(data.get('bmi', 0))
            ]).reshape(1, -1)
        
        print(f"📊 Features: {features}")
        
        # Scaling
        scaled_features = scaler.transform(features)
        print(f"📊 Scaled features: {scaled_features}")
        
        # Prediksi
        prediction = model.predict(scaled_features, verbose=0)
        print(f"📊 Raw prediction: {prediction}")
        
        # Binary classification
        if prediction.shape[1] == 1:
            proba = float(prediction[0][0])
            threshold = 0.5
            result_index = 1 if proba > threshold else 0
        else:
            proba = float(np.max(prediction[0]))
            result_index = np.argmax(prediction[0])
        
        print(f"📊 Result index: {result_index}, Probability: {proba}")
        
        # Konversi hasil
        try:
            result_raw = label_encoder.inverse_transform([result_index])[0]
        except:
            result_raw = 'Positif' if result_index == 1 else 'Tidak Positif'
        
        # Konversi ke string
        if isinstance(result_raw, bytes):
            result_str = result_raw.decode('utf-8')
        else:
            result_str = str(result_raw)
        
        if result_str == '0':
            result_str = 'Tidak Positif'
        elif result_str == '1':
            result_str = 'Positif'
        
        result_int = 1 if result_str == 'Positif' else 0
        
        print(f"📊 Final result: {result_str}")
        
        # Simpan ke database
        try:
            conn = get_db_connection()
            conn.execute('''
                INSERT INTO riwayat_prediksi 
                (umur, tekanan_darah, kolesterol, gula_darah, 
                berat_badan, tinggi_badan, hasil, probabilitas, created_at,
                jenis_kelamin, kebiasaan_merokok, role)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (
                int(data.get('umur', 0)),
                int(data.get('tekanan_darah', 0)),
                int(data.get('kolesterol', 0)),
                float(data.get('gula_darah', 0)),
                float(data.get('berat_badan', 0)),
                float(data.get('tinggi_badan', 0)),
                result_str,
                proba,
                datetime.now(),
                int(data.get('jenis_kelamin', 0)),
                int(data.get('kebiasaan_merokok', 0)),
                data.get('role', 'user')  # ← TAMBAHAN
            ))
            conn.commit()
            conn.close()
            print("✅ Data saved to database!")
        except Exception as e:
            print(f"⚠️ Database save error: {e}")
        
        # Kirim response
        response = {
            'success': True,
            'prediction': result_str,
            'probability': proba,
            'message': f'Hasil: {result_str} (Probabilitas: {proba:.2%})',
            'status': 'Hipertensi' if result_int == 1 else 'Normal'
        }
        print(f"✅ Prediction result: {response}")
        return jsonify(response)
        
    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': True,
        'model_type': 'H5 (TensorFlow/Keras)'
    })

@app.route('/api/history', methods=['GET'])
def get_history():
    try:
        conn = get_db_connection()
        
        # Ambil parameter role dari URL
        role = request.args.get('role', 'all')
        
        if role == 'user':
            # User hanya melihat data dengan role 'user'
            history = conn.execute('''
                SELECT * FROM riwayat_prediksi 
                WHERE role = 'user'
                ORDER BY created_at DESC 
                LIMIT 50
            ''').fetchall()
        else:
            # Admin melihat semua data
            history = conn.execute('''
                SELECT * FROM riwayat_prediksi 
                ORDER BY created_at DESC 
                LIMIT 50
            ''').fetchall()
        
        conn.close()
        
        result = []
        for row in history:
            result.append({
                'id': row[0],
                'umur': row[1],
                'tekanan_darah': row[2],
                'kolesterol': row[3],
                'gula_darah': row[4],
                'berat_badan': row[5],
                'tinggi_badan': row[6],
                'hasil': row[7],
                'probabilitas': row[8],
                'created_at': row[9],
                'jenis_kelamin': row[10] if len(row) > 10 else 0,
                'kebiasaan_merokok': row[11] if len(row) > 11 else 0,
                'role': row[12] if len(row) > 12 else 'user'
            })
        
        return jsonify(result)
        
    except Exception as e:
        print(f"❌ History error: {e}")
        return jsonify([]), 200

@app.route('/api/stats', methods=['GET'])
def get_stats():
    try:
        conn = get_db_connection()
        
        # Hitung total
        cursor = conn.execute('SELECT COUNT(*) FROM riwayat_prediksi')
        total = cursor.fetchone()[0]
        
        # Hitung positif
        cursor = conn.execute('SELECT COUNT(*) FROM riwayat_prediksi WHERE hasil="Positif"')
        positif = cursor.fetchone()[0]
        
        conn.close()
        
        return jsonify({
            'total': total,
            'positif': positif,
            'negatif': total - positif
        })
    except Exception as e:
        print(f"❌ Stats error: {e}")
        return jsonify({'error': str(e)}), 400

@app.route('/', methods=['GET'])
def index():
    return jsonify({
        'message': 'Sistem Prediksi Hipertensi API',
        'model_type': 'ANN (TensorFlow/Keras)',
        'endpoints': {
            '/api/predict': 'POST - Prediksi hipertensi',
            '/api/health': 'GET - Cek status server',
            '/api/history': 'GET - Lihat riwayat prediksi',
            '/api/stats': 'GET - Lihat statistik',
            '/api/download-laporan': 'GET - Download laporan PDF'
        }
    })

# ========== DOWNLOAD LAPORAN PDF ==========
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
import io

# ============================================================
# DOWNLOAD LAPORAN PDF PER ID
# ============================================================
# ============================================================
# DOWNLOAD LAPORAN PDF PER ID (VERSION 2 - LEBIH BAGUS)
# ============================================================
@app.route('/api/download-laporan/<int:id>', methods=['GET'])
def download_laporan_per_id(id):
    try:
        conn = get_db_connection()
        row = conn.execute('''
            SELECT * FROM riwayat_prediksi WHERE id = ?
        ''', (id,)).fetchone()
        conn.close()

        if not row:
            return jsonify({'error': 'Data tidak ditemukan'}), 404

        buffer = io.BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=A4, 
                                rightMargin=72, leftMargin=72,
                                topMargin=72, bottomMargin=72)

        styles = getSampleStyleSheet()

        # ========== STYLE CUSTOM ==========
        # Style Judul Utama
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=18,
            alignment=1,  # Center
            spaceAfter=6,
            textColor=colors.HexColor('#1a3a6e'),
            fontName='Helvetica-Bold'
        )

        # Style Sub Judul
        sub_style = ParagraphStyle(
            'CustomSub',
            parent=styles['Normal'],
            fontSize=12,
            alignment=1,
            spaceAfter=20,
            textColor=colors.HexColor('#555555')
        )

        # Style Label (kiri)
        label_style = ParagraphStyle(
            'LabelStyle',
            parent=styles['Normal'],
            fontSize=11,
            fontName='Helvetica-Bold',
            textColor=colors.HexColor('#1a3a6e')
        )

        # Style Value (kanan)
        value_style = ParagraphStyle(
            'ValueStyle',
            parent=styles['Normal'],
            fontSize=11,
            fontName='Helvetica'
        )

        # Style Footer
        footer_style = ParagraphStyle(
            'FooterStyle',
            parent=styles['Normal'],
            fontSize=9,
            alignment=1,
            textColor=colors.HexColor('#888888'),
            spaceTop=20
        )

        story = []

        # ========== HEADER ==========
        story.append(Paragraph("🩺 SISTEM PREDIKSI HIPERTENSI", title_style))
        story.append(Paragraph("Politeknik Negeri Lhokseumawe", sub_style))
        story.append(Spacer(1, 10))

        # Garis pemisah
        story.append(Paragraph("─" * 80, styles['Normal']))
        story.append(Spacer(1, 10))

        # ========== DATA PASIEN ==========
        # Ambil data dari database
        umur = row[1]
        tekanan_darah = row[2]
        kolesterol = row[3]
        gula_darah = row[4]
        berat_badan = row[5]
        tinggi_badan = row[6]
        hasil = row[7]
        probabilitas = row[8]
        created_at = row[9]
        jenis_kelamin = row[10] if len(row) > 10 else 0
        kebiasaan_merokok = row[11] if len(row) > 11 else 0

        jk_text = 'Laki-laki' if jenis_kelamin == 1 else 'Perempuan'
        rokok_text = 'Ya' if kebiasaan_merokok == 1 else 'Tidak'

        # Judul Data Pasien
        story.append(Paragraph("📋 DATA PASIEN", title_style))
        story.append(Spacer(1, 6))

        # Tabel Data
        data_pasien = [
            ['', ''],
            ['Usia', f"{umur} tahun"],
            ['Jenis Kelamin', jk_text],
            ['Tekanan Darah Sistolik  ', f"{tekanan_darah} mmHg"],
            ['Tekanan Darah Diastolik  ', f"{kolesterol} mmHg"],
            ['BMI', f"{gula_darah} kg/m²"],
            ['Kebiasaan Merokok', rokok_text],
            ['Hasil Prediksi', hasil],
            ['Probabilitas', f"{probabilitas*100:.2f}%"],
            ['Tanggal', created_at[:16] if created_at else '-']
        ]


        # Buat tabel dengan lebar yang pas
        table = Table(data_pasien, colWidths=[150, 200])
        table.setStyle(TableStyle([
            ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 11),
            ('TOPPADDING', (0, 0), (-1, -1), 6),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
            ('LEFTPADDING', (0, 0), (-1, -1), 10),
            ('RIGHTPADDING', (0, 0), (-1, -1), 10),
            ('BACKGROUND', (0, 7), (1, 7), colors.HexColor('#e8f5e9') if hasil == 'Tidak Positif' else colors.HexColor('#ffebee')),
            ('TEXTCOLOR', (0, 7), (1, 7), colors.HexColor('#2e7d32') if hasil == 'Tidak Positif' else colors.HexColor('#c62828')),
        ]))
        story.append(table)

        # ========== REKOMENDASI ==========
        story.append(Spacer(1, 15))
        story.append(Paragraph("📌 REKOMENDASI", title_style))
        story.append(Spacer(1, 5))

        if hasil == 'Positif':
            rekomendasi = """
            <font color="#c62828"><b>⚠️ Segera konsultasikan ke dokter spesialis jantung atau penyakit dalam.</b></font><br/>
            • <b>Kurangi</b> asupan garam dan makanan berlemak<br/>
            • Lakukan olahraga ringan minimal 30 menit per hari<br/>
            • Pantau tekanan darah secara berkala<br/>
            • Hindari stres berlebihan
            """
        else:
            rekomendasi = """
            <font color="#2e7d32"><b>✅ Pertahankan gaya hidup sehat!</b></font><br/>
            • Lanjutkan pola makan seimbang<br/>
            • Lakukan olahraga minimal 30 menit per hari<br/>
            • Lakukan pemeriksaan tekanan darah secara berkala<br/>
            • Jaga berat badan ideal
            """
        story.append(Paragraph(rekomendasi, styles['Normal']))

        # ========== FOOTER ==========
        story.append(Spacer(1, 20))
        story.append(Paragraph("─" * 80, styles['Normal']))
        story.append(Spacer(1, 5))
        story.append(Paragraph(
            f"Sistem Prediksi Hipertensi - Politeknik Negeri Lhokseumawe | Mulyani (2022573010026)",
            footer_style
        ))
        story.append(Paragraph(
            f"Laporan ini dicetak secara otomatis oleh sistem pada {datetime.now().strftime('%d/%m/%Y %H:%M')}",
            footer_style
        ))

        # ========== BUILD PDF ==========
        doc.build(story)
        buffer.seek(0)

        return send_file(
            buffer,
            as_attachment=True,
            download_name=f'laporan_hipertensi_{id}_{datetime.now().strftime("%Y%m%d_%H%M")}.pdf',
            mimetype='application/pdf'
        )

    except Exception as e:
        print(f"❌ Download error: {e}")
        return jsonify({'error': str(e)}), 400
    

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 Starting Backend API Server...")
    print("📍 Server running at: http://localhost:5000")
    print("📊 Health check: http://localhost:5000/api/health")
    print("="*50 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=True)