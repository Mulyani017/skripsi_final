# ============================================================================
# SISTEM INFORMASI PREDIKSI HIPERTENSI
# RANCANG BANGUN SISTEM INFORMASI PREDIKSI PENYAKIT HIPERTENSI
# MENGGUNAKAN ARTIFICIAL NEURAL NETWORK (ANN)
# ============================================================================
# Nama: Mulyani
# NIM: 2022573010026
# Politeknik Negeri Lhokseumawe
#
# Catatan:
# Tampilan UI pada app ini adalah HTML/CSS/JS ASLI (identik dengan file
# sistem_hipertensi_full.html) yang di-embed langsung ke Streamlit memakai
# components.html, sehingga 100% sama persis secara visual.
# Semua logika di sisi tampilan (login, navigasi sidebar, form prediksi,
# riwayat, statistik, dsb) berjalan di browser (JavaScript) seperti versi
# HTML aslinya — tidak diterjemahkan ulang ke widget Streamlit supaya
# tidak ada perbedaan tampilan sedikit pun.
# ============================================================================

import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path

# ============================================================================
# KONFIGURASI HALAMAN
# ============================================================================
st.set_page_config(
    page_title="Sistem Prediksi Hipertensi",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Sembunyikan padding/menu bawaan Streamlit supaya HTML custom tampil penuh
# layar tanpa garis batas atau white-space tambahan dari Streamlit.
st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .block-container {
        padding-top: 0rem;
        padding-bottom: 0rem;
        padding-left: 0rem;
        padding-right: 0rem;
        max-width: 100% !important;
    }
    iframe {
        width: 100% !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# LOAD FILE HTML ASLI (tampilan identik, tidak diubah sama sekali)
# ============================================================================
HTML_PATH = Path(__file__).parent / "sistem_hipertensi_full (3).html"

with open(HTML_PATH, "r", encoding="utf-8") as f:
    html_content = f.read()

# Render HTML asli di dalam Streamlit — tinggi disetel besar agar
# seluruh konten (sidebar + semua halaman) muat tanpa terpotong /
# tanpa scrollbar ganda.
components.html(html_content, height=1000, scrolling=True)