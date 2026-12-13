"""Aplikasi Web Streamlit — Klasifikasi Penyakit Daun Tomat (DenseNet121) untuk UAS PCD."""

from __future__ import annotations

import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
from tensorflow import keras

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model_terbaik_densenet121.keras"
CLASSES_PATH = BASE_DIR / "class_names.json"
METRICS_PATH = BASE_DIR / "metrik_hasil.json"
GRAFIK_LOSS = BASE_DIR / "grafik_akurasi_loss.png"
GRAFIK_CM = BASE_DIR / "confusion_matrix_test.png"

# URL unduhan otomatis bobot model dari GitHub Release v1.0 (bebas limit upload web 25 MB)
DEFAULT_MODEL_URL = (
    "https://github.com/faniputra021104-art/uas-pcd-daun-tomat/"
    "releases/download/v1.0/model_terbaik_densenet121.keras"
)
MODEL_URL = os.environ.get("MODEL_URL", DEFAULT_MODEL_URL).strip()

IMG_SIZE = 224
RESAMPLE = getattr(Image, "Resampling", Image).BILINEAR

st.set_page_config(
    page_title="UAS PCD — Deteksi Penyakit Daun Tomat (DenseNet121)",
    page_icon="🍅",
    layout="wide",
)


@st.cache_resource(show_spinner="Memuat model DenseNet121...")
def load_assets():
    if not MODEL_PATH.exists():
        if MODEL_URL:
            req = urllib.request.Request(MODEL_URL, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req) as resp, open(MODEL_PATH, "wb") as fout:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fout.write(chunk)
        else:
            st.error(
                "File `model_terbaik_densenet121.keras` belum ditemukan di repositori. "
                "Push file model ke GitHub (atau isi variabel `MODEL_URL`)."
            )
            st.stop()

    if not CLASSES_PATH.exists():
        st.error("File `class_names.json` belum ditemukan di repositori.")
        st.stop()

    model = keras.models.load_model(str(MODEL_PATH))
    class_names = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8")) if METRICS_PATH.exists() else {}
    return model, class_names, metrics


model, class_names, metrics = load_assets()

st.title("🍅 Klasifikasi Penyakit Daun Tomat Berbasis Citra Digital")
st.caption(
    "UAS Pengolahan Citra Digital — **Fanni Putra Ramadhan (`241011402421`)** | "
    "Model Pre-Trained **DenseNet121** (bukan MobileNet) | Dataset Roboflow `tomato-n9beu` v3 (VOC)"
)

tab_pred, tab_eval = st.tabs(["🔍 Prediksi Daun Tomat", "📊 Evaluasi Validasi & Testing"])

with tab_pred:
    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        uploaded = st.file_uploader(
            "Unggah foto daun tomat (JPG / JPEG / PNG)",
            type=["jpg", "jpeg", "png"],
        )
        if uploaded is not None:
            img = Image.open(uploaded).convert("RGB")
            st.image(img, caption="Citra Masukan", use_container_width=True)
        else:
            img = None
            st.info("Pilih foto daun tomat di atas untuk mulai klasifikasi secara langsung.")

    with col2:
        if img is not None:
            resized = img.resize((IMG_SIZE, IMG_SIZE), RESAMPLE)
            arr = np.asarray(resized, dtype=np.float32)[None, ...]
            with st.spinner("Menganalisis citra dengan DenseNet121..."):
                probs = model.predict(arr, verbose=0)[0]

            top_idx = int(np.argmax(probs))
            top_label = class_names[top_idx]
            top_conf = float(probs[top_idx]) * 100.0

            st.subheader("Hasil Prediksi")
            st.success(f"**{top_label}** — Tingkat Keyakinan: **{top_conf:.2f}%**")

            st.markdown("#### Distribusi Probabilitas Kelas")
            order = np.argsort(probs)[::-1]
            for idx in order[: min(6, len(class_names))]:
                p = float(probs[idx])
                st.write(f"**{class_names[idx]}** — `{p * 100:.2f}%`")
                st.progress(min(max(p, 0.0), 1.0))

with tab_eval:
    if metrics:
        jml = metrics.get("jumlah_data", {})
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Validation Accuracy", f"{metrics.get('val_accuracy', 0) * 100:.2f}%")
        c2.metric("Testing Accuracy", f"{metrics.get('test_accuracy', 0) * 100:.2f}%")
        c3.metric("Testing F1-Macro", f"{metrics.get('test_f1_macro', 0):.4f}")
        c4.metric("Jumlah Kelas", f"{metrics.get('jumlah_kelas', len(class_names))}")

        st.markdown(
            f"- **Arsitektur:** {metrics.get('model', 'DenseNet121')}\n"
            f"- **Split Data:** Train = `{jml.get('train', '-')}`, "
            f"Validasi = `{jml.get('valid', '-')}`, Testing = `{jml.get('test', '-')}`\n"
            f"- **Testing Precision / Recall Macro:** "
            f"`{metrics.get('test_precision_macro', 0):.4f}` / `{metrics.get('test_recall_macro', 0):.4f}`"
        )
    else:
        st.info("Unggah `metrik_hasil.json` ke repositori untuk menampilkan ringkasan metrik.")

    g1, g2 = st.columns(2)
    with g1:
        if GRAFIK_LOSS.exists():
            st.image(str(GRAFIK_LOSS), caption="Kurva Akurasi & Loss (Train vs Validasi)", use_container_width=True)
    with g2:
        if GRAFIK_CM.exists():
            st.image(str(GRAFIK_CM), caption="Confusion Matrix Data Test", use_container_width=True)
