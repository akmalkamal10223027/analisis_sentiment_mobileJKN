"""Aplikasi web sederhana: deteksi sentimen ulasan aplikasi Mobile JKN.

Jalankan:  streamlit run app.py
Butuh file di folder yang sama: model.joblib, model_info.json, teks_utils.py
(dibuat oleh notebook pelatihan).
"""
import json
import os

import joblib
import pandas as pd
import streamlit as st

import teks_utils  # diperlukan agar joblib bisa memuat fungsi prapemrosesan di dalam model

BASE = os.path.dirname(os.path.abspath(__file__))
NAMA_LABEL = {"positive": "Positif", "negative": "Negatif", "positif": "Positif", "negatif": "Negatif"}
LABEL_POSITIF = ("positive", "positif")
AMBANG_YAKIN = 0.60          # di bawah ini model dianggap kurang yakin
MAKS_BARIS_CSV = 5000

st.set_page_config(page_title="Deteksi Sentimen Mobile JKN", page_icon="💬", layout="centered")


@st.cache_resource
def muat_model():
    path_model = os.path.join(BASE, "model.joblib")
    if not os.path.exists(path_model):
        return None, {}
    model = joblib.load(path_model)
    info = {}
    path_info = os.path.join(BASE, "model_info.json")
    if os.path.exists(path_info):
        with open(path_info, encoding="utf-8") as f:
            info = json.load(f)
    return model, info


def prediksi(model, daftar_teks):
    proba = model.predict_proba(list(daftar_teks))
    kelas = list(model.classes_)
    label = [kelas[i] for i in proba.argmax(axis=1)]
    return label, proba.max(axis=1), proba, kelas


model, info = muat_model()

st.title("💬 Deteksi Sentimen Ulasan Mobile JKN")
st.caption("Analisis sentimen ulasan pengguna aplikasi Mobile JKN dengan TF-IDF dan "
           + (info.get("model_nama", "Logistic Regression / Naive Bayes")) + ".")

if model is None:
    st.error("File `model.joblib` belum ditemukan di folder aplikasi.")
    st.write("Jalankan notebook pelatihan di Google Colab, unduh `paket_aplikasi.zip`, "
             "lalu letakkan isinya di folder yang sama dengan `app.py`.")
    st.stop()

CONTOH = [
    "Aplikasinya bagus, daftar antrean online jadi mudah dan cepat",
    "Susah banget login, verifikasi wajah gagal terus. Sangat mengecewakan",
    "Tidak bisa dibuka, server error terus dari kemarin",
]

tab1, tab2, tab3 = st.tabs(["Deteksi Kalimat", "Analisis File CSV", "Tentang Model"])

# ------------------------------------------------------------------ Tab 1
with tab1:
    st.write("Tulis satu ulasan, lalu tekan **Analisis**.")
    kolom = st.columns(len(CONTOH))
    for i, contoh in enumerate(CONTOH):
        if kolom[i].button(f"Contoh {i + 1}", use_container_width=True):
            st.session_state["teks_input"] = contoh

    teks = st.text_area("Ulasan", key="teks_input", height=120,
                        placeholder="Contoh: antrean online sangat membantu, tidak perlu datang pagi-pagi")

    if st.button("Analisis", type="primary"):
        if not teks.strip():
            st.warning("Tulis ulasan terlebih dahulu.")
        else:
            bersih = teks_utils.bersihkan_teks(teks)
            label, yakin, proba, kelas = prediksi(model, [teks])
            nama = NAMA_LABEL.get(label[0], label[0])
            if not bersih.strip():
                st.warning("Kalimat terlalu pendek atau hanya berisi kata umum, hasilnya tidak dapat diandalkan.")
            elif yakin[0] < AMBANG_YAKIN:
                st.info(f"Model kurang yakin (kecenderungan **{nama}**, {yakin[0]:.0%}). "
                        "Ulasan mungkin campuran atau netral.")
            elif label[0] in LABEL_POSITIF:
                st.success(f"Sentimen: **{nama}** (keyakinan {yakin[0]:.0%})")
            else:
                st.error(f"Sentimen: **{nama}** (keyakinan {yakin[0]:.0%})")

            for k, p in zip(kelas, proba[0]):
                st.write(f"{NAMA_LABEL.get(k, k)}: {p:.1%}")
                st.progress(float(p))
            with st.expander("Teks setelah diproses"):
                st.code(bersih or "(kosong setelah diproses)")

# ------------------------------------------------------------------ Tab 2
with tab2:
    st.write("Unggah file CSV berisi ulasan untuk dianalisis sekaligus "
             f"(maksimal {MAKS_BARIS_CSV} baris pertama).")
    berkas = st.file_uploader("File CSV", type="csv")
    if berkas is not None:
        df = pd.read_csv(berkas)
        kolom_teks = [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]
        if not kolom_teks:
            st.warning("Tidak ada kolom teks di file ini.")
        else:
            tebakan = next((c for c in kolom_teks
                            if c.lower() in ("content", "komentar", "ulasan", "review", "teks")), kolom_teks[0])
            pilih = st.selectbox("Kolom teks ulasan", kolom_teks, index=kolom_teks.index(tebakan))
            if st.button("Proses CSV"):
                d = df.dropna(subset=[pilih]).head(MAKS_BARIS_CSV).copy()
                with st.spinner("Memproses..."):
                    label, yakin, _, _ = prediksi(model, d[pilih].astype(str))
                d["sentimen"] = [NAMA_LABEL.get(x, x) for x in label]
                d["keyakinan"] = yakin.round(3)
                st.session_state["hasil_csv"] = d

    hasil = st.session_state.get("hasil_csv")
    if hasil is not None:
        st.subheader("Ringkasan")
        st.bar_chart(hasil["sentimen"].value_counts())
        st.dataframe(hasil, use_container_width=True)
        st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False).encode("utf-8"),
                           file_name="hasil_sentimen.csv", mime="text/csv")

# ------------------------------------------------------------------ Tab 3
with tab3:
    st.subheader("Informasi model")
    if info:
        c1, c2, c3 = st.columns(3)
        c1.metric("Model", info.get("model_nama", "-"))
        c2.metric("Macro-F1 (test)", f"{info.get('test', {}).get('macro_f1', 0):.3f}")
        c3.metric("Jumlah data", f"{info.get('n_total', 0):,}".replace(",", "."))
        st.write(f"Data: ulasan Google Play (`{info.get('app_id', '-')}`), label dari rating "
                 "(1–2 bintang = negatif, 4–5 bintang = positif).")
        kp = info.get("kata_penting", {})
        if kp:
            a, b = st.columns(2)
            a.markdown("**Kata khas positif**")
            a.write(", ".join(kp.get("positif", [])))
            b.markdown("**Kata khas negatif**")
            b.write(", ".join(kp.get("negatif", [])))
    st.subheader("Batasan")
    st.write("- Model hanya membedakan **positif dan negatif**. Ulasan netral atau campuran bisa salah diprediksi.\n"
             "- Label dilatih dari rating bintang, bukan dari penilaian manual, sehingga bisa mengandung noise.\n"
             "- Dilatih pada ulasan Mobile JKN, jadi belum tentu akurat untuk aplikasi lain.")
