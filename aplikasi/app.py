"""Aplikasi web: deteksi sentimen ulasan aplikasi Mobile JKN.

Jalankan:  streamlit run aplikasi/app.py
Butuh file di folder yang sama: model.joblib, model_info.json, teks_utils.py
"""
import html
import json
import os

import joblib
import pandas as pd
import streamlit as st

import teks_utils  # diperlukan agar joblib bisa memuat fungsi prapemrosesan di dalam model

BASE = os.path.dirname(os.path.abspath(__file__))
NAMA_LABEL = {
    "positive": "Positif",
    "negative": "Negatif",
    "positif": "Positif",
    "negatif": "Negatif",
}
LABEL_POSITIF = ("positive", "positif")
AMBANG_YAKIN = 0.60
MAKS_BARIS_CSV = 5000

st.set_page_config(
    page_title="Deteksi Sentimen Mobile JKN",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ Styling
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }
    .hero-box {
        background: linear-gradient(135deg, #0f766e 0%, #0369a1 100%);
        color: #ffffff;
        padding: 1.5rem 1.75rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 6px 18px rgba(3, 105, 161, 0.16);
    }
    .hero-box h1 {
        margin: 0;
        font-size: 1.75rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-box p {
        margin: 0.45rem 0 0 0;
        font-size: 0.96rem;
        color: rgba(255, 255, 255, 0.9);
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.85rem;
    }
    .hero-badge {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid rgba(255, 255, 255, 0.28);
        color: #ffffff;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .result-card {
        border-radius: 12px;
        padding: 1.15rem 1.25rem;
        border: 1px solid #e2e8f0;
        background-color: #f8fafc;
        margin-bottom: 1rem;
    }
    .result-pos {
        background-color: #ecfdf5;
        border: 1px solid #a7f3d0;
        color: #065f46;
    }
    .result-neg {
        background-color: #fef2f2;
        border: 1px solid #fecaca;
        color: #991b1b;
    }
    .result-warn {
        background-color: #fffbeb;
        border: 1px solid #fde68a;
        color: #92400e;
    }
    .result-title {
        font-size: 1.2rem;
        font-weight: 700;
        margin-bottom: 0.25rem;
    }
    .result-sub {
        font-size: 0.9rem;
        opacity: 0.92;
    }
    .chip-wrap {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem;
        margin-top: 0.5rem;
    }
    .chip-pos {
        background-color: #dcfce7;
        color: #166534;
        border: 1px solid #bbf7d0;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 500;
    }
    .chip-neg {
        background-color: #fee2e2;
        color: #991b1b;
        border: 1px solid #fecaca;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 500;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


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


def render_chips(daftar_kata, kelas_css):
    items = "".join(f'<span class="{kelas_css}">{html.escape(k)}</span>' for k in daftar_kata)
    st.markdown(f'<div class="chip-wrap">{items}</div>', unsafe_allow_html=True)


model, info = muat_model()
model_nama = info.get("model_nama", "Logistic Regression / Naive Bayes")
akurasi_test = info.get("test", {}).get("accuracy")
f1_test = info.get("test", {}).get("macro_f1")

# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.markdown("### 📱 Mobile JKN Sentiment")
    st.caption("Dashboard analisis sentimen ulasan pengguna Google Play Store.")
    st.divider()

    if info:
        st.markdown("**Ringkasan Model Aktif**")
        st.write(f"- **Algoritma:** {model_nama}")
        if akurasi_test is not None:
            st.write(f"- **Akurasi Uji:** {akurasi_test:.2%}")
        if f1_test is not None:
            st.write(f"- **Macro-F1 Uji:** {f1_test:.4f}")
        st.write(f"- **Total Data:** {info.get('n_total', 0):,} ulasan".replace(",", "."))
        st.divider()

    st.markdown("**Cara Pakai**")
    st.markdown(
        "1. **Deteksi Kalimat:** Uji satu ulasan atau pilih contoh cepat.\n"
        "2. **Analisis File CSV:** Unggah file ulasan massal dan unduh hasilnya.\n"
        "3. **Tentang Model:** Lihat metrik evaluasi dan kata kunci."
    )

# ------------------------------------------------------------------ Hero Header
badge_acc = f'<span class="hero-badge">Akurasi {akurasi_test:.2%}</span>' if akurasi_test is not None else ""
badge_f1 = f'<span class="hero-badge">Macro-F1 {f1_test:.3f}</span>' if f1_test is not None else ""
st.markdown(
    f"""
    <div class="hero-box">
        <h1>💬 Deteksi Sentimen Ulasan Mobile JKN</h1>
        <p>Klasifikasi otomatis ulasan pengguna aplikasi Mobile JKN (Google Play Store) berbasis pemrosesan teks Bahasa Indonesia.</p>
        <div class="badge-row">
            <span class="hero-badge">TF-IDF (1–2 gram)</span>
            <span class="hero-badge">{html.escape(model_nama)}</span>
            {badge_acc}
            {badge_f1}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if model is None:
    st.error("File `model.joblib` belum ditemukan di folder `aplikasi/`.")
    st.info("Pastikan notebook pelatihan sudah dijalankan sampai Tahap 9 untuk menghasilkan `model.joblib` dan `model_info.json`.")
    st.stop()

CONTOH = [
    ("👍 Contoh Positif", "Aplikasinya bagus, daftar antrean online jadi mudah dan cepat"),
    ("👎 Contoh Negatif 1", "Susah banget login, verifikasi wajah gagal terus. Sangat mengecewakan"),
    ("👎 Contoh Negatif 2", "Tidak bisa dibuka, server error terus dari kemarin"),
]

tab1, tab2, tab3 = st.tabs(["🔍 Deteksi Kalimat", "📄 Analisis File CSV", "📊 Tentang Model"])

# ------------------------------------------------------------------ Tab 1
with tab1:
    kol_kiri, kol_kanan = st.columns([1.2, 1], gap="large")

    with kol_kiri:
        st.subheader("Input Ulasan")
        st.caption("Pilih salah satu contoh cepat atau ketik ulasan Anda sendiri di bawah ini.")

        kolom_btn = st.columns(len(CONTOH))
        for i, (judul_btn, teks_contoh) in enumerate(CONTOH):
            if kolom_btn[i].button(judul_btn, use_container_width=True):
                st.session_state["teks_input"] = teks_contoh

        teks = st.text_area(
            "Teks Ulasan",
            key="teks_input",
            height=140,
            placeholder="Contoh: antrean online sangat membantu, tidak perlu datang pagi-pagi...",
            label_visibility="collapsed",
        )
        tombol_analisis = st.button("Analisis Sentimen", type="primary", use_container_width=True)

    with kol_kanan:
        st.subheader("Hasil Prediksi")
        if not tombol_analisis:
            st.markdown(
                """
                <div class="result-card">
                    <div class="result-title">Menunggu Input</div>
                    <div class="result-sub">Tulis ulasan di sebelah kiri lalu klik <b>Analisis Sentimen</b> untuk melihat hasil klasifikasi.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif not teks.strip():
            st.warning("Tulis ulasan terlebih dahulu sebelum menekan tombol analisis.")
        else:
            bersih = teks_utils.bersihkan_teks(teks)
            label, yakin, proba, kelas = prediksi(model, [teks])
            nama = NAMA_LABEL.get(label[0], label[0])

            if not bersih.strip():
                css_card = "result-card result-warn"
                judul_hasil = "⚠️ Teks Terlalu Pendek"
                sub_hasil = "Kalimat hanya berisi kata umum atau simbol sehingga prediksi tidak dapat diandalkan."
            elif yakin[0] < AMBANG_YAKIN:
                css_card = "result-card result-warn"
                judul_hasil = f"🤔 Kurang Yakin (Cenderung {nama})"
                sub_hasil = f"Tingkat keyakinan {yakin[0]:.1%} — ulasan kemungkinan bersifat campuran atau netral."
            elif label[0] in LABEL_POSITIF:
                css_card = "result-card result-pos"
                judul_hasil = f"✅ Sentimen {nama}"
                sub_hasil = f"Model memprediksi ulasan bernada positif dengan keyakinan {yakin[0]:.1%}."
            else:
                css_card = "result-card result-neg"
                judul_hasil = f"❌ Sentimen {nama}"
                sub_hasil = f"Model memprediksi ulasan bernada negatif dengan keyakinan {yakin[0]:.1%}."

            st.markdown(
                f"""
                <div class="{css_card}">
                    <div class="result-title">{judul_hasil}</div>
                    <div class="result-sub">{sub_hasil}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown("**Distribusi Probabilitas**")
            for k, p in zip(kelas, proba[0]):
                label_tampil = NAMA_LABEL.get(k, k)
                st.write(f"{label_tampil}: **{p:.1%}**")
                st.progress(float(p))

            with st.expander("Lihat teks setelah pra-pemrosesan"):
                st.code(bersih or "(kosong setelah diproses)", language="text")

# ------------------------------------------------------------------ Tab 2
with tab2:
    st.subheader("Analisis Massal dari File CSV")
    st.caption(f"Unggah file CSV berisi ulasan pengguna untuk diklasifikasikan sekaligus (maksimal {MAKS_BARIS_CSV:,} baris pertama).".replace(",", "."))

    berkas = st.file_uploader("Pilih file CSV", type="csv")
    if berkas is not None:
        df = pd.read_csv(berkas)
        kolom_teks = [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]
        if not kolom_teks:
            st.warning("Tidak ada kolom bertipe teks di dalam file CSV ini.")
        else:
            tebakan = next(
                (c for c in kolom_teks if c.lower() in ("content", "komentar", "ulasan", "review", "teks")),
                kolom_teks[0],
            )
            c_sel, c_btn = st.columns([3, 1], vertical_alignment="bottom")
            pilih = c_sel.selectbox("Pilih kolom yang berisi teks ulasan", kolom_teks, index=kolom_teks.index(tebakan))
            if c_btn.button("Proses CSV", type="primary", use_container_width=True):
                d = df.dropna(subset=[pilih]).head(MAKS_BARIS_CSV).copy()
                with st.spinner("Sedang menganalisis ulasan..."):
                    label, yakin, _, _ = prediksi(model, d[pilih].astype(str))
                d["sentimen"] = [NAMA_LABEL.get(x, x) for x in label]
                d["keyakinan"] = yakin.round(3)
                st.session_state["hasil_csv"] = d

    hasil = st.session_state.get("hasil_csv")
    if hasil is not None:
        st.divider()
        st.subheader("Ringkasan Hasil")
        total_baris = len(hasil)
        jml_pos = int((hasil["sentimen"] == "Positif").sum())
        jml_neg = int((hasil["sentimen"] == "Negatif").sum())

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Ulasan Diproses", f"{total_baris:,}".replace(",", "."))
        m2.metric("Sentimen Positif", f"{jml_pos:,}".replace(",", "."), f"{(jml_pos / total_baris * 100):.1f}%" if total_baris else "0%")
        m3.metric("Sentimen Negatif", f"{jml_neg:,}".replace(",", "."), f"{(jml_neg / total_baris * 100):.1f}%" if total_baris else "0%")

        c_chart, c_tbl = st.columns([1, 2], gap="large")
        with c_chart:
            st.markdown("**Sebaran Sentimen**")
            st.bar_chart(hasil["sentimen"].value_counts())
        with c_tbl:
            st.markdown("**Pratinjau Data Hasil**")
            st.dataframe(hasil, use_container_width=True, height=320)

        st.download_button(
            "⬇️ Unduh Hasil Analisis (CSV)",
            hasil.to_csv(index=False).encode("utf-8"),
            file_name="hasil_sentimen.csv",
            mime="text/csv",
            type="primary",
        )

# ------------------------------------------------------------------ Tab 3
with tab3:
    st.subheader("Informasi & Performa Model")
    if info:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model Terpilih", model_nama)
        m2.metric("Akurasi Uji", f"{info.get('test', {}).get('accuracy', 0):.2%}")
        m3.metric("Macro-F1 Uji", f"{info.get('test', {}).get('macro_f1', 0):.4f}")
        m4.metric("Total Data", f"{info.get('n_total', 0):,}".replace(",", "."))

        st.caption(
            f"Sumber data: ulasan Google Play (`{info.get('app_id', '-')}`), "
            f"dibagi menjadi {info.get('n_train', 0):,} data latih dan {info.get('n_test', 0):,} data uji "
            "(rating 1–2 = negatif, rating 4–5 = positif)."
        )

        cv_data = info.get("cv", {})
        if cv_data:
            st.markdown("**Perbandingan 5-Fold Cross-Validation (Data Latih)**")
            df_cv = pd.DataFrame(
                [
                    {
                        "Model": "Naive Bayes" if k == "NB" else "Logistic Regression",
                        "Rata-rata Macro-F1": round(v["mean"], 4),
                        "Standar Deviasi": round(v["std"], 4),
                    }
                    for k, v in cv_data.items()
                ]
            )
            st.dataframe(df_cv, use_container_width=True, hide_index=True)

        kp = info.get("kata_penting", {})
        if kp:
            st.divider()
            st.markdown("**Kata Paling Berpengaruh Menurut Model**")
            a, b = st.columns(2, gap="large")
            with a:
                st.markdown("🟢 **Kata Khas Positif**")
                render_chips(kp.get("positif", []), "chip-pos")
            with b:
                st.markdown("🔴 **Kata Khas Negatif**")
                render_chips(kp.get("negatif", []), "chip-neg")

    st.divider()
    st.subheader("Batasan Model")
    st.info(
        "- Model hanya membedakan **positif** dan **negatif**. Ulasan netral atau campuran dapat memiliki keyakinan rendah.\n"
        "- Label pelatihan diambil otomatis dari rating bintang Google Play, sehingga masih mungkin mengandung *noise*.\n"
        "- Model dilatih khusus pada ulasan aplikasi **Mobile JKN**, sehingga belum tentu akurat untuk domain aplikasi lain."
    )
