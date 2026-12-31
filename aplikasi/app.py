"""Dashboard analisis sentimen ulasan aplikasi Mobile JKN."""
import html
import json
import os

import joblib
import pandas as pd
import streamlit as st

import teks_utils  # dibutuhkan joblib untuk memuat fungsi preprocessing pipeline

BASE = os.path.dirname(os.path.abspath(__file__))
LABELS = {"positive": "Positif", "negative": "Negatif", "positif": "Positif", "negatif": "Negatif", 1: "Positif", 0: "Negatif"}
AMBANG_YAKIN_DEFAULT = 0.60
MAKS_BARIS_CSV = 5000
PATH_DATA_ANALISIS = os.path.join(BASE, "..", "data_bersih.csv")

st.set_page_config(page_title="Sentimen Mobile JKN", page_icon="💬", layout="wide")
st.markdown("""
<style>
  .block-container {max-width: 1180px; padding-top: 1.7rem; padding-bottom: 3rem}
  .hero {padding: 1.7rem 1.9rem; border-radius: 18px; color: white;
         background: linear-gradient(125deg,#075985 0%,#0f766e 58%,#16a085 100%);
         box-shadow: 0 10px 28px rgba(15,118,110,.16); margin-bottom: 1.2rem}
  .hero h1 {color:white; margin:0; font-size:2rem}
  .hero p {color:#e7f8f5; margin:.45rem 0 0; font-size:1rem}
  .tag {display:inline-block; margin:.9rem .35rem 0 0; padding:.25rem .7rem;
        border:1px solid #ffffff55; border-radius:99px; background:#ffffff1c; font-size:.82rem}
  .stMetric {background:#f8fafc; border:1px solid #e2e8f0; padding:.65rem .8rem; border-radius:12px}
  div[data-testid="stTabs"] button {font-weight:600}
  .chip-wrap {display:flex; flex-wrap:wrap; gap:.4rem; margin:.6rem 0 1rem}
  .chip-pos,.chip-neg {padding:.25rem .65rem; border-radius:99px; font-size:.84rem}
  .chip-pos {background:#dcfce7; color:#166534; border:1px solid #bbf7d0}
  .chip-neg {background:#fee2e2; color:#991b1b; border:1px solid #fecaca}
  [data-testid="stSidebar"] {background:linear-gradient(180deg,#f0fdfa 0%,#f8fafc 55%,#eff6ff 100%)}
  [data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding:1.15rem .85rem}
  [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {color:#0f766e; letter-spacing:-.02em}
  [data-testid="stSidebar"] [data-testid="stRadio"] > label {font-weight:700; color:#334155; margin-bottom:.45rem}
  [data-testid="stSidebar"] [role="radiogroup"] {gap:.35rem}
  [data-testid="stSidebar"] [role="radiogroup"] label {
      padding:.62rem .72rem; border:1px solid #dbeafe; border-radius:11px;
      background:#ffffffc9; transition:all .16s ease; width:100%;
  }
  [data-testid="stSidebar"] [role="radiogroup"] label:hover {
      border-color:#5eead4; background:#f0fdfa; transform:translateX(2px);
  }
  [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {color:#64748b}
  .side-card {padding:.8rem .9rem; background:#ffffffd9; border:1px solid #dbeafe;
      border-radius:12px; margin:.55rem 0 .8rem; box-shadow:0 3px 12px #0f172a0a}
  .side-kicker {font-size:.72rem; text-transform:uppercase; letter-spacing:.08em;
      color:#64748b; font-weight:700; margin-bottom:.2rem}
  .side-model {font-size:1rem; font-weight:700; color:#0f172a}
  .side-count {font-size:.83rem; color:#475569; margin-top:.28rem}
  .side-note {font-size:.8rem; line-height:1.45; color:#475569; padding:.65rem .75rem;
      background:#ecfeff; border-left:3px solid #0f766e; border-radius:7px}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def muat_model():
    path_model = os.path.join(BASE, "model.joblib")
    if not os.path.exists(path_model):
        return None, {}
    model = joblib.load(path_model)
    path_info = os.path.join(BASE, "model_info.json")
    with open(path_info, encoding="utf-8") as f:
        info = json.load(f)
    return model, info


def prediksi(model, teks):
    probabilitas = model.predict_proba(list(teks))
    kelas = list(model.classes_)
    indeks = probabilitas.argmax(axis=1)
    label = [kelas[i] for i in indeks]
    return label, probabilitas.max(axis=1), probabilitas, kelas


def nama_label(label):
    return LABELS.get(label, str(label))


def format_jumlah(nilai):
    return f"{nilai:,}".replace(",", ".")


def render_chips(kata, kelas_css):
    items = "".join(f'<span class="{kelas_css}">{html.escape(str(k))}</span>' for k in kata)
    st.markdown(f'<div class="chip-wrap">{items}</div>', unsafe_allow_html=True)


@st.cache_data
def muat_data_analisis():
    if not os.path.exists(PATH_DATA_ANALISIS):
        return pd.DataFrame()
    try:
        return pd.read_csv(PATH_DATA_ANALISIS, encoding="utf-8-sig")
    except (UnicodeDecodeError, pd.errors.ParserError):
        return pd.DataFrame()


model, info = muat_model()
model_nama = info.get("model_nama", "Model klasifikasi")
akurasi = info.get("test", {}).get("accuracy")
macro_f1 = info.get("test", {}).get("macro_f1")
badge_akurasi = f'<span class="tag">Akurasi uji {akurasi:.1%}</span>' if akurasi is not None else ""
badge_f1 = f'<span class="tag">Macro-F1 {macro_f1:.3f}</span>' if macro_f1 is not None else ""

with st.sidebar:
    st.markdown("## 💬 Mobile JKN")
    st.caption("Ruang analisis ulasan pengguna")
    if info:
        st.markdown(f"""
        <div class="side-card">
          <div class="side-kicker">Model aktif</div>
          <div class="side-model">{html.escape(model_nama)}</div>
          <div class="side-count">{format_jumlah(info.get('n_total', 0))} ulasan pelatihan</div>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("<div class='side-kicker'>Menu utama</div>", unsafe_allow_html=True)
    halaman = st.radio(
        "Pilih halaman",
        ["🔎 Analisis ulasan", "📄 Analisis CSV", "📊 Performa model"],
        label_visibility="collapsed",
    )
    st.markdown("""
    <div class="side-note"><b>Tentang prediksi</b><br>
    Keyakinan di bawah 60% ditandai untuk ditinjau. Angka ini bukan akurasi model.<br><br>
    Label penelitian dibuat dari rating: 1–2 negatif, 4–5 positif. Rating 3 dikeluarkan.
    </div>
    """, unsafe_allow_html=True)

st.markdown(f"""
<div class="hero">
  <h1>Analisis Sentimen Ulasan Mobile JKN</h1>
  <p>Periksa opini pengguna lewat prediksi satu ulasan atau analisis banyak ulasan sekaligus.</p>
  <span class="tag">TF-IDF unigram + bigram</span><span class="tag">{html.escape(model_nama)}</span>
  {badge_akurasi}{badge_f1}
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error("Model belum tersedia. Pastikan `aplikasi/model.joblib` sudah dibuat dari notebook pelatihan.")
    st.stop()

ambang = AMBANG_YAKIN_DEFAULT

if halaman == "🔎 Analisis ulasan":
    kiri, kanan = st.columns([1.08, .92], gap="large")
    with kiri:
        st.subheader("Masukkan ulasan")
        st.caption("Pilih contoh atau tulis teks ulasan Mobile JKN.")
        contoh = {
            "Contoh positif": "Aplikasinya membantu, antrean online jadi mudah dan cepat.",
            "Contoh negatif": "Susah login, verifikasi wajah gagal terus dan aplikasi sering error.",
            "Contoh campuran": "Fiturnya bagus, tetapi proses masuk akun masih sering bermasalah.",
        }
        tombol = st.columns(3)
        for col, (label, teks_contoh) in zip(tombol, contoh.items()):
            if col.button(label, use_container_width=True):
                st.session_state["teks_input"] = teks_contoh
        teks = st.text_area("Teks ulasan", key="teks_input", height=150,
                            placeholder="Contoh: antrean online sangat membantu...")
        jalankan = st.button("Analisis sentimen", type="primary", use_container_width=True)

    with kanan:
        st.subheader("Hasil")
        if jalankan:
            if not teks.strip():
                st.warning("Tulis ulasan terlebih dahulu.")
            else:
                bersih = teks_utils.bersihkan_teks(teks)
                label, yakin, proba, kelas = prediksi(model, [teks])
                hasil_label = nama_label(label[0])
                if not bersih:
                    st.warning("Teks terlalu pendek atau hanya berisi kata umum. Hasil model tidak dapat diandalkan.")
                else:
                    if yakin[0] < ambang:
                        st.warning(f"Cenderung **{hasil_label}**, tetapi keyakinan model rendah ({yakin[0]:.1%}).")
                    elif hasil_label == "Positif":
                        st.success(f"Sentimen **{hasil_label}** · keyakinan {yakin[0]:.1%}")
                    else:
                        st.error(f"Sentimen **{hasil_label}** · keyakinan {yakin[0]:.1%}")
                    st.markdown("**Probabilitas tiap kelas**")
                    for kelas, p in zip(kelas, proba[0]):
                        st.caption(f"{nama_label(kelas)} · {p:.1%}")
                        st.progress(float(p))
                    st.session_state.setdefault("riwayat", []).insert(0, {
                        "ulasan": teks, "sentimen": hasil_label, "keyakinan": round(float(yakin[0]), 3)
                    })
                    st.session_state["riwayat"] = st.session_state["riwayat"][:10]
                    with st.expander("Lihat teks setelah prapemrosesan"):
                        st.code(bersih, language="text")
        else:
            st.info("Hasil prediksi akan muncul di sini setelah tombol analisis ditekan.")

    riwayat = st.session_state.get("riwayat", [])
    if riwayat:
        st.divider()
        st.subheader("Riwayat sesi ini")
        st.dataframe(pd.DataFrame(riwayat), use_container_width=True, hide_index=True)
        if st.button("Hapus riwayat"):
            st.session_state.pop("riwayat", None)
            st.rerun()

if halaman == "📄 Analisis CSV":
    st.subheader("Analisis ulasan dari CSV")
    st.write(f"Unggah CSV, pilih kolom ulasan, lalu proses hingga {format_jumlah(MAKS_BARIS_CSV)} baris.")
    contoh_csv = pd.DataFrame({"ulasan": ["Aplikasi mudah digunakan", "Tidak bisa login dan sering error"]})
    st.download_button("Unduh contoh format CSV", contoh_csv.to_csv(index=False).encode("utf-8-sig"),
                       "contoh_ulasan_mobile_jkn.csv", "text/csv")
    berkas = st.file_uploader("Pilih file CSV", type=["csv"], key="csv_upload")
    if berkas is not None:
        try:
            data = pd.read_csv(berkas, encoding="utf-8-sig")
        except UnicodeDecodeError:
            berkas.seek(0)
            data = pd.read_csv(berkas, encoding="latin-1")
        kolom_teks = [c for c in data.columns if pd.api.types.is_string_dtype(data[c])]
        if not kolom_teks:
            st.warning("CSV tidak memiliki kolom teks. Pastikan ada kolom ulasan atau komentar.")
        else:
            tebakan = next((c for c in kolom_teks if str(c).lower() in
                            ("content", "komentar", "ulasan", "review", "teks")), kolom_teks[0])
            pilih = st.selectbox("Kolom ulasan", kolom_teks, index=kolom_teks.index(tebakan))
            if len(data) > MAKS_BARIS_CSV:
                st.info(f"File berisi {format_jumlah(len(data))} baris; hanya {format_jumlah(MAKS_BARIS_CSV)} baris pertama yang diproses.")
            if st.button("Proses ulasan", type="primary"):
                batch = data.dropna(subset=[pilih]).head(MAKS_BARIS_CSV).copy()
                batch[pilih] = batch[pilih].astype(str).str.strip()
                batch = batch[batch[pilih].ne("")]
                if batch.empty:
                    st.warning("Tidak ada ulasan yang dapat diproses.")
                else:
                    with st.spinner("Menganalisis ulasan..."):
                        label, yakin, _, _ = prediksi(model, batch[pilih])
                    batch["sentimen"] = [nama_label(x) for x in label]
                    batch["keyakinan"] = yakin.round(3)
                    batch["perlu_ditinjau"] = batch["keyakinan"] < ambang
                    st.session_state["hasil_csv"] = batch

    hasil = st.session_state.get("hasil_csv")
    if hasil is not None and not hasil.empty:
        st.divider()
        st.subheader("Ringkasan hasil")
        total = len(hasil)
        pos = int((hasil["sentimen"] == "Positif").sum())
        neg = int((hasil["sentimen"] == "Negatif").sum())
        review = int(hasil["perlu_ditinjau"].sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total diproses", format_jumlah(total))
        m2.metric("Positif", format_jumlah(pos), f"{pos / total:.1%}")
        m3.metric("Negatif", format_jumlah(neg), f"{neg / total:.1%}")
        m4.metric("Keyakinan rendah", format_jumlah(review))
        st.caption(f"Penanda keyakinan rendah memakai batas tetap {ambang:.0%}.")
        c1, c2 = st.columns([.85, 1.15], gap="large")
        with c1:
            st.markdown("**Sebaran sentimen**")
            st.bar_chart(hasil["sentimen"].value_counts().reindex(["Positif", "Negatif"], fill_value=0),
                         color="#0f766e")
        with c2:
            st.markdown("**Filter hasil**")
            filter_label = st.multiselect("Sentimen", ["Positif", "Negatif"], default=["Positif", "Negatif"])
            hanya_rendah = st.checkbox("Tampilkan yang perlu ditinjau saja")
            tampilan = hasil[hasil["sentimen"].isin(filter_label)]
            if hanya_rendah:
                tampilan = tampilan[tampilan["perlu_ditinjau"]]
            st.dataframe(tampilan, use_container_width=True, height=330, hide_index=True)
        st.download_button("Unduh hasil analisis CSV", hasil.to_csv(index=False).encode("utf-8-sig"),
                           "hasil_sentimen_mobile_jkn.csv", "text/csv", type="primary")

if halaman == "📊 Performa model":
    st.subheader("Performa dan informasi model")
    if info:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model", model_nama)
        m2.metric("Akurasi uji", f"{info.get('test', {}).get('accuracy', 0):.2%}")
        m3.metric("Macro-F1", f"{info.get('test', {}).get('macro_f1', 0):.4f}")
        m4.metric("Data berlabel", format_jumlah(info.get("n_total", 0)))
        st.caption(f"Sumber: Google Play Store (`{info.get('app_id', '-')}`). Data latih {format_jumlah(info.get('n_train', 0))}; data uji {format_jumlah(info.get('n_test', 0))}. Label rating: 1–2 negatif, 4–5 positif; rating 3 dikeluarkan.")
        perbandingan = info.get("perbandingan", {})
        if perbandingan:
            st.markdown("**Perbandingan model pada pembagian data uji yang sama**")
            nama_model = {"NB": "Naive Bayes", "LR": "Logistic Regression"}
            tabel = pd.DataFrame([{"Model": nama_model.get(k, k), "Akurasi": v["accuracy"], "Macro-F1": v["macro_f1"]}
                                  for k, v in perbandingan.items()])
            st.dataframe(tabel.style.format({"Akurasi": "{:.2%}", "Macro-F1": "{:.4f}"}),
                         use_container_width=True, hide_index=True)
        if info.get("kata_penting"):
            st.markdown("**Kata yang paling berpengaruh pada model**")
            st.caption("Kata ini berasal dari koefisien Logistic Regression, bukan ukuran penyebab sentimen.")
            a, b = st.columns(2)
            with a:
                st.markdown("🟢 Kata terkait kelas positif")
                render_chips(info["kata_penting"].get("positif", []), "chip-pos")
            with b:
                st.markdown("🔴 Kata terkait kelas negatif")
                render_chips(info["kata_penting"].get("negatif", []), "chip-neg")
    st.divider()
    st.subheader("Eksplorasi data ulasan penelitian")
    data_analisis = muat_data_analisis()
    if data_analisis.empty or "Sentimen" not in data_analisis.columns:
        st.info("Grafik penelitian belum tersedia. Letakkan `data_bersih.csv` di folder utama proyek.")
    else:
        st.caption("Grafik berikut dihitung dari data_bersih.csv yang digunakan dalam analisis penelitian.")
        data_analisis["Sentimen"] = data_analisis["Sentimen"].astype(str).str.lower()
        hitung = data_analisis["Sentimen"].value_counts().reindex(["positif", "negatif"], fill_value=0)
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown("**Distribusi sentimen**")
            st.bar_chart(hitung.rename(index={"positif": "Positif", "negatif": "Negatif"}), color="#0f766e")
        with g2:
            st.markdown("**Jumlah ulasan per rating**")
            if "Rating" in data_analisis.columns:
                rating = pd.to_numeric(data_analisis["Rating"], errors="coerce").dropna().astype(int).value_counts().sort_index()
                st.bar_chart(rating, color="#0284c7")
            else:
                st.info("Kolom Rating tidak tersedia.")

        if "Tanggal" in data_analisis.columns:
            tanggal = pd.to_datetime(data_analisis["Tanggal"], errors="coerce")
            tren = (data_analisis.assign(Bulan=tanggal.dt.to_period("M").astype(str))
                    .dropna(subset=["Tanggal"])
                    .groupby(["Bulan", "Sentimen"]).size().unstack(fill_value=0)
                    .reindex(columns=["negatif", "positif"], fill_value=0)
                    .rename(columns={"negatif": "Negatif", "positif": "Positif"}))
            st.markdown("**Tren ulasan per bulan**")
            st.line_chart(tren, color=["#dc2626", "#0f766e"])

        if "Teks_Bersih" in data_analisis.columns:
            from collections import Counter
            kiri_kata, kanan_kata = st.columns(2, gap="large")
            for kolom, sentimen, judul, warna, target in [
                (kiri_kata, "negatif", "Kata yang sering muncul pada ulasan negatif", "#dc2626", "Negatif"),
                (kanan_kata, "positif", "Kata yang sering muncul pada ulasan positif", "#0f766e", "Positif"),
            ]:
                with kolom:
                    st.markdown(f"**{judul}**")
                    teks_sentimen = data_analisis.loc[data_analisis["Sentimen"] == sentimen, "Teks_Bersih"].dropna()
                    frekuensi = Counter(" ".join(teks_sentimen.astype(str)).split()).most_common(12)
                    if frekuensi:
                        tabel_kata = pd.DataFrame(frekuensi, columns=["Kata", "Frekuensi"]).set_index("Kata").sort_values("Frekuensi")
                        st.bar_chart(tabel_kata, color=warna)
                    else:
                        st.caption(f"Data {target.lower()} tidak tersedia.")
    with st.expander("Batasan interpretasi"):
        st.markdown("- Model hanya membedakan sentimen positif dan negatif; hasil berkeyakinan rendah perlu ditinjau.\n- Label dibuat otomatis dari rating bintang, bukan anotasi manual isi ulasan, sehingga dapat mengandung ketidaksesuaian.\n- Performa yang ditampilkan berasal dari pembagian data uji pada penelitian ini dan tidak menjamin akurasi yang sama pada data baru.")

