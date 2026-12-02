"""Prapemrosesan teks ulasan berbahasa Indonesia.

File ini dipakai oleh notebook pelatihan DAN aplikasi Streamlit, sehingga teks
diproses persis sama saat latihan dan saat prediksi (konsistensi train-inferensi).
Jangan mengubah file ini setelah model dilatih. Jika diubah, latih ulang model.
"""
import re
from functools import lru_cache

GUNAKAN_STEMMING = True   # ubah ke False jika ingin lebih cepat (latih ulang model setelahnya)

# --- Emoji dan emotikon menjadi token sentimen ---
EMOJI_POSITIF = ["😍", "😊", "😁", "😀", "😄", "👍", "👌", "👏", "🙏", "❤", "🥰", "😘", "💯", "🤩", "😃"]
EMOJI_NEGATIF = ["😡", "😠", "😭", "😢", "👎", "😞", "😔", "🤬", "😤", "😩", "😫", "😒", "😖"]
POLA_EMOTIKON_POSITIF = r"(:\)|:-\)|:D|=\)|\^_\^|\^\^)"
POLA_EMOTIKON_NEGATIF = r"(:\(|:-\(|:'\(|T_T)"

# --- Kamus normalisasi kata tidak baku (dari praktikum + istilah aplikasi) ---
KAMUS_SLANG = {
    # negasi
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak", "ngga": "tidak",
    "enggak": "tidak", "engga": "tidak", "tdk": "tidak", "tak": "tidak", "blm": "belum",
    "gabisa": "tidak bisa", "gbisa": "tidak bisa", "gaada": "tidak ada", "gada": "tidak ada",
    # penguat
    "bgt": "sekali", "bngt": "sekali", "banget": "sekali",
    # umum
    "yg": "yang", "dgn": "dengan", "utk": "untuk", "krn": "karena", "karna": "karena",
    "udh": "sudah", "udah": "sudah", "sdh": "sudah", "jg": "juga", "tp": "tapi",
    "sy": "saya", "trs": "terus", "trus": "terus", "klo": "kalau", "kalo": "kalau", "bs": "bisa",
    "lg": "lagi", "lgi": "lagi", "sm": "sama", "doang": "saja", "ok": "oke", "okey": "oke",
    "mantul": "mantap", "mantab": "mantap", "bgs": "bagus", "thx": "terima kasih",
    # istilah aplikasi
    "apk": "aplikasi", "app": "aplikasi", "apl": "aplikasi", "eror": "error", "erorr": "error",
    "lemot": "lambat", "lelet": "lambat", "ngelag": "lag",
}

# Kata negasi TIDAK dihapus sebagai stopword (penting untuk sentimen, mis. "tidak bisa login")
KATA_NEGASI = {"tidak", "belum", "tanpa", "bukan", "kurang", "jangan", "tak"}
TAMBAHAN_STOP = {"sih", "deh", "nih", "dong", "kok", "aja", "kak", "gan", "sis", "min", "nya"}

_stopwords = None
_stemmer = None


def _siapkan():
    """Memuat stopword dan stemmer sekali saja (lazy)."""
    global _stopwords, _stemmer
    if _stopwords is None:
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
        _stopwords = (set(StopWordRemoverFactory().get_stop_words()) | TAMBAHAN_STOP) - KATA_NEGASI
    if GUNAKAN_STEMMING and _stemmer is None:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        _stemmer = StemmerFactory().create_stemmer()


@lru_cache(maxsize=None)
def _stem(kata):
    return _stemmer.stem(kata)


def _ganti_emoji(teks):
    for e in EMOJI_POSITIF:
        teks = teks.replace(e, " emojipositif ")
    for e in EMOJI_NEGATIF:
        teks = teks.replace(e, " emojinegatif ")
    teks = re.sub(POLA_EMOTIKON_POSITIF, " emojipositif ", teks)
    teks = re.sub(POLA_EMOTIKON_NEGATIF, " emojinegatif ", teks)
    return teks


def tokens_bersih(teks):
    """Teks mentah -> daftar token bersih (cleansing, case folding, normalisasi, stopword, stemming)."""
    if not isinstance(teks, str):
        return []
    _siapkan()
    t = _ganti_emoji(teks)
    t = re.sub(r"http\S+|www\.\S+|@\w+|#\w+|\d+|[^\w\s]|_", " ", t)
    t = t.lower()
    t = re.sub(r"(.)\1{2,}", r"\1", t)                 # "bangetttt" -> "banget"
    token = re.findall(r"[a-z]+", t)
    token = [w for k in token for w in KAMUS_SLANG.get(k, k).split()]
    token = [k for k in token if k not in _stopwords]
    if GUNAKAN_STEMMING:
        token = [_stem(k) for k in token]
    return token


def bersihkan_teks(teks):
    """Dipakai sebagai `preprocessor` pada TfidfVectorizer: mengembalikan string."""
    return " ".join(tokens_bersih(teks))


if __name__ == "__main__":
    for contoh in ["Aplikasinya gak bisa login!!! verifikasi wajah gagal terus 😡",
                   "Bagus banget, daftar antrean online jadi mudah 👍"]:
        print(contoh, "->", bersihkan_teks(contoh))
