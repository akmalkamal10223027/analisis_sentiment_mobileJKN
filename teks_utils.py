"""Shared Indonesian text cleaning for notebook training and app inference."""

import re

STOPWORDS_UMUM = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "untuk", "dengan", "pada",
    "saya", "aku", "kami", "kita", "anda", "nya", "ada", "jadi", "karena",
    "sudah", "saja", "juga", "sangat", "lebih", "agar", "atau", "dalam", "akan",
}


def bersihkan_teks(teks):
    """Normalize a review with the same rules during training and prediction."""
    teks = str(teks).lower()
    teks = re.sub(r"http\S+|www\S+", " ", teks)
    teks = re.sub(r"[^a-z0-9\s]", " ", teks)
    token = [kata for kata in teks.split() if kata not in STOPWORDS_UMUM and len(kata) > 1]
    return " ".join(token)
