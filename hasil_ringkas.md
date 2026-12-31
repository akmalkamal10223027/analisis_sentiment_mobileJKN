# Hasil Ringkas Analisis Sentimen Mobile JKN

## Proses dan data

Sebanyak **5.000 ulasan** aplikasi Mobile JKN (`app.bpjs.mobile`) diambil dari Google Play Store. Data berisi nama, rating, komentar, dan tanggal. Komentar kosong dan duplikat dihapus. Rating 1-2 dilabeli **negatif**, rating 4-5 **positif**, dan rating 3 **netral** lalu dikeluarkan dari klasifikasi.

Teks dibersihkan dengan aturan yang sama pada notebook dan aplikasi melalui `teks_utils.py`: huruf kecil, penghapusan URL dan karakter selain huruf/angka, serta penghapusan stopword umum. Kata negasi tidak dihapus secara khusus. Setelah teks kosong hasil prapemrosesan dibuang, terdapat **3.770 ulasan** (2.033 negatif dan 1.737 positif). Data dibagi secara stratifikasi menjadi 3.016 data latih dan 754 data uji.

Fitur teks dibentuk dengan TF-IDF, unigram dan bigram (`ngram_range=(1, 2)`, `max_features=5000`, `min_df=2`). Naive Bayes dan Logistic Regression diuji pada pembagian data yang sama. Setelah evaluasi, Logistic Regression terpilih dan dilatih ulang menggunakan seluruh 3.770 ulasan untuk dipakai aplikasi.

## Hasil pengujian

| Model | Akurasi | Macro-F1 |
|---|---:|---:|
| Naive Bayes | 88,46% | 0,8816 |
| **Logistic Regression** | **90,32%** | **0,9022** |

Logistic Regression menghasilkan nilai akurasi dan Macro-F1 tertinggi pada data uji, sehingga menjadi model terpilih. Model aplikasi, notebook, dan metadata sekarang memakai prapemrosesan serta konfigurasi TF-IDF/model yang sama.

## Temuan ulasan

- Ulasan negatif sering memuat **daftar, susah, login, masuk,** dan **verifikasi**, yang berkaitan dengan akses akun dan pendaftaran.
- Ulasan positif sering memuat **membantu, mudah, bagus, cepat, pelayanan,** dan **memudahkan**.

Frekuensi kata menggambarkan istilah yang sering muncul, bukan bukti langsung penyebab sentimen.

## Kesimpulan dan batasan

Ulasan Mobile JKN dalam data penelitian mencakup sentimen positif dan negatif. Dengan TF-IDF, Logistic Regression mengungguli Naive Bayes pada pengujian yang sama (akurasi 90,32%; Macro-F1 0,9022). Keluhan banyak berkaitan dengan proses daftar, login, dan verifikasi; ulasan positif menyoroti kemudahan serta manfaat aplikasi.

Label dibuat dari rating bintang sebagai **label acuan otomatis**, bukan anotasi manual isi komentar. Ulasan netral tidak dimasukkan, dan hasil hanya mewakili data yang dianalisis; model masih dapat salah mengklasifikasikan ulasan.
