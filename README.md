# Cek Risiko Pembatalan Reservasi Hotel

Prototype project akhir **AM552 Data Science of IS** (UKSW, Ganjil 2026/2027), Kelompok 6.

Judul project: *Prediksi Pembatalan Reservasi Hotel Berdasarkan Karakteristik Pemesanan untuk Mendukung Strategi Overbooking dan Retensi Pelanggan*

| Nama | NIM |
|---|---|
| Bellatrix Jessica Victory Putri (ketua) | 682024030 |
| Pradika Maula Arrozaq | 682024112 |
| Elisabeth Meiliana Babai | 682024087 |

## Apa ini

Aplikasi web (Streamlit) yang memperkirakan **peluang sebuah reservasi hotel dibatalkan sebelum tamu tiba**, memakai model LightGBM yang dilatih pada dataset *Hotel Booking Demand* (City Hotel dan Resort Hotel di Portugal, 2015 sampai 2017). Hasilnya dipakai untuk dua keputusan:

- **Retensi**: reservasi dengan peluang batal di atas 0,303 dihubungi staf reservasi untuk konfirmasi.
- **Overbooking**: reservasi dengan peluang batal di atas 0,630 dipertimbangkan revenue manager sebagai kamar yang kemungkinan kosong.

Halaman aplikasi:

1. **Cek satu reservasi**: isi data pemesanan, lihat peluang batal, saran tindakan, dan faktor yang paling memengaruhi.
2. **Cek banyak reservasi**: unggah CSV, lihat daftar yang perlu dikonfirmasi dan perkiraan jumlah batal per tanggal kedatangan (dengan rentang 90%).
3. **Atur batas**: geser dua batas keputusan dan lihat precision dan recall pada data uji.
4. **Tentang model**: kinerja, batas keputusan, kolom paling berpengaruh, dan keterbatasan.

Data yang diunggah hanya diproses selama sesi dan tidak disimpan. Model tidak dilatih ulang di aplikasi.

## Isi repositori

```
app.py                    tampilan (4 halaman)
persiapan.py              pemeriksaan input, peluang, faktor penjelas, perkiraan per tanggal
model/model_pembatalan.joblib   model akhir (sama dengan notebook)
model/info_model.json           kategori, batas keputusan, angka kinerja
model/uji_ringkas.csv.gz        peluang dan hasil nyata data uji (untuk halaman Atur batas)
contoh_reservasi.csv      data contoh (reservasi uji, 1 sampai 14 Mei 2017)
template_reservasi.csv    contoh format file untuk diunggah
requirements.txt          versi library (dikunci sama dengan saat model dibuat)
.streamlit/config.toml    tema dan pengaturan
682024030_6_DS.ipynb      notebook CRISP-DM lengkap (Business Understanding sampai Deployment)
```

## Menjalankan di komputer

Butuh Python 3.12 atau 3.13.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Versi library sengaja dikunci. File model dari scikit-learn dan LightGBM hanya aman dibuka dengan versi yang sama seperti saat dibuat.

## Format file untuk unggah

Satu baris untuk tiap reservasi, dengan 23 kolom yang sama seperti dataset asli (lihat `template_reservasi.csv`). Ukuran file maksimal 20 MB, dan yang dihitung paling banyak 50.000 baris pertama. Kolom `children`, `country`, `agent`, dan `company` boleh kosong. Kolom tambahan yang boleh ada:

- `tanggal_datang` (2017-05-14), atau tiga kolom `arrival_date_year`, `arrival_date_month`, `arrival_date_day_of_month`, untuk perkiraan per tanggal.
- `is_canceled` (0 atau 1) jika hasil sebenarnya sudah diketahui.

## Catatan penting

- Hasil adalah perkiraan dari pola data 2015 sampai 2017. Pada uji per waktu (latih sampai 2016, uji 2017) kinerjanya turun, sehingga kedua batas perlu dicek ulang dengan data terbaru secara berkala.
- Model tidak mengenal kapasitas kamar dan biaya memindahkan tamu. Keputusan akhir tetap di tangan staf reservasi dan revenue manager.
