"""
persiapan.py
============
Bagian "otak" prototype: memeriksa input, menyiapkannya dengan aturan yang sama
seperti di notebook (bagian 3.1), lalu menghitung peluang batal memakai model
yang sama dengan notebook (model/model_pembatalan.joblib).

app.py hanya mengurus tampilan. Semua aturan data ada di file ini supaya
notebook (bagian 6) bisa menjalankan file yang sama pada data uji dan
membuktikan bahwa peluangnya identik dengan Bab 5.
"""
import json
import pathlib

import joblib
import numpy as np
import pandas as pd

FOLDER = pathlib.Path(__file__).resolve().parent
FILE_MODEL = FOLDER / "model" / "model_pembatalan.joblib"
FILE_INFO = FOLDER / "model" / "info_model.json"

# ---------------------------------------------------------------------------
# Kolom yang dipakai model (urutan sama dengan notebook)
# ---------------------------------------------------------------------------
KAT = ["hotel", "meal", "country", "market_segment", "distribution_channel",
       "reserved_room_type", "deposit_type", "customer_type", "agent", "company"]
ANGKA = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
         "children", "babies", "is_repeated_guest", "previous_cancellations",
         "previous_bookings_not_canceled", "days_in_waiting_list", "adr",
         "booking_changes", "total_of_special_requests"]
FITUR = KAT + ANGKA

# kolom bilangan bulat tak negatif (children boleh bertipe desimal seperti di data asli)
BULAT = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
         "children", "babies", "previous_cancellations", "previous_bookings_not_canceled",
         "days_in_waiting_list", "booking_changes", "total_of_special_requests"]

# kategori kecil yang pilihannya terbatas (huruf besar/kecil tidak dipermasalahkan)
KAT_TERBATAS = ["hotel", "meal", "market_segment", "distribution_channel",
                "reserved_room_type", "deposit_type", "customer_type"]

NAMA = {
    "hotel": "Jenis hotel", "meal": "Paket makan", "country": "Negara asal tamu",
    "market_segment": "Segmen pasar", "distribution_channel": "Saluran distribusi",
    "reserved_room_type": "Tipe kamar dipesan", "deposit_type": "Jenis deposit",
    "customer_type": "Tipe pelanggan", "agent": "Agen perjalanan", "company": "Perusahaan",
    "lead_time": "Hari sebelum menginap", "stays_in_weekend_nights": "Malam akhir pekan",
    "stays_in_week_nights": "Malam hari kerja", "adults": "Dewasa",
    "children": "Anak", "babies": "Bayi", "is_repeated_guest": "Tamu langganan",
    "previous_cancellations": "Batal sebelumnya",
    "previous_bookings_not_canceled": "Tidak batal sebelumnya",
    "days_in_waiting_list": "Hari di daftar tunggu", "adr": "Tarif rata-rata per malam",
    "booking_changes": "Perubahan pemesanan",
    "total_of_special_requests": "Permintaan khusus",
}

BULAN = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
         "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
         "januari": 1, "februari": 2, "maret": 3, "mei": 5, "juni": 6, "juli": 7,
         "agustus": 8, "oktober": 10, "desember": 12}

TINDAKAN_RENDAH = "Risiko rendah"
TINDAKAN_KONFIRMASI = "Hubungi untuk konfirmasi"
TINDAKAN_OVERBOOKING = "Kandidat overbooking"
URUTAN_TINDAKAN = [TINDAKAN_RENDAH, TINDAKAN_KONFIRMASI, TINDAKAN_OVERBOOKING]


class KolomKurang(Exception):
    """Dilempar saat file yang diunggah tidak punya semua kolom yang dibutuhkan."""
    def __init__(self, kolom):
        self.kolom = list(kolom)
        super().__init__("Kolom belum lengkap: " + ", ".join(self.kolom))


# ---------------------------------------------------------------------------
# Pemuatan model dan info
# ---------------------------------------------------------------------------
def muat_info():
    with open(FILE_INFO, encoding="utf-8") as f:
        return json.load(f)


def muat_model():
    return joblib.load(FILE_MODEL)


# ---------------------------------------------------------------------------
# Persiapan input (aturan sama dengan notebook 3.1)
# ---------------------------------------------------------------------------
def _teks_id(x):
    """agent/company: kosong -> 'Tanpa'; angka -> teks bilangan bulat ('9', bukan '9.0')."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "Tanpa"
    if pd.isna(x):
        return "Tanpa"
    s = str(x).strip()
    if s == "" or s.lower() in ("null", "nan", "none", "-", "tanpa", "tidak ada"):
        return "Tanpa"
    try:
        return str(int(float(s)))
    except ValueError:
        return s


def _kanonik(seri, daftar):
    """Samakan huruf besar/kecil dengan daftar kategori yang dikenal model."""
    peta = {str(k).strip().lower(): k for k in daftar}
    return seri.map(lambda v: peta.get(str(v).strip().lower(), str(v).strip()))


def siapkan(df_mentah, info=None):
    """
    Memeriksa dan menyiapkan tabel reservasi.

    Mengembalikan (X, status):
      X      : DataFrame berkolom FITUR untuk baris yang lolos pemeriksaan
               (indeks = nomor baris pada df_mentah, mulai 0)
      status : DataFrame untuk SEMUA baris (indeks sama) dengan kolom
               'lolos' (bool), 'alasan' (teks, kalau ditolak) dan 'catatan' (teks).
    Melempar KolomKurang kalau ada kolom wajib yang tidak ada.
    """
    info = info or muat_info()
    df = df_mentah.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.reset_index(drop=True)

    # children dan country boleh tidak ada isinya, tapi kolomnya tetap harus ada
    kurang = [k for k in FITUR if k not in df.columns]
    if kurang:
        raise KolomKurang(kurang)

    n = len(df)
    alasan = [[] for _ in range(n)]
    catatan = [[] for _ in range(n)]

    def tolak(mask, teks):
        for i in np.flatnonzero(np.asarray(mask)):
            alasan[i].append(teks)

    def catat(mask, teks):
        for i in np.flatnonzero(np.asarray(mask)):
            catatan[i].append(teks)

    X = pd.DataFrame(index=df.index)

    # --- kolom angka -------------------------------------------------------
    for k in ANGKA:
        asli = df[k]
        v = pd.to_numeric(asli, errors="coerce")
        kosong = asli.isna() | (asli.astype(str).str.strip() == "")
        if k == "children":                         # aturan 3.1.4: anak kosong -> 0
            v = v.fillna(0.0)
            tolak(~kosong & pd.to_numeric(asli, errors="coerce").isna(),
                  f"{NAMA[k]} harus berupa angka")
        else:
            tolak(kosong, f"{NAMA[k]} kosong")
            tolak(~kosong & v.isna(), f"{NAMA[k]} harus berupa angka (isinya: teks)")
        if k in BULAT:
            tolak(v.notna() & (v < 0), f"{NAMA[k]} tidak boleh negatif")
            tolak(v.notna() & (v >= 0) & (v != np.floor(v)), f"{NAMA[k]} harus bilangan bulat")
        X[k] = v

    tolak(X["is_repeated_guest"].notna() & ~X["is_repeated_guest"].isin([0, 1]),
          "Tamu langganan hanya boleh 0 atau 1")
    tolak(X["adr"].notna() & (X["adr"] < 0), "Tarif per malam tidak boleh negatif")

    total_tamu = X["adults"].fillna(0) + X["children"].fillna(0) + X["babies"].fillna(0)
    total_malam = X["stays_in_week_nights"].fillna(0) + X["stays_in_weekend_nights"].fillna(0)
    tolak(total_tamu == 0, "Total tamu 0 (dewasa + anak + bayi harus minimal 1)")
    tolak(total_malam == 0, "Total malam 0 (malam akhir pekan + hari kerja harus minimal 1)")

    # --- kolom kategori ----------------------------------------------------
    semua = info["semua_kategori"]
    for k in KAT:
        s = df[k]
        if k in ("agent", "company"):
            X[k] = s.map(_teks_id)
        elif k == "country":
            v = s.map(lambda x: "Unknown" if pd.isna(x) or str(x).strip() == "" else str(x).strip().upper())
            X[k] = v
        else:
            kosong = s.isna() | (s.astype(str).str.strip() == "")
            tolak(kosong, f"{NAMA[k]} kosong")
            v = _kanonik(s.fillna("").astype(str), semua[k])
            if k == "meal":                                  # aturan 3.1.4: Undefined = SC
                v = v.replace("Undefined", "SC")
            X[k] = v
    tolak(~X["hotel"].isin(["City Hotel", "Resort Hotel"]) & (X["hotel"] != ""),
          "Hotel harus 'City Hotel' atau 'Resort Hotel'")

    # --- catatan: kategori yang belum pernah dilihat model ------------------
    dikenal = info["kategori_dikenal"]
    for k in KAT:
        if k in ("agent", "company"):
            tanpa = X[k] == "Tanpa"
            asing = ~tanpa & ~X[k].isin(dikenal[k])
        elif k == "country":
            asing = (X[k] != "Unknown") & ~X[k].isin(dikenal[k])
        else:
            asing = (X[k] != "") & ~X[k].isin(dikenal[k])
        if k in KAT_TERBATAS and k != "hotel":
            catat(asing, f"{NAMA[k]} tidak dikenal model; diperlakukan sebagai kategori jarang")
        elif k in ("country", "agent", "company"):
            catat(asing, f"{NAMA[k]} jarang atau baru; diperlakukan sebagai kategori jarang")

    catat(X["lead_time"].between(0, 7), "Lead time 0 sampai 7 hari: model paling sering meleset di kelompok ini")
    catat(X["market_segment"].isin(["Direct", "Corporate"]),
          "Segmen Direct/Corporate: peluang batal lebih sulit ditebak model")
    catat(X["lead_time"] > 365, "Lead time lebih dari setahun: sangat jarang di data latih (kurang dari 1%)")
    catat(total_tamu > 10, "Lebih dari 10 tamu dalam satu reservasi: sangat jarang di data latih")
    catat(total_malam > 30, "Menginap lebih dari 30 malam: sangat jarang di data latih")
    catat(X["adr"] > 500, "Tarif per malam di atas 500: hampir tidak ada di data latih; hasil kurang dapat diandalkan")

    status = pd.DataFrame({
        "lolos": [len(a) == 0 for a in alasan],
        "alasan": ["; ".join(a) for a in alasan],
        "catatan": ["; ".join(c) for c in catatan],
    })
    bersih = X.loc[status["lolos"], FITUR].copy()
    for k in BULAT:
        if k != "children":
            bersih[k] = bersih[k].astype("int64")
    bersih["is_repeated_guest"] = bersih["is_repeated_guest"].astype("int64")
    bersih["children"] = bersih["children"].astype("float64")
    bersih["adr"] = bersih["adr"].astype("float64")
    return bersih, status


def ambil_tanggal(df_mentah):
    """
    Mencari tanggal kedatangan di file yang diunggah. Dua bentuk yang dikenal:
    kolom 'tanggal_datang' (2017-08-15) atau tiga kolom data asli
    (arrival_date_year, arrival_date_month, arrival_date_day_of_month).
    Mengembalikan Series tanggal (NaT kalau gagal dibaca) atau None kalau kolomnya tidak ada.
    """
    kolom = {str(c).strip().lower(): c for c in df_mentah.columns}
    if "tanggal_datang" in kolom:
        return pd.to_datetime(df_mentah[kolom["tanggal_datang"]], errors="coerce").reset_index(drop=True)
    perlu = ["arrival_date_year", "arrival_date_month", "arrival_date_day_of_month"]
    if all(p in kolom for p in perlu):
        th = pd.to_numeric(df_mentah[kolom[perlu[0]]], errors="coerce")
        bl = df_mentah[kolom[perlu[1]]].map(
            lambda v: BULAN.get(str(v).strip().lower(), pd.to_numeric(v, errors="coerce")))
        tg = pd.to_numeric(df_mentah[kolom[perlu[2]]], errors="coerce")
        tabel = pd.DataFrame({"year": th, "month": pd.to_numeric(bl, errors="coerce"), "day": tg})
        return pd.to_datetime(tabel, errors="coerce").reset_index(drop=True)
    return None


# ---------------------------------------------------------------------------
# Prediksi, tindakan, dan faktor penjelas
# ---------------------------------------------------------------------------
def hitung_peluang(model, X):
    """Peluang batal (0-1) untuk setiap baris X."""
    return model.predict_proba(X[FITUR])[:, 1]


def tentukan_tindakan(p, batas_retensi, batas_overbooking):
    """Tiga label sesuai batas keputusan Bab 4-5."""
    p = np.asarray(p, dtype=float)
    return np.where(p >= batas_overbooking, TINDAKAN_OVERBOOKING,
                    np.where(p >= batas_retensi, TINDAKAN_KONFIRMASI, TINDAKAN_RENDAH))


def _peta_asal(model):
    """Menghubungkan tiap kolom hasil one-hot ke kolom asalnya."""
    nama = model.named_steps["pre"].get_feature_names_out()
    asal = []
    for n in nama:
        grup, sisa = n.split("__", 1)
        asal.append(sisa if grup == "angka" else max((k for k in KAT if sisa.startswith(k + "_")), key=len))
    return np.array(asal)


def hitung_faktor(model, X):
    """
    Sumbangan tiap kolom asli terhadap peluang (skala log-odds, dari pred_contrib
    bawaan LightGBM; setara nilai SHAP). Positif = menaikkan peluang batal.
    Mengembalikan (tabel_sumbangan[n x 23], nilai_dasar[n]).
    """
    pre, lgb = model.named_steps["pre"], model.named_steps["model"]
    kontribusi = lgb.predict(pre.transform(X[FITUR]), pred_contrib=True)
    asal = _peta_asal(model)
    tabel = pd.DataFrame({k: kontribusi[:, :-1][:, asal == k].sum(axis=1) for k in FITUR}, index=X.index)
    return tabel, kontribusi[:, -1]


def nilai_tampil(k, v):
    """Teks ramah untuk nilai satu kolom (dipakai di penjelasan faktor)."""
    if k == "adr":
        return f"{v:,.0f}".replace(",", ".") + " per malam"
    if k == "lead_time":
        return f"{int(v)} hari"
    if k in ("stays_in_weekend_nights", "stays_in_week_nights"):
        return f"{int(v)} malam"
    if k == "is_repeated_guest":
        return "ya" if int(v) == 1 else "bukan"
    if k in ("agent", "company"):
        return "tanpa" if v == "Tanpa" else f"ID {v}"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return str(int(v)) if float(v).is_integer() else f"{v:.1f}"
    return str(v)


# ---------------------------------------------------------------------------
# Perkiraan jumlah pembatalan per tanggal (Poisson-binomial)
# ---------------------------------------------------------------------------
def sebaran_jumlah_batal(peluang):
    """Peluang tepat k pembatalan, k = 0..n, kalau tiap reservasi batal sendiri-sendiri."""
    d = np.zeros(len(peluang) + 1)
    d[0] = 1.0
    for q in peluang:
        d[1:] = d[1:] * (1 - q) + d[:-1] * q
        d[0] *= (1 - q)
    return d


def rentang_batal(peluang, tingkat=0.90):
    """Batas bawah dan atas jumlah batal (rentang `tingkat`, bawaan 90%)."""
    d = np.cumsum(sebaran_jumlah_batal(np.asarray(peluang, dtype=float)))
    sisa = (1 - tingkat) / 2
    return int(np.searchsorted(d, sisa)), int(np.searchsorted(d, 1 - sisa))


def perkiraan_per_tanggal(tanggal, hotel, peluang, batas_retensi, batas_overbooking, tingkat=0.90):
    """Tabel per tanggal kedatangan dan hotel: jumlah reservasi, perkiraan batal, rentang, jumlah ditandai."""
    g = pd.DataFrame({"tanggal": pd.to_datetime(tanggal).dt.normalize().to_numpy(),
                      "hotel": np.asarray(hotel), "p": np.asarray(peluang, dtype=float)})
    g = g.dropna(subset=["tanggal"])
    baris = []
    for (t, h), gg in g.groupby(["tanggal", "hotel"]):
        lo, hi = rentang_batal(gg["p"].to_numpy(), tingkat)
        baris.append({"tanggal": t, "hotel": h, "reservasi": len(gg),
                      "perkiraan_batal": gg["p"].sum(), "bawah": lo, "atas": hi,
                      "perlu_konfirmasi": int((gg["p"] >= batas_retensi).sum()),
                      "kandidat_overbooking": int((gg["p"] >= batas_overbooking).sum())})
    return pd.DataFrame(baris)


def prediksi_tabel(df_mentah, model=None, info=None, batas_retensi=None, batas_overbooking=None):
    """
    Jalur lengkap untuk file/tabel: siapkan -> peluang -> tindakan.
    Mengembalikan (hasil, status) dengan hasil berisi semua baris yang lolos
    (kolom asli + peluang + tindakan) dan status untuk semua baris.
    """
    info = info or muat_info()
    model = model or muat_model()
    br = info["batas_keputusan"]["Retensi"] if batas_retensi is None else batas_retensi
    bo = info["batas_keputusan"]["Overbooking"] if batas_overbooking is None else batas_overbooking
    X, status = siapkan(df_mentah, info)
    hasil = X.copy()
    if len(X):
        hasil["peluang_batal"] = hitung_peluang(model, X)
        hasil["tindakan"] = tentukan_tindakan(hasil["peluang_batal"], br, bo)
    return hasil, status
