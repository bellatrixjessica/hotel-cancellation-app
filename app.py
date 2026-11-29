"""
Prototype: Cek Risiko Pembatalan Reservasi Hotel
Kelompok 6 - AM552 Data Science of IS (UKSW)

app.py hanya mengurus tampilan. Aturan data dan perhitungan ada di persiapan.py,
model ada di model/model_pembatalan.joblib (sama dengan notebook).
"""
import io

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import persiapan as P

BIRU, BIRU_TUA, ORANYE = "#257de0", "#154c8c", "#f47230"
TEKS, ABU, GARIS = "#1e293b", "#64748b", "#e2e8f0"

st.set_page_config(page_title="Cek Risiko Batal Reservasi Hotel", page_icon=":material/hotel:",
                   layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# Gaya tampilan
# ---------------------------------------------------------------------------
CSS = f"""
<style>
.block-container {{ padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1200px; }}
[data-testid="stSidebar"] {{ background: #f4f8fd; }}
.hero {{ background: linear-gradient(115deg, {BIRU_TUA} 0%, {BIRU} 75%); color: #fff; border-radius: 18px;
        padding: 1.5rem 1.8rem 1.4rem; margin: 0 0 1.3rem; }}
.hero .atas {{ font-size: .8rem; letter-spacing: .08em; text-transform: uppercase; opacity: .8; margin-bottom: .25rem; }}
.hero .judul {{ font-size: 1.75rem; font-weight: 750; line-height: 1.2; margin: 0 0 .35rem; }}
.hero .isi {{ font-size: 1rem; opacity: .92; margin: 0; max-width: 46rem; line-height: 1.5; }}
.hero .langkah {{ display: flex; gap: .6rem; flex-wrap: wrap; margin-top: .9rem; }}
.hero .langkah span {{ background: rgba(255,255,255,.16); border-radius: 999px; padding: .25rem .8rem; font-size: .85rem; }}
.kartu {{ background: #fff; border: 1px solid {GARIS}; border-radius: 18px; padding: 1.2rem 1.4rem 1.3rem;
         box-shadow: 0 6px 22px rgba(21,76,140,.09); }}
.kartu .baris {{ display: flex; justify-content: space-between; align-items: flex-start; gap: .4rem 1rem; flex-wrap: wrap; }}
.kartu .label {{ color: {ABU}; font-size: .85rem; font-weight: 600; }}
.kartu .angka {{ font-size: 3.6rem; font-weight: 800; line-height: 1.05; color: {TEKS}; }}
.kartu .ringkas {{ color: {TEKS}; font-size: .95rem; line-height: 1.5; margin: .9rem 0 0; }}
.chip {{ display: inline-block; border-radius: 999px; padding: .32rem .85rem; font-size: .85rem; font-weight: 700; white-space: nowrap; }}
.chip-rendah {{ background: #e3eefc; color: {BIRU_TUA}; }}
.chip-konfirmasi {{ background: #fde6d8; color: #9a3d0b; }}
.chip-overbooking {{ background: {ORANYE}; color: #fff; }}
.meter {{ position: relative; height: 14px; border-radius: 999px; margin: 1.1rem 0 2.7rem; display: flex; overflow: visible; }}
.meter .z1 {{ background: #cfe0f8; border-radius: 999px 0 0 999px; }}
.meter .z2 {{ background: #f9cfb6; }}
.meter .z3 {{ background: {ORANYE}; border-radius: 0 999px 999px 0; }}
.meter .penanda {{ position: absolute; top: -5px; width: 24px; height: 24px; margin-left: -12px; border-radius: 50%;
                  background: {TEKS}; border: 4px solid #fff; box-shadow: 0 2px 8px rgba(0,0,0,.28); }}
.meter .tanda {{ position: absolute; top: 20px; font-size: .72rem; color: {ABU}; transform: translateX(-50%); white-space: nowrap; text-align: center; line-height: 1.15; }}
.saran {{ border-left: 5px solid {BIRU}; background: #f4f8fd; border-radius: 0 12px 12px 0; padding: .8rem 1rem; margin-top: .9rem;
         color: {TEKS}; font-size: .93rem; line-height: 1.5; }}
.saran.konfirmasi {{ border-color: #f6a574; background: #fff6f0; }}
.saran.overbooking {{ border-color: {ORANYE}; background: #fff1e8; }}
.saran b {{ font-weight: 700; }}
.catatan {{ background: #fffbea; border: 1px solid #f3e3a1; border-radius: 12px; padding: .55rem .9rem; margin-top: .6rem;
           color: #6b5a12; font-size: .88rem; line-height: 1.45; }}
.kecil {{ color: {ABU}; font-size: .85rem; line-height: 1.45; }}
.status-sisi {{ background: #fff; border: 1px solid {GARIS}; border-radius: 14px; padding: .8rem .95rem; font-size: .85rem; color: {TEKS}; line-height: 1.5; }}
.status-sisi .judul {{ font-weight: 700; margin-bottom: .2rem; }}
.status-sisi .nilai {{ color: {BIRU_TUA}; font-weight: 700; }}
.langkah-kartu {{ background: #fff; border: 1px solid {GARIS}; border-radius: 16px; padding: 1.1rem 1.2rem; height: 100%; }}
.langkah-kartu .no {{ display: inline-flex; width: 1.8rem; height: 1.8rem; align-items: center; justify-content: center;
                     background: {BIRU}; color: #fff; border-radius: 50%; font-weight: 700; margin-bottom: .5rem; }}
.langkah-kartu h4 {{ margin: 0 0 .25rem; font-size: 1.02rem; color: {TEKS}; }}
.langkah-kartu p {{ margin: 0; color: {ABU}; font-size: .9rem; line-height: 1.45; }}
div[data-testid="stColumn"]:has(.penanda-sticky) {{ position: sticky; top: 4.2rem; align-self: flex-start; }}
[data-testid="stMetric"] {{ background: #fff; }}
[data-testid="stMetricValue"] {{ font-size: 1.85rem; }}
[data-testid="stMetricLabel"] p {{ font-size: .85rem; }}
footer {{ visibility: hidden; }}
.st-key-form_reservasi [data-testid="stHorizontalBlock"] {{ align-items: flex-end; }}
</style>
"""

# ---------------------------------------------------------------------------
# Pembantu umum
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model...")
def muat():
    return P.muat_model(), P.muat_info()


@st.cache_data(show_spinner=False)
def muat_uji():
    uji = pd.read_csv(P.FOLDER / "model" / "uji_ringkas.csv.gz")
    return uji["p"].to_numpy(), uji["y"].to_numpy()


MODEL, INFO = muat()
BATAS_BAWAAN = {"Retensi": INFO["batas_keputusan"]["Retensi"], "Overbooking": INFO["batas_keputusan"]["Overbooking"]}


def ribu(n):
    """Angka bulat dengan pemisah ribuan titik: 17328 -> 17.328."""
    return f"{int(n):,}".replace(",", ".")


def koma(x, d=1):
    return f"{x:,.{d}f}".replace(",", "#").replace(".", ",").replace("#", ".")


def persen(x, d=0):
    return koma(x * 100, d) + "%"


def desimal(x, d=3):
    return koma(x, d)


def batas_pakai():
    """Batas yang sedang dipakai (bawaan, atau hasil atur batas di halaman 3)."""
    return st.session_state.get("batas_pakai", BATAS_BAWAAN)


def batas_diatur():
    b = batas_pakai()
    return any(abs(b[k] - BATAS_BAWAAN[k]) > 1e-9 for k in BATAS_BAWAAN)


def ukuran_di_uji(batas):
    """Persentase ditandai, precision, dan recall pada data uji untuk satu batas."""
    p, y = muat_uji()
    t = p >= batas
    n = int(t.sum())
    prec = float(y[t].mean()) if n else float("nan")
    rec = float(t[y == 1].mean())
    return {"ditandai": t.mean(), "jumlah": n, "precision": prec, "recall": rec}


def kelas_tindakan(t):
    return {P.TINDAKAN_RENDAH: "rendah", P.TINDAKAN_KONFIRMASI: "konfirmasi", P.TINDAKAN_OVERBOOKING: "overbooking"}[t]


def hero(atas, judul, isi, langkah=None):
    chips = "".join(f"<span>{s}</span>" for s in (langkah or []))
    blok = f'<div class="langkah">{chips}</div>' if chips else ""
    st.html(f'<div class="hero"><div class="atas">{atas}</div><div class="judul">{judul}</div><p class="isi">{isi}</p>{blok}</div>')


def catatan_kaki():
    st.caption("Prototype untuk tugas AM552 Data Science of IS. Hasilnya adalah perkiraan dari pola data 2015 sampai 2017; "
               "keputusan akhir tetap di tangan staf reservasi dan revenue manager.")


# Pilihan tampilan untuk kolom kategori
LABEL = {
    "deposit_type": {"No Deposit": "Tanpa deposit", "Non Refund": "Non Refund", "Refundable": "Refundable"},
    "meal": {"BB": "BB – sarapan", "HB": "HB – sarapan + 1 makan", "FB": "FB – tiga kali makan", "SC": "SC – tanpa paket makan"},
    "market_segment": {"Online TA": "Online TA – biro online", "Offline TA/TO": "Offline TA/TO",
                       "Direct": "Direct – langsung", "Corporate": "Corporate – perusahaan", "Groups": "Groups – rombongan",
                       "Complementary": "Complementary – gratis", "Aviation": "Aviation"},
    "distribution_channel": {"TA/TO": "TA/TO – lewat biro", "Direct": "Direct – langsung", "Corporate": "Corporate",
                             "GDS": "GDS – sistem global"},
    "customer_type": {"Transient": "Transient – individu", "Transient-Party": "Transient-Party",
                      "Contract": "Contract – ada kontrak", "Group": "Group – rombongan"},
}


def nama_negara(kode):
    return INFO["nama_negara"].get(kode, kode)


def teks_nilai(k, v):
    """Teks ramah untuk satu nilai di penjelasan faktor."""
    if k == "country":
        return nama_negara(v)
    if k in LABEL and v in LABEL[k]:
        return LABEL[k][v].split(" – ")[0]
    return P.nilai_tampil(k, v)


# ---------------------------------------------------------------------------
# HALAMAN 1 - Cek satu reservasi
# ---------------------------------------------------------------------------
DEFAULT_FORM = {
    "f_hotel": "City Hotel", "f_lead": 16, "f_deposit": "No Deposit", "f_perubahan": 0, "f_khusus": 2, "f_tunggu": 0,
    "f_wkend": 1, "f_wkday": 1, "f_dewasa": 2, "f_anak": 0, "f_bayi": 0, "f_meal": "SC", "f_kamar": "A", "f_adr": 120.0,
    "f_segmen": "Online TA", "f_saluran": "TA/TO", "f_tipe": "Transient", "f_negara": "AUT", "f_agen": "9", "f_perusahaan": "Tanpa",
    "f_langganan": False, "f_batal_lalu": 0, "f_tidak_batal_lalu": 0,
}
CONTOH = {
    "Peluang rendah": {},
    "Perlu konfirmasi": {"f_lead": 117, "f_khusus": 1, "f_wkday": 4, "f_wkend": 1, "f_adr": 108.0, "f_negara": "NOR"},
    "Overbooking": {"f_lead": 40, "f_khusus": 0, "f_wkday": 3, "f_wkend": 0, "f_adr": 134.1, "f_negara": "CHN"},
}


def terapkan_contoh(nama):
    st.session_state.update({**DEFAULT_FORM, **CONTOH[nama]})


def pulihkan_form():
    simpan = st.session_state.get("form_simpan", {})
    for k, v in DEFAULT_FORM.items():
        if k not in st.session_state:
            st.session_state[k] = simpan.get(k, v)


def simpan_form():
    st.session_state["form_simpan"] = {k: st.session_state[k] for k in DEFAULT_FORM if k in st.session_state}


def opsi(kolom, lebih=None):
    return list(INFO["kategori_dikenal"][kolom]) + (lebih or [])


def baris_dari_form():
    s = st.session_state
    negara = s["f_negara"]
    return pd.DataFrame([{
        "hotel": s["f_hotel"], "meal": s["f_meal"], "country": "Unknown" if negara == "Unknown" else negara,
        "market_segment": s["f_segmen"], "distribution_channel": s["f_saluran"], "reserved_room_type": s["f_kamar"],
        "deposit_type": s["f_deposit"], "customer_type": s["f_tipe"],
        "agent": "Tanpa" if s["f_agen"] == "Tanpa" else s["f_agen"],
        "company": "Tanpa" if s["f_perusahaan"] == "Tanpa" else s["f_perusahaan"],
        "lead_time": s["f_lead"], "stays_in_weekend_nights": s["f_wkend"], "stays_in_week_nights": s["f_wkday"],
        "adults": s["f_dewasa"], "children": s["f_anak"], "babies": s["f_bayi"], "is_repeated_guest": int(s["f_langganan"]),
        "previous_cancellations": s["f_batal_lalu"], "previous_bookings_not_canceled": s["f_tidak_batal_lalu"],
        "days_in_waiting_list": s["f_tunggu"], "adr": s["f_adr"], "booking_changes": s["f_perubahan"],
        "total_of_special_requests": s["f_khusus"],
    }])


def meter_html(p, br, bo):
    kiri = lambda v: f"{max(0.0, min(1.0, v)) * 100:.2f}%"
    mepet = (bo - br) < 0.12  # supaya dua tulisan batas tidak bertumpuk
    return f"""
    <div class="meter">
      <div class="z1" style="width:{kiri(br)}"></div>
      <div class="z2" style="width:{(bo - br) * 100:.2f}%"></div>
      <div class="z3" style="width:{(1 - bo) * 100:.2f}%"></div>
      <div class="penanda" style="left:{kiri(p)}"></div>
      <div class="tanda" style="left:0%;transform:none">0%</div>
      <div class="tanda" style="left:{kiri(br)}">konfirmasi<br>&ge; {persen(br)}</div>
      <div class="tanda" style="left:{kiri(bo)};{'margin-top:26px' if mepet else ''}">overbooking<br>&ge; {persen(bo)}</div>
      <div class="tanda" style="left:100%;transform:translateX(-100%)">100%</div>
    </div>"""


def teks_saran(tindakan, br, bo):
    if tindakan == P.TINDAKAN_RENDAH:
        return ("<b>Belum perlu tindakan khusus.</b> Peluang batalnya di bawah batas konfirmasi "
                f"({desimal(br)}). Pantau seperti reservasi biasa.")
    if tindakan == P.TINDAKAN_KONFIRMASI:
        u = ukuran_di_uji(br)
        return ("<b>Sebaiknya dihubungi untuk konfirmasi.</b> Peluang batalnya di atas batas konfirmasi "
                f"({desimal(br)}). Pada data uji, dari 100 reservasi yang ditandai seperti ini sekitar {koma(u['precision'] * 100, 0)} memang batal "
                "dan sisanya tetap datang, jadi pesannya konfirmasi yang ramah, bukan dugaan bahwa tamu akan batal.")
    u = ukuran_di_uji(bo)
    return ("<b>Layak diperhitungkan untuk overbooking.</b> Peluang batalnya di atas batas overbooking "
            f"({desimal(bo)}), dan juga cukup tinggi untuk dikonfirmasi lebih dulu. Pada data uji, dari 100 reservasi yang ditandai seperti ini sekitar "
            f"{koma(u['precision'] * 100, 0)} memang batal; sisanya tetap datang, dan inilah risiko tamu tidak kebagian kamar. "
            "Berapa kamar yang boleh dijual lebih tetap keputusan revenue manager.")


def grafik_faktor(kontribusi, X_baris, n=6):
    s = kontribusi.reindex(kontribusi.abs().sort_values(ascending=False).index).head(n)
    d = pd.DataFrame({
        "Faktor": [f"{P.NAMA[k]}: {teks_nilai(k, X_baris[k])}" for k in s.index],
        "Pengaruh": s.to_numpy(),
        "Arah": np.where(s.to_numpy() >= 0, "Menaikkan peluang", "Menurunkan peluang"),
    })
    batas = float(max(d["Pengaruh"].abs().max(), 0.3)) * 1.08
    dasar = alt.Chart(d).encode(
        y=alt.Y("Faktor:N", sort=None, axis=alt.Axis(title=None, labelLimit=300, labelFontSize=13, ticks=False, domain=False)),
        x=alt.X("Pengaruh:Q", scale=alt.Scale(domain=[-batas, batas]),
                axis=alt.Axis(title=None, labels=False, ticks=False, grid=False, domain=False)))
    batang = dasar.mark_bar(cornerRadiusEnd=5, size=20).encode(
        color=alt.Color("Arah:N", scale=alt.Scale(domain=["Menaikkan peluang", "Menurunkan peluang"], range=[ORANYE, BIRU]), legend=None),
        tooltip=[alt.Tooltip("Faktor:N"), alt.Tooltip("Arah:N"), alt.Tooltip("Pengaruh:Q", format="+.2f", title="Skor pengaruh")])
    nol = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#94a3b8").encode(x="x:Q")
    return (batang + nol).properties(height=40 * len(d)).configure_view(stroke=None)


def panel_hasil(row):
    X, status = P.siapkan(row, INFO)
    if not status.loc[0, "lolos"]:
        st.error("Data belum bisa dihitung: " + status.loc[0, "alasan"] + ".")
        return
    p = float(P.hitung_peluang(MODEL, X)[0])
    b = batas_pakai()
    br, bo = b["Retensi"], b["Overbooking"]
    t = P.tentukan_tindakan([p], br, bo)[0]
    kls = kelas_tindakan(t)
    seratus = int(round(p * 100))
    st.html(f"""
    <div class="kartu">
      <div class="baris">
        <div><div class="label">Peluang dibatalkan</div><div class="angka">{persen(p)}</div></div>
        <div style="padding-top:.2rem"><span class="chip chip-{kls}">{t}</span></div>
      </div>
      {meter_html(p, br, bo)}
      <p class="ringkas" style="margin-top:.2rem">Artinya, dari 100 reservasi dengan ciri seperti ini, sekitar <b>{seratus}</b> diperkirakan batal.</p>
      <div class="saran {kls}">{teks_saran(t, br, bo)}</div>
    </div>""")
    for c in [c for c in status.loc[0, "catatan"].split("; ") if c]:
        st.html(f'<div class="catatan">&#9888;&nbsp; {c}.</div>')

    kontribusi, _ = P.hitung_faktor(MODEL, X)
    k = kontribusi.iloc[0]
    st.markdown("##### Apa yang paling mempengaruhi angka ini?")
    st.altair_chart(grafik_faktor(k, X.iloc[0]), width="stretch")
    st.html(f'<div class="kecil" style="margin-top:-.3rem"><span style="color:{ORANYE};font-weight:700">&#9632;</span> menaikkan peluang batal&nbsp;&nbsp;&nbsp;&nbsp;'
            f'<span style="color:{BIRU};font-weight:700">&#9632;</span> menurunkan peluang batal</div>')
    naik = [P.NAMA[x].lower() for x in k[k > 0].sort_values(ascending=False).index[:2]]
    turun = [P.NAMA[x].lower() for x in k[k < 0].sort_values().index[:2]]
    kalimat = []
    if naik:
        kalimat.append("Yang paling menaikkan peluang: " + " dan ".join(naik) + ".")
    if turun:
        kalimat.append("Yang paling menurunkan: " + " dan ".join(turun) + ".")
    st.caption(" ".join(kalimat))
    with st.expander("Cara membaca grafik ini"):
        st.markdown(
            "- Batang **oranye** menaikkan peluang batal dibanding reservasi rata-rata, batang **biru** menurunkannya. "
            "Makin panjang, makin kuat pengaruhnya pada skor model.\n"
            "- Ini menjelaskan **cara model menghitung**, bukan sebab tamu membatalkan. Misalnya agen tertentu terlihat menaikkan peluang, "
            "bukan berarti agen itu yang membuat tamu batal; agen, negara, dan segmen pasar saling berkaitan.\n"
            "- Grafik ini hanya menampilkan enam faktor terbesar, dihitung dengan `pred_contrib` bawaan LightGBM (setara nilai SHAP di Bab 5).")


def halaman_satu():
    hero("Cek satu reservasi", "Seberapa besar kemungkinan reservasi ini dibatalkan?",
         "Isi data pemesanan di sebelah kiri. Hasilnya langsung muncul di sebelah kanan, lengkap dengan alasannya dan saran tindakan.",
         ["1  Isi data atau pilih contoh", "2  Lihat peluang batal", "3  Ikuti saran tindakan"])
    pulihkan_form()
    kiri, kanan = st.columns([1.2, 1], gap="large")

    with kiri:
        st.markdown("##### Isi data reservasi")
        st.caption("Belum punya data? Coba salah satu contoh (mirip reservasi di data uji):")
        c = st.columns(len(CONTOH))
        for i, nama in enumerate(CONTOH):
            c[i].button(nama, on_click=terapkan_contoh, args=(nama,), width="stretch", key=f"contoh_{i}")

        with st.container(key="form_reservasi"):
            t1, t2, t3, t4 = st.tabs([":material/event: Pemesanan", ":material/bed: Menginap", ":material/travel_explore: Asal", ":material/person: Riwayat"])
            with t1:
                st.radio("Jenis hotel", ["City Hotel", "Resort Hotel"], key="f_hotel", horizontal=True)
                a, b = st.columns(2)
                a.number_input("Hari sebelum menginap", 0, 1000, step=1, key="f_lead",
                               help="Dipesan berapa hari sebelum tanggal menginap (lead time). Makin jauh, makin besar peluang batal.")
                b.selectbox("Jenis deposit", opsi("deposit_type"), key="f_deposit", format_func=lambda v: LABEL["deposit_type"].get(v, v),
                            help="Tanpa deposit: tidak ada uang muka. Non Refund: uang muka tidak dikembalikan. Refundable: uang muka bisa dikembalikan.")
                a, b = st.columns(2)
                a.number_input("Permintaan khusus", 0, 10, step=1, key="f_khusus",
                               help="Jumlah permintaan khusus, misalnya kamar lantai atas atau tempat tidur tambahan. Isi nilai terkini; kolom ini bisa baru terisi mendekati kedatangan.")
                b.number_input("Perubahan pemesanan", 0, 30, step=1, key="f_perubahan",
                               help="Jumlah perubahan pada pesanan setelah dibuat. Isi nilai terkini; kolom ini bisa baru terisi mendekati kedatangan.")
                st.number_input("Hari di daftar tunggu", 0, 500, step=1, key="f_tunggu",
                                help="Lama reservasi menunggu konfirmasi sebelum diterima. Kebanyakan reservasi 0 hari.")
            with t2:
                a, b = st.columns(2)
                a.number_input("Malam akhir pekan", 0, 30, step=1, key="f_wkend", help="Jumlah malam yang jatuh pada Sabtu dan Minggu.")
                b.number_input("Malam hari kerja", 0, 60, step=1, key="f_wkday", help="Jumlah malam yang jatuh pada Senin sampai Jumat.")
                a, b, c3 = st.columns(3)
                a.number_input("Dewasa", 0, 20, step=1, key="f_dewasa")
                b.number_input("Anak", 0, 10, step=1, key="f_anak")
                c3.number_input("Bayi", 0, 10, step=1, key="f_bayi")
                a, b = st.columns(2)
                a.selectbox("Paket makan", opsi("meal"), key="f_meal", format_func=lambda v: LABEL["meal"].get(v, v),
                            help="BB: sarapan. HB: sarapan dan satu kali makan. FB: tiga kali makan. SC: tanpa paket makan.")
                b.selectbox("Tipe kamar dipesan", opsi("reserved_room_type"), key="f_kamar")
                st.number_input("Tarif rata-rata per malam", 0.0, 10000.0, step=5.0, key="f_adr", format="%.1f",
                                help="Total pendapatan kamar dibagi jumlah malam (ADR). Satuannya mengikuti data latih.")
            with t3:
                a, b = st.columns(2)
                a.selectbox("Segmen pasar", opsi("market_segment"), key="f_segmen", format_func=lambda v: LABEL["market_segment"].get(v, v),
                            help="Online TA: biro perjalanan online. Offline TA/TO: biro atau operator konvensional. Direct: langsung ke hotel. Corporate: perusahaan. Groups: rombongan. Complementary: gratis.")
                b.selectbox("Saluran distribusi", opsi("distribution_channel"), key="f_saluran", format_func=lambda v: LABEL["distribution_channel"].get(v, v),
                            help="Lewat mana pemesanan masuk. TA/TO: biro atau operator. GDS: sistem reservasi global.")
                a, b = st.columns(2)
                negara = [x for x in opsi("country") if x != "Unknown"]
                a.selectbox("Negara asal tamu", negara + ["Unknown", "Lainnya"], key="f_negara",
                            format_func=lambda v: "Negara lain" if v == "Lainnya" else (f"{nama_negara(v)} ({v})" if v != "Unknown" else "Tidak diketahui"))
                b.selectbox("Tipe pelanggan", opsi("customer_type"), key="f_tipe", format_func=lambda v: LABEL["customer_type"].get(v, v),
                            help="Transient: tamu individu. Transient-Party: individu yang terkait dengan reservasi individu lain. Contract: ada kontrak. Group: bagian dari rombongan.")
                a, b = st.columns(2)
                agen = sorted([x for x in opsi("agent") if x != "Tanpa"], key=lambda v: int(v) if v.isdigit() else 10**6)
                a.selectbox("Agen perjalanan", ["Tanpa"] + agen + ["Lainnya"], key="f_agen",
                            format_func=lambda v: "Tanpa agen" if v == "Tanpa" else ("Agen lain" if v == "Lainnya" else f"Agen {v}"),
                            help="Ketik nomor agen untuk mencari. Agen yang jarang muncul atau baru dipilih lewat 'Agen lain'.")
                usaha = sorted([x for x in opsi("company") if x != "Tanpa"], key=lambda v: int(v) if v.isdigit() else 10**6)
                b.selectbox("Perusahaan", ["Tanpa"] + usaha + ["Lainnya"], key="f_perusahaan",
                            format_func=lambda v: "Tanpa perusahaan" if v == "Tanpa" else ("Perusahaan lain" if v == "Lainnya" else f"Perusahaan {v}"))
            with t4:
                st.toggle("Tamu langganan (pernah menginap sebelumnya)", key="f_langganan")
                a, b = st.columns(2)
                a.number_input("Batal sebelumnya", 0, 30, step=1, key="f_batal_lalu", help="Jumlah reservasi tamu ini sebelumnya yang dibatalkan.")
                b.number_input("Tidak batal sebelumnya", 0, 100, step=1, key="f_tidak_batal_lalu", help="Jumlah reservasi tamu ini sebelumnya yang tidak dibatalkan.")
                st.caption("Dua isian ini hanya berarti kalau tamunya pernah memesan sebelumnya.")

    with kanan:
        st.html('<span class="penanda-sticky"></span>')
        panel_hasil(baris_dari_form())

    simpan_form()
    catatan_kaki()


# ---------------------------------------------------------------------------
# HALAMAN 2 - Cek banyak reservasi
# ---------------------------------------------------------------------------
MAKS_BARIS = 50000


def baca_csv(sumber):
    """Membaca CSV dengan pemisah koma atau titik koma, dan penyandian UTF-8 atau Latin-1."""
    isi = sumber.getvalue() if hasattr(sumber, "getvalue") else open(sumber, "rb").read()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(isi), sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("File tidak bisa dibaca sebagai CSV.")


@st.cache_data(show_spinner="Menghitung peluang...")
def hitung_semua(df_mentah):
    hasil, status = P.prediksi_tabel(df_mentah, MODEL, INFO)
    return hasil, status, P.ambil_tanggal(df_mentah)


@st.cache_data(show_spinner="Menghitung perkiraan per tanggal...")
def hitung_per_tanggal(tanggal, hotel, peluang, br, bo):
    return P.perkiraan_per_tanggal(tanggal, hotel, peluang, br, bo)


def csv_unduh(df, **kw):
    return df.to_csv(index=False, **kw).encode("utf-8-sig")


def ambil_data_banyak():
    """Mengembalikan (nama_sumber, DataFrame) dari unggahan atau contoh, atau (None, None)."""
    st.session_state.setdefault("pakai_contoh", False)
    kiri, kanan = st.columns([1.35, 1], gap="large")
    with kiri:
        berkas = st.file_uploader("Unggah file CSV reservasi", type=["csv"], key="unggah_csv",
                                  help=f"Maksimal {ribu(MAKS_BARIS)} baris")
    with kanan:
        st.markdown("<div style='height:42px'></div>", unsafe_allow_html=True)  # tengah tombol = tengah kotak unggah
        a, b = st.columns(2)
        with a:
            if st.button("Pakai data contoh", width="stretch", icon=":material/science:", type="primary"):
                st.session_state["pakai_contoh"] = True
        with b:
            st.download_button("Unduh template", (P.FOLDER / "template_reservasi.csv").read_bytes(), "template_reservasi.csv",
                               "text/csv", width="stretch", icon=":material/download:")
    if berkas is not None:
        st.session_state["pakai_contoh"] = False
        try:
            return berkas.name, baca_csv(berkas)
        except Exception as e:
            st.error(f"File tidak bisa dibaca sebagai CSV ({type(e).__name__}). Coba simpan ulang dari Excel sebagai 'CSV UTF-8'.")
            return None, None
    if st.session_state["pakai_contoh"]:
        return "contoh_reservasi.csv", baca_csv(P.FOLDER / "contoh_reservasi.csv")
    return None, None


def panduan_kosong():
    st.markdown("##### Cara pakai")
    a, b, c = st.columns(3)
    for kol, no, judul, isi in [
        (a, "1", "Siapkan file", "Unduh template, lalu isi satu baris untuk tiap reservasi. File dari sistem reservasi bisa dipakai kalau kolomnya sama."),
        (b, "2", "Unggah", "Seret file ke kotak di atas. Pemisah koma atau titik koma sama-sama bisa dibaca."),
        (c, "3", "Lihat hasil", "Peluang tiap reservasi, daftar yang perlu dikonfirmasi, dan perkiraan jumlah batal per tanggal kedatangan."),
    ]:
        kol.html(f'<div class="langkah-kartu"><div class="no">{no}</div><h4>{judul}</h4><p>{isi}</p></div>')
    st.write("")
    with st.expander("Kolom apa saja yang harus ada di file?"):
        contoh = pd.read_csv(P.FOLDER / "template_reservasi.csv").iloc[0]
        tabel = pd.DataFrame({"Kolom": P.FITUR, "Arti": [P.NAMA[k] for k in P.FITUR],
                              "Contoh isi": [str(contoh[k]) if pd.notna(contoh[k]) else "(kosong)" for k in P.FITUR]})
        st.dataframe(tabel, hide_index=True, width="stretch", height=420)
        st.markdown(
            "**Kolom tambahan (boleh tidak ada):**\n"
            "- `tanggal_datang` (format 2017-05-14), atau tiga kolom `arrival_date_year`, `arrival_date_month`, `arrival_date_day_of_month` "
            "seperti di data asli. Dengan kolom ini muncul perkiraan jumlah batal per tanggal.\n"
            "- `is_canceled` (0/1) kalau hasil sebenarnya sudah diketahui, untuk membandingkan perkiraan dengan kenyataan.\n\n"
            "Kolom `children`, `country`, `agent`, dan `company` boleh kosong. Kolom lain yang tidak dikenal diabaikan.")


def halaman_dua():
    hero("Cek banyak reservasi", "Pantau semua reservasi sekaligus",
         "Unggah file CSV berisi banyak reservasi. Aplikasi memberi peluang batal tiap reservasi, menandai yang perlu dikonfirmasi, "
         "dan memperkirakan berapa kamar yang mungkin kosong di setiap tanggal kedatangan.")
    nama, df = ambil_data_banyak()
    if df is None:
        panduan_kosong()
        catatan_kaki()
        return

    if len(df) > MAKS_BARIS:
        st.warning(f"File berisi {ribu(len(df))} baris; hanya {ribu(MAKS_BARIS)} baris pertama yang dihitung.")
        df = df.head(MAKS_BARIS)
    try:
        hasil, status, tanggal = hitung_semua(df)
    except P.KolomKurang as e:
        st.error("File belum punya semua kolom yang dibutuhkan.")
        st.markdown("**Kolom yang belum ada:** " + ", ".join(f"`{k}`" for k in e.kolom))
        st.caption("Unduh template di atas untuk melihat nama kolom yang benar (huruf kecil, dengan garis bawah).")
        return

    b = batas_pakai()
    br, bo = b["Retensi"], b["Overbooking"]
    n, n_ok = len(df), int(status["lolos"].sum())
    if n_ok == 0:
        st.error("Tidak ada baris yang bisa dihitung. Lihat alasan penolakan di bawah.")
    hasil = hasil.copy()
    if n_ok:
        hasil["tindakan"] = P.tentukan_tindakan(hasil["peluang_batal"], br, bo)
    if batas_diatur():
        st.info(f"Memakai batas yang Anda atur: konfirmasi {desimal(br)} dan overbooking {desimal(bo)}. "
                "Kembali ke batas bawaan lewat halaman **Atur batas**.", icon=":material/tune:")

    ringkas_baca = f"**{nama}**: {ribu(n)} baris dibaca, {ribu(n_ok)} dihitung."
    if n_ok == n:
        st.success(ringkas_baca, icon=":material/check_circle:")
    elif n_ok:
        st.warning(ringkas_baca + f" {ribu(n - n_ok)} baris ditolak, alasannya ada di bawah.", icon=":material/warning:")
    ada_nyata = "is_canceled" in df.columns
    if n_ok:
        nyata_total = None
        if ada_nyata:
            nyata_total = int(pd.to_numeric(df["is_canceled"], errors="coerce").reindex(hasil.index).sum())
        kol = st.columns(4 if ada_nyata else 3)
        kol[0].metric("Perkiraan jumlah batal", koma(hasil["peluang_batal"].sum(), 0), f"{persen(hasil['peluang_batal'].mean(), 1)} dari {koma(n_ok, 0)} reservasi",
                      border=True, delta_color="off", delta_arrow="off",
                      help="Jumlah semua peluang batal. Ini perkiraan untuk seluruh file, bukan daftar siapa yang pasti batal.")
        kol[1].metric("Perlu dikonfirmasi", f"{int((hasil['peluang_batal'] >= br).sum()):,}".replace(",", "."), f"peluang ≥ {desimal(br)}", border=True,
                      delta_color="off", delta_arrow="off", help="Reservasi yang sebaiknya dihubungi staf reservasi (keputusan retensi). Sudah termasuk kandidat overbooking.")
        kol[2].metric("Kandidat overbooking", f"{int((hasil['peluang_batal'] >= bo).sum()):,}".replace(",", "."), f"peluang ≥ {desimal(bo)}", border=True,
                      delta_color="off", delta_arrow="off", help="Reservasi yang boleh dipertimbangkan revenue manager dalam hitungan overbooking.")
        if ada_nyata:
            kol[3].metric("Batal sebenarnya (dari file)", f"{nyata_total:,}".replace(",", "."), f"{persen(nyata_total / n_ok, 1)} dari reservasi", border=True,
                          delta_color="off", delta_arrow="off", help="Dari kolom is_canceled di file. Bandingkan dengan perkiraan di kiri.")
        if nama == "contoh_reservasi.csv":
            st.caption("Data contoh: reservasi uji yang dijadwalkan datang 1 sampai 14 Mei 2017 (20% reservasi periode itu). "
                       "Tingkat batal sebenarnya di periode ini lebih tinggi dari perkiraan; ini sejalan dengan keterbatasan di halaman Tentang model "
                       "(model cenderung memperkirakan terlalu rendah pada periode yang tingkat batalnya naik).")

    if (~status["lolos"]).any():
        with st.expander(f"{int((~status['lolos']).sum())} baris ditolak (alasannya)", icon=":material/error:", expanded=True):
            tolak = status[~status["lolos"]].copy()
            tolak.insert(0, "Baris di file", tolak.index + 2)
            st.dataframe(tolak[["Baris di file", "alasan"]].rename(columns={"alasan": "Alasan"}), hide_index=True, width="stretch",
                         height=int(min(240, 35 * (len(tolak) + 1) + 3)),
                         column_config={"Baris di file": st.column_config.NumberColumn(width=100, alignment="left"),
                                        "Alasan": st.column_config.TextColumn(width=760)})
            st.caption("Nomor baris dihitung seperti di Excel (baris 1 adalah judul kolom).")
    n_cat = int((status.loc[status["lolos"], "catatan"] != "").sum())
    if n_cat:
        with st.expander(f"{n_cat} baris punya catatan (tetap dihitung)", icon=":material/info:"):
            ringkas = status.loc[status["lolos"], "catatan"].str.split("; ").explode()
            ringkas = ringkas[ringkas != ""].value_counts().rename_axis("Catatan").reset_index(name="Jumlah baris")
            st.dataframe(ringkas, hide_index=True, width="stretch")
    if not n_ok:
        return

    # data pendukung
    hasil["baris_di_file"] = hasil.index + 2
    if tanggal is not None:
        hasil["tanggal_datang"] = tanggal.reindex(hasil.index).dt.date
    if ada_nyata:
        hasil["batal_nyata"] = pd.to_numeric(df["is_canceled"], errors="coerce").reindex(hasil.index)

    tab1, tab2, tab3 = st.tabs([":material/table_rows: Daftar reservasi", ":material/calendar_month: Perkiraan per tanggal", ":material/download: Unduh"])
    with tab1:
        a, b2 = st.columns([2, 1])
        pilih = a.pills("Tampilkan", P.URUTAN_TINDAKAN, selection_mode="multi", default=[P.TINDAKAN_KONFIRMASI, P.TINDAKAN_OVERBOOKING], key="filter_tindakan")
        hotel_pilih = b2.pills("Hotel", ["City Hotel", "Resort Hotel"], selection_mode="multi", default=["City Hotel", "Resort Hotel"], key="filter_hotel")
        v = hasil[hasil["tindakan"].isin(pilih) & hasil["hotel"].isin(hotel_pilih)].sort_values("peluang_batal", ascending=False)
        tampil = pd.DataFrame({
            "Baris": v["baris_di_file"], "Peluang batal": v["peluang_batal"] * 100, "Tindakan": v["tindakan"], "Hotel": v["hotel"],
            "Lead time": v["lead_time"], "Segmen": v["market_segment"], "Negara": v["country"].map(nama_negara), "Agen": v["agent"],
            "Deposit": v["deposit_type"], "Tarif/malam": v["adr"],
        })
        if "tanggal_datang" in v:
            tampil.insert(3, "Tanggal datang", v["tanggal_datang"])
        if ada_nyata:
            tampil["Batal sebenarnya"] = v["batal_nyata"].map({1: "Ya", 0: "Tidak"})
        warna = {P.TINDAKAN_RENDAH: "background-color:#e3eefc;color:#154c8c", P.TINDAKAN_KONFIRMASI: "background-color:#fde6d8;color:#9a3d0b",
                 P.TINDAKAN_OVERBOOKING: f"background-color:{ORANYE};color:#fff"}
        st.caption(f"{ribu(len(v))} reservasi ditampilkan, diurutkan dari peluang batal tertinggi.")
        st.dataframe(tampil.style.map(lambda x: warna.get(x, ""), subset=["Tindakan"]), hide_index=True, width="stretch", height=int(min(430, 40 + 35 * max(len(v), 1))),
                     # lebar kolom Baris sampai Agen 873 px, muat di layar 1.366 px; kolom sesudahnya digeser, Baris tetap terlihat
                     column_config={"Baris": st.column_config.NumberColumn(width=50, pinned=True),
                                    "Peluang batal": st.column_config.ProgressColumn("Peluang batal", min_value=0, max_value=100, format="%.0f%%", width=115),
                                    "Tindakan": st.column_config.TextColumn("Tindakan", width=165),
                                    "Tanggal datang": st.column_config.DateColumn(width=105, format="YYYY-MM-DD"),
                                    "Hotel": st.column_config.TextColumn(width=90),
                                    "Lead time": st.column_config.NumberColumn(width=72, help="Hari antara pemesanan dan kedatangan"),
                                    "Segmen": st.column_config.TextColumn(width=100),
                                    "Negara": st.column_config.TextColumn(width=118),
                                    "Agen": st.column_config.TextColumn(width=58),
                                    "Deposit": st.column_config.TextColumn(width=85),
                                    "Tarif/malam": st.column_config.NumberColumn(width=82, format="%.0f"),
                                    "Batal sebenarnya": st.column_config.TextColumn(width=120)})
    with tab2:
        if tanggal is None:
            st.info("File ini belum punya tanggal kedatangan, jadi perkiraan per tanggal belum bisa dibuat. "
                    "Tambahkan kolom `tanggal_datang` (misalnya 2017-05-14) atau tiga kolom tanggal seperti di data asli.", icon=":material/calendar_month:")
        else:
            per = hitung_per_tanggal(tanggal.reindex(hasil.index), hasil["hotel"], hasil["peluang_batal"], float(br), float(bo))
            if per.empty:
                st.warning("Tanggal kedatangan di file tidak bisa dibaca.")
            else:
                tampil_per_tanggal(per, hasil, ada_nyata)
    with tab3:
        lengkap = df.copy()
        lengkap.insert(0, "baris_di_file", np.arange(2, len(df) + 2))
        lengkap["status"] = np.where(status["lolos"].to_numpy(), "dihitung", "ditolak: " + status["alasan"].to_numpy())
        lengkap["peluang_batal"] = hasil["peluang_batal"].reindex(lengkap.index).round(4)
        lengkap["tindakan"] = hasil["tindakan"].reindex(lengkap.index)
        lengkap["catatan"] = status["catatan"].to_numpy()
        st.markdown("Hasil disimpan sebagai CSV (UTF-8, bisa dibuka di Excel). Semua kolom asli dipertahankan.")
        a, b2 = st.columns(2)
        a.download_button("Unduh hasil semua reservasi", csv_unduh(lengkap), "hasil_prediksi_reservasi.csv", "text/csv", icon=":material/download:", type="primary", width="stretch")
        perlu = lengkap[lengkap["tindakan"].isin([P.TINDAKAN_KONFIRMASI, P.TINDAKAN_OVERBOOKING])].sort_values("peluang_batal", ascending=False)
        b2.download_button(f"Unduh daftar yang ditandai ({ribu(len(perlu))})", csv_unduh(perlu), "reservasi_ditandai.csv", "text/csv", icon=":material/download:", width="stretch")
    catatan_kaki()


def tampil_per_tanggal(per, hasil, ada_nyata):
    hotel = st.segmented_control("Hotel", sorted(per["hotel"].unique()), default=sorted(per["hotel"].unique())[0], key="hotel_tgl", required=True)
    d = per[per["hotel"] == hotel].sort_values("tanggal").copy()
    if ada_nyata:
        nyata = hasil.dropna(subset=["tanggal_datang"]).assign(t=lambda x: pd.to_datetime(x["tanggal_datang"]))
        nyata = nyata[nyata["hotel"] == hotel].groupby("t")["batal_nyata"].sum()
        d["nyata"] = d["tanggal"].map(nyata)
    d["Tanggal"] = d["tanggal"]
    rentang = d[["Tanggal", "bawah", "atas"]].rename(columns={"bawah": "Bawah", "atas": "Atas"})
    langkah = max(1, -(-d["Tanggal"].nunique() // 16))   # paling banyak ±16 label di sumbu
    sumbu_x = alt.X("Tanggal:T", axis=alt.Axis(title=None, format="%d/%m", labelAngle=-30,
                                               tickCount={"interval": "day", "step": langkah}))
    pita = alt.Chart(rentang).mark_area(opacity=.22, color=BIRU).encode(sumbu_x, y=alt.Y("Bawah:Q", title="Jumlah reservasi batal"), y2="Atas:Q")
    garis = alt.Chart(d).mark_line(color=BIRU, strokeWidth=2.4, point=alt.OverlayMarkDef(size=55, filled=True, color=BIRU)).encode(
        sumbu_x, y=alt.Y("perkiraan_batal:Q"),
        tooltip=[alt.Tooltip("Tanggal:T", format="%d/%m/%Y", title="Tanggal"), alt.Tooltip("reservasi:Q", title="Reservasi di file"),
                 alt.Tooltip("perkiraan_batal:Q", format=".1f", title="Perkiraan batal"), alt.Tooltip("bawah:Q", title="Rentang bawah"), alt.Tooltip("atas:Q", title="Rentang atas")])
    lapis = pita + garis
    if ada_nyata:
        titik = alt.Chart(d.dropna(subset=["nyata"])).mark_point(shape="diamond", size=110, color=ORANYE, filled=True, opacity=.95).encode(
            sumbu_x, y="nyata:Q", tooltip=[alt.Tooltip("Tanggal:T", format="%d/%m/%Y"), alt.Tooltip("nyata:Q", title="Batal sebenarnya")])
        lapis = lapis + titik
    st.altair_chart(lapis.properties(height=300).configure_view(stroke=None), width="stretch")
    legenda = [f'<span style="color:{BIRU};font-weight:700">&#9679; garis</span> perkiraan jumlah batal',
               f'<span style="color:{BIRU};opacity:.55;font-weight:700">&#9632; pita</span> rentang 90%']
    if ada_nyata:
        legenda.append(f'<span style="color:{ORANYE};font-weight:700">&#9670; berlian</span> batal sebenarnya')
    st.html('<div class="kecil">' + "&nbsp;&nbsp;&nbsp;".join(legenda) + "</div>")
    ring = INFO["kinerja"]
    st.caption("**Cara membaca:** garis biru adalah jumlah reservasi yang diperkirakan batal pada tanggal itu (jumlah semua peluang), yaitu "
               "kamar yang mungkin kosong. Pita adalah rentang 90%: jumlah batalnya kemungkinan jatuh di antara dua angka itu. "
               "Perkiraan hanya menghitung reservasi yang ada di file. Rentang dihitung dengan menganggap tiap reservasi batal sendiri-sendiri "
               "dan bisa lebih sempit dari seharusnya bila pola pemesanan berubah dari data latih.")
    with st.expander("Lihat angka per tanggal"):
        tab = pd.DataFrame({"Tanggal": d["tanggal"].dt.date, "Reservasi": d["reservasi"], "Perkiraan batal": d["perkiraan_batal"].round(1),
                            "Rentang 90%": d["bawah"].astype(str) + " sampai " + d["atas"].astype(str),
                            "Perlu dikonfirmasi": d["perlu_konfirmasi"], "Kandidat overbooking": d["kandidat_overbooking"]})
        if ada_nyata:
            tab["Batal sebenarnya"] = d["nyata"].astype("Int64")
        st.dataframe(tab, hide_index=True, width="stretch", height=300)
        st.download_button("Unduh angka per tanggal", csv_unduh(per), "perkiraan_per_tanggal.csv", "text/csv", icon=":material/download:")


# ---------------------------------------------------------------------------
# HALAMAN 3 - Atur batas
# ---------------------------------------------------------------------------
# Pilihan batas 0,050 sampai 0,950 dengan langkah 0,001. Memakai select_slider supaya angkanya tampil dengan koma (st.slider memakai titik).
OPSI_BATAS = [round(i / 1000, 3) for i in range(50, 951)]


def simpan_batas():
    st.session_state["batas_pakai"] = {"Retensi": float(st.session_state["w_ret"]), "Overbooking": float(st.session_state["w_ov"])}


def kembali_bawaan():
    st.session_state.pop("batas_pakai", None)
    # Tombol geser diisi ulang dengan batas bawaan. Menghapus kuncinya saja tidak cukup: tombol geser tetap di posisi terakhir.
    st.session_state["w_ret"] = round(BATAS_BAWAAN["Retensi"], 3)
    st.session_state["w_ov"] = round(BATAS_BAWAAN["Overbooking"], 3)


def grafik_batas(batas, judul_batas):
    p, y = muat_uji()
    grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
    baris = []
    for g in grid:
        t = p >= g
        if t.sum() >= 30:
            baris.append((g, y[t].mean(), t[y == 1].mean()))
    d = pd.DataFrame(baris, columns=["Batas", "Precision", "Recall"]).melt("Batas", var_name="Ukuran", value_name="Nilai")
    d["Ukuran"] = d["Ukuran"].map({"Precision": "Precision (yang ditandai, berapa yang benar batal)", "Recall": "Recall (pembatalan yang berhasil tertangkap)"})
    warna = alt.Scale(domain=list(d["Ukuran"].unique()), range=[BIRU, ORANYE])
    garis = alt.Chart(d).mark_line(strokeWidth=2.6).encode(
        x=alt.X("Batas:Q", scale=alt.Scale(domain=[0.05, 0.95]),
                axis=alt.Axis(title="Batas peluang batal", values=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], grid=False,
                              labelExpr="replace(format(datum.value, '.1f'), '.', ',')")),
        y=alt.Y("Nilai:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(title=None, format="%")),
        color=alt.Color("Ukuran:N", scale=warna, legend=alt.Legend(orient="bottom", title=None, labelLimit=420, labelFontSize=12, columns=1)),
        tooltip=[alt.Tooltip("Batas:Q", format=".2f"), alt.Tooltip("Ukuran:N"), alt.Tooltip("Nilai:Q", format=".0%")])
    ket = pd.DataFrame({"Batas": [batas], "Teks": [f"batas {desimal(batas)}"], "y": [1.0]})
    aturan = alt.Chart(ket).mark_rule(color="#334155", strokeDash=[5, 4], strokeWidth=1.8).encode(x="Batas:Q")
    label = alt.Chart(ket).mark_text(align="left", dx=6, dy=-2, baseline="top", color="#334155", fontWeight="bold", fontSize=12).encode(
        x="Batas:Q", y=alt.Y("y:Q", scale=alt.Scale(domain=[0, 1])), text="Teks:N")
    return (garis + aturan + label).properties(height=300).configure_view(stroke=None)


def kartu_batas(nama, kunci, judul, sasaran, penjelasan, kunci_slider, awal):
    b = batas_pakai()
    a, c = st.columns([1.1, 1], gap="large")
    with a:
        st.markdown(f"**{judul}**")
        st.markdown(penjelasan)
        st.select_slider("Batas peluang batal", options=OPSI_BATAS, value=round(awal, 3), format_func=desimal, key=kunci_slider,
                         on_change=simpan_batas,
                         help="Reservasi dengan peluang batal di atas atau sama dengan angka ini ditandai.")
        st.caption(f"Bawaan: {desimal(BATAS_BAWAAN[kunci])}. {sasaran}")
    u = ukuran_di_uji(b[kunci])
    with c:
        st.markdown("**Hasil pada data uji** (17.328 reservasi)")
        m1, m2, m3 = st.columns(3)
        m1.metric("Ditandai", persen(u["ditandai"], 0), help=f"{ribu(u['jumlah'])} dari 17.328 reservasi", border=True)
        m2.metric("Precision", desimal(u["precision"]) if u["jumlah"] else "-", border=True,
                  help="Dari reservasi yang ditandai, berapa bagian yang memang batal.")
        m3.metric("Recall", desimal(u["recall"]), border=True, help="Dari semua reservasi yang batal, berapa bagian yang berhasil ditandai.")
        if u["jumlah"]:
            st.caption(f"Dari 100 reservasi yang ditandai, sekitar **{koma(u['precision'] * 100, 0)}** memang batal dan sisanya tetap datang. "
                       f"Dari 100 pembatalan, sekitar **{koma(u['recall'] * 100, 0)}** berhasil tertangkap.")
    st.altair_chart(grafik_batas(b[kunci], nama), width="stretch")


def halaman_tiga():
    hero("Atur batas", "Geser batas, lihat akibatnya",
         "Batas menentukan kapan reservasi ditandai. Batas rendah menangkap lebih banyak pembatalan tetapi lebih sering salah tandai; "
         "batas tinggi lebih tepat tetapi banyak pembatalan terlewat. Coba geser dan lihat angkanya.")
    st.info("Angka di halaman ini dihitung dari **data uji 2015 sampai 2017**. Pada periode yang berbeda hasilnya bisa lebih rendah "
            "(lihat halaman Tentang model), jadi batas sebaiknya dicek ulang dengan data terbaru.", icon=":material/info:")
    b = batas_pakai()
    tr, to = st.tabs([":material/support_agent: Retensi (konfirmasi)", ":material/hotel_class: Overbooking"])
    with tr:
        kartu_batas("Retensi", "Retensi", "Reservasi mana yang perlu dihubungi?",
                    "Dipilih supaya sebagian besar pembatalan tertangkap (sasaran recall 0,80).",
                    "Dipakai staf reservasi. Reservasi di atas batas ini dihubungi untuk memastikan kedatangan. "
                    "Salah tandai tidak mahal (tamu hanya dihubungi), jadi yang diutamakan adalah **recall**.", "w_ret", b["Retensi"])
    with to:
        kartu_batas("Overbooking", "Overbooking", "Reservasi mana yang boleh dihitung sebagai kamar kosong?",
                    "Dipilih supaya yang ditandai hampir pasti batal (sasaran precision 0,80).",
                    "Dipakai revenue manager. Kalau tamu yang ditandai ternyata datang dan kamar sudah dijual lagi, hotel harus memindahkan tamu. "
                    "Karena itu yang diutamakan adalah **precision**.", "w_ov", b["Overbooking"])
    bb = batas_pakai()
    if bb["Overbooking"] < bb["Retensi"]:
        st.warning("Batas overbooking sebaiknya tidak lebih rendah dari batas konfirmasi.")
    a, c = st.columns([1, 3])
    a.button("Kembali ke batas bawaan", on_click=kembali_bawaan, icon=":material/restart_alt:", disabled=not batas_diatur())
    if batas_diatur():
        c.caption("Batas yang Anda atur dipakai di halaman Cek satu reservasi dan Cek banyak reservasi selama sesi ini.")
    catatan_kaki()


# ---------------------------------------------------------------------------
# HALAMAN 4 - Tentang model
# ---------------------------------------------------------------------------
def halaman_empat():
    k, dt = INFO["kinerja"], INFO["data"]
    hero("Tentang model", "Apa yang dilakukan model ini, dan seberapa jauh bisa dipercaya",
         "Ringkasan hasil pengujian dari laporan, ditulis tanpa istilah teknis berlebihan.")
    st.markdown(
        f"Model memperkirakan **peluang sebuah reservasi dibatalkan sebelum tamu tiba**, dari 23 ciri pemesanan (lead time, segmen pasar, negara, agen, "
        f"deposit, dan seterusnya). Model dilatih pada {koma(dt['n_latih'], 0)} reservasi City Hotel dan Resort Hotel di Portugal "
        f"(kedatangan {dt['awal'][:4]} sampai {dt['akhir'][:4]}) dan diuji pada {koma(dt['n_uji'], 0)} reservasi lain yang tidak dipakai saat melatih. "
        f"Algoritmanya LightGBM (kumpulan pohon keputusan).")

    st.markdown("#### Seberapa baik hasilnya")
    a, b, c, d = st.columns(4)
    a.metric("ROC-AUC", desimal(k["auc"], 4), f"interval {desimal(k['auc_ci'][0])}–{desimal(k['auc_ci'][1])}", delta_color="off", delta_arrow="off", border=True,
             help=f"1,0 berarti sempurna, 0,5 sama dengan menebak. Sasaran proyek minimal 0,85 (tercapai). "
                  f"Interval 95%: {desimal(k['auc_ci'][0], 4)} sampai {desimal(k['auc_ci'][1], 4)}.")
    r, o = k["retensi"], k["overbooking"]
    b.metric("Retensi: recall", desimal(r["recall"]), f"{'memenuhi' if r['recall'] >= 0.80 else 'di bawah'} target 0,80", delta_color="off", delta_arrow="off", border=True,
             help=f"Recall: dari semua pembatalan, yang berhasil ditandai. Sasaran proyek: recall minimal 0,80 dengan precision minimal 0,50 "
                  f"(tercapai, precision {desimal(r['precision'])}).")
    c.metric("Overbooking: precision", desimal(o["precision"]), f"{'memenuhi' if o['precision'] >= 0.80 else 'di bawah'} target 0,80", delta_color="off", delta_arrow="off", border=True,
             help=f"Precision: dari reservasi yang ditandai, yang memang batal (recall {desimal(o['recall'])}). Sasaran proyek 0,80 belum tercapai: selisihnya 0,004, "
                  "masih di dalam ketidakpastian pengukuran, sehingga tidak jelas gagal tetapi juga belum terbukti tercapai.")
    d.metric("Galat per tanggal (MAE)", koma(k["mae_tanggal"]["model"], 3), f"cara sederhana {koma(k['mae_tanggal']['sederhana'], 3)}", delta_color="off", delta_arrow="off", border=True,
             help="Rata-rata selisih antara jumlah batal yang diperkirakan dan yang terjadi pada satu tanggal dan hotel. Makin kecil makin baik.")
    st.caption("Angka-angka ini dari data uji. Pada periode yang berbeda hasilnya lebih rendah, lihat bagian berikutnya.")

    st.markdown("#### Dua batas keputusan")
    tabel = pd.DataFrame({
        "Keputusan": ["Retensi (hubungi untuk konfirmasi)", "Overbooking (kandidat kamar kosong)"],
        "Dipakai oleh": ["Staf reservasi", "Revenue manager"],
        "Batas": [desimal(r["batas"]), desimal(o["batas"])],
        "Reservasi ditandai": [persen(r["ditandai"], 1), persen(o["ditandai"], 1)],
        "Precision": [desimal(r["precision"]), desimal(o["precision"])],
        "Recall": [desimal(r["recall"]), desimal(o["recall"])],
    })
    st.dataframe(tabel, hide_index=True, width="stretch")
    st.caption(f"Pada overbooking, {koma(o['salah_tandai'], 0)} reservasi ditandai batal padahal datang (risiko tamu tidak kebagian kamar); "
               f"pada retensi, {koma(r['terlewat'], 0)} pembatalan tidak tertandai.")

    st.markdown("#### Kolom yang paling mempengaruhi")
    imp = pd.DataFrame({"Kolom": [P.NAMA[x] for x in k["kolom_berpengaruh"]], "Pengaruh": list(k["kolom_berpengaruh"].values())})
    grafik = alt.Chart(imp).mark_bar(color=BIRU, cornerRadiusEnd=5, size=18).encode(
        y=alt.Y("Kolom:N", sort=None, axis=alt.Axis(title=None, labelLimit=300, labelFontSize=13, ticks=False, domain=False)),
        x=alt.X("Pengaruh:Q", axis=alt.Axis(title="Rata-rata pengaruh pada skor model (SHAP)", grid=False,
                                            values=[round(i * 0.2, 1) for i in range(int(imp["Pengaruh"].max() / 0.2) + 2)],
                                            labelExpr="replace(format(datum.value, '.1f'), '.', ',')")),
        tooltip=["Kolom:N", alt.Tooltip("Pengaruh:Q", format=".2f")]).properties(height=330).configure_view(stroke=None)
    st.altair_chart(grafik, width="stretch")
    st.caption("Negara, agen, dan segmen pasar saling berkaitan, jadi pengaruhnya tidak bisa dipisahkan tegas. Pengaruh di sini adalah cara model bekerja, bukan sebab tamu membatalkan.")

    st.markdown("#### Yang perlu diwaspadai")
    w, tl = k["uji_waktu"], k["titik_lemah"]
    with st.container(border=True):
        st.markdown(
            f"**1. Hasil turun di periode yang berbeda.** Model yang dilatih dengan data sampai 2016 dan diuji pada 2017 mencapai ROC-AUC {desimal(w['auc'], 4)} "
            f"(di bawah sasaran 0,85). Dengan batas yang sama, recall retensi turun menjadi {desimal(w['retensi_recall'])} dan precision overbooking menjadi "
            f"{desimal(w['overbooking_precision'])}, karena tingkat batal 2017 lebih tinggi ({persen(w['tingkat_batal'], 1)}) daripada yang diperkirakan model "
            f"(rata-rata prediksi {persen(w['rata_prediksi'], 1)}). **Batas perlu dicek ulang dengan data terbaru secara berkala.**\n\n"
            f"**2. Ada kelompok yang sulit ditebak.** Reservasi dengan lead time 0 sampai 7 hari: hanya {persen(tl['lead_0_7']['recall_retensi'], 0)} pembatalannya tertangkap "
            f"(AUC {desimal(tl['lead_0_7']['auc'])}). Segmen Direct (AUC {desimal(tl['direct']['auc'])}) dan Corporate (AUC {desimal(tl['corporate']['auc'])}) juga lebih sulit.\n\n"
            f"**3. Dua kolom bisa belum terisi saat pemesanan.** Perubahan pemesanan dan permintaan khusus bisa baru terisi mendekati tanggal menginap. "
            f"Tanpa keduanya, ROC-AUC turun ke sekitar 0,864. Isi dengan nilai terkini.\n\n"
            f"**4. Pengaruh negara perlu dibaca hati-hati.** Kewarganegaraan tamu sering baru dikoreksi saat check-in. Pada tamu no-show, yang tidak pernah "
            f"check-in, porsi Portugal 60,0%, jauh di atas tamu yang datang (27,9%). Jadi sebagian pengaruh Portugal mungkin berasal dari cara pencatatan, "
            f"bukan dari perilaku tamu. Tanpa kolom negara, ROC-AUC turun ke 0,834. Contohnya, reservasi \"Peluang rendah\" naik dari 11% ke 21% "
            f"hanya karena negaranya diganti dari Austria ke Portugal.\n\n"
            f"**5. Data terbatas.** Hanya dua hotel di Portugal tahun 2015 sampai 2017. Pola hotel lain atau periode setelahnya bisa berbeda.\n\n"
            f"**6. Tidak ada data kapasitas dan biaya.** Model hanya menebak peluang batal tiap reservasi. Berapa kamar yang aman dijual lebih bergantung pada jumlah kamar, "
            f"harga, dan biaya memindahkan tamu, yang tidak ada di data ini.")
    with st.expander("Rincian teknis"):
        v = INFO["versi_library"]
        st.markdown(
            f"- **Model:** {INFO['model']} dengan parameter {', '.join(f'{a}={b}' for a, b in INFO['parameter'].items())}\n"
            f"- **Kolom masuk:** {len(P.KAT)} kategori dan {len(P.ANGKA)} angka (278 kolom setelah *one-hot encoding*), tanpa bulan kedatangan\n"
            f"- **Versi library:** scikit-learn {v['scikit-learn']}, LightGBM {v['lightgbm']}, pandas {v['pandas']}, numpy {v['numpy']}\n"
            f"- **Aturan pembersihan input** sama dengan notebook (bagian 3.1): total tamu atau total malam 0 ditolak, agen dan perusahaan kosong menjadi 'Tanpa', "
            f"negara kosong menjadi 'Unknown'. Kategori yang tidak dikenal dihitung sebagai kategori jarang dan diberi catatan.\n"
            f"- **Data tidak disimpan:** file yang diunggah hanya diproses selama sesi dan tidak ditulis ke mana pun.")
    catatan_kaki()


# ---------------------------------------------------------------------------
# Rangka aplikasi
# ---------------------------------------------------------------------------
st.html(CSS)
halaman = [
    st.Page(halaman_satu, title="Cek satu reservasi", icon=":material/fact_check:", url_path="satu", default=True),
    st.Page(halaman_dua, title="Cek banyak reservasi", icon=":material/upload_file:", url_path="banyak"),
    st.Page(halaman_tiga, title="Atur batas", icon=":material/tune:", url_path="batas"),
    st.Page(halaman_empat, title="Tentang model", icon=":material/info:", url_path="tentang"),
]
nav = st.navigation(halaman)
with st.sidebar:
    b_ = batas_pakai()
    st.html(f"""<div class="status-sisi"><div class="judul">Batas yang dipakai</div>
      Konfirmasi: <span class="nilai">{desimal(b_['Retensi'])}</span><br>Overbooking: <span class="nilai">{desimal(b_['Overbooking'])}</span><br>
      <span class="kecil">{'Diatur oleh Anda' if batas_diatur() else 'Bawaan dari laporan'}</span></div>""")
nav.run()
