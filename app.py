"""
Prototype: Cek Risiko Pembatalan Reservasi Hotel
Kelompok 6 - AM552 Data Science of IS (UKSW)

app.py hanya mengurus tampilan. Aturan data dan perhitungan ada di persiapan.py,
model ada di model/model_pembatalan.joblib (sama dengan notebook).
"""
import base64
import io

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import persiapan as P

# ---------------------------------------------------------------------------
# Palet warna. Semua warna tampilan diambil dari daftar ini. Kalau warna aplikasi diganti,
# cukup ubah daftar ini dan bagian [theme] di .streamlit/config.toml (warna yang sama).
# ---------------------------------------------------------------------------
W = {
    # dasar
    "utama": "#0a7088",            # tombol, tab aktif, penanda meteran (config: primaryColor)
    "utama_tua": "#08566a",        # menu samping (config: [theme.sidebar] backgroundColor)
    "aksen": "#0a7a86",            # label kecil di atas judul, status "tercapai"
    "teks": "#0d2b33",             # teks utama (config: textColor)
    "abu": "#51707a",              # teks keterangan
    "kartu": "#ffffff",            # latar kartu dan isian
    "putih": "#ffffff",            # teks di atas warna gelap
    "garis": "#dcebec",            # garis kartu
    "garis_isian": "#cfe1e3",      # garis isian (config: borderColor)
    "garis_tabel": "#e8f2f3",
    "latar_lembut": "#e6f1f2",     # latar tab bersegmen dan tombol plus-minus (config: secondaryBackgroundColor)
    "kepala_tabel": "#f6fbfb",
    # arah faktor (juga dipakai grafik)
    "naik": "#c0462f",             # merah bata: menaikkan peluang batal, recall, batal sebenarnya
    "turun": "#0a88a6",            # biru toska: menurunkan peluang batal, garis perkiraan, precision
    "sumbu_nol": "#9fb8bf",
    # tiga tindakan
    "rendah_latar": "#dff2f4", "rendah_teks": "#08566a",
    "konfirmasi_latar": "#f7ecd6", "konfirmasi_teks": "#75561a",
    "overbooking_latar": "#c0462f", "overbooking_teks": "#ffffff",
    "meter_rendah": "#cfeaee", "meter_konfirmasi": "#ecd3a0", "meter_overbooking": "#c0462f",
    "saran_rendah": "#e8f4f5", "saran_rendah_teks": "#0d2b33",
    "saran_konfirmasi": "#faf3e4", "saran_konfirmasi_teks": "#3a2c12",
    "saran_overbooking": "#fbece8", "saran_overbooking_teks": "#4a1a10",
    "catatan_latar": "#fdf6e3", "catatan_garis": "#efdfae", "catatan_teks": "#6b5212",
    "status_belum": "#7f5d1d",     # status "kurang dari sasaran"
    "unggah_garis": "#9fd0d6",
    # menu samping
    "sisi_teks": "#cfe8ec", "sisi_redup": "#a9d3da", "sisi_kredit": "#9cc7cf", "sisi_angka": "#f1dfb8",
    "sisi_sorot": "rgba(143,230,236,.10)", "sisi_aktif": "rgba(143,230,236,.16)", "sisi_kartu": "rgba(143,230,236,.06)", "sisi_kartu_garis": "rgba(143,230,236,.20)",
    "logo_latar": "#f3ecdf", "logo_garis": "#08566a", "logo_centang": "#8c6a2c",
}

st.set_page_config(page_title="Cek Risiko Batal Reservasi Hotel", page_icon=":material/event_available:",
                   layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------------------
# Gaya tampilan
# ---------------------------------------------------------------------------
CSS = f"""
<style>
/* Kerangka halaman */
.block-container {{ padding-top: 2.8rem; padding-bottom: 3rem; max-width: 1240px; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="InputInstructions"] {{ display: none; }}  /* petunjuk bawaan "Press Enter to apply" */
/* tombol bawaan di pojok grafik (Show data, Download as PNG, Copy Vega-Lite spec, Fullscreen) hanya berbahasa Inggris */
[data-testid="stFullScreenFrame"]:has([data-testid="stVegaLiteChart"]) [data-testid="stElementToolbar"] {{ display: none; }}
/* tulisan bawaan "No results" saat pencarian di dropdown tidak menemukan apa pun */
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:not([data-key]) > span {{ font-size: 0; }}
[data-testid="stSelectboxVirtualDropdown"] [role="option"]:not([data-key]) > span::after {{ content: "Tidak ada yang cocok"; font-size: .95rem; }}
.kecil {{ color: {W['abu']}; font-size: .85rem; line-height: 1.5; }}

/* Judul halaman */
.kepala {{ margin-bottom: .2rem; }}
.kepala .atas {{ margin: 0 0 .5rem; color: {W['aksen']}; font-size: .78rem; font-weight: 700; letter-spacing: .1em; text-transform: uppercase; }}
.kepala .judul {{ margin: 0 0 .6rem; color: {W['teks']}; font-size: 2rem; line-height: 1.2; font-weight: 800; letter-spacing: -.01em; }}
.kepala .isi {{ margin: 0; color: {W['abu']}; font-size: 1rem; line-height: 1.6; max-width: 46rem; }}

/* Kartu putih (container dengan key berawalan kartu_) */
[class*="st-key-kartu_"] {{ background: {W['kartu']}; border: 1px solid {W['garis']} !important; border-radius: 16px !important; padding: 1.3rem 1.3rem !important; }}
.kartu-judul {{ display: flex; justify-content: space-between; align-items: center; gap: .5rem 1rem; flex-wrap: wrap; }}
.kartu-judul .nama {{ color: {W['teks']}; font-size: 1.06rem; font-weight: 700; }}
.legenda {{ display: flex; gap: 1rem; color: {W['abu']}; font-size: .78rem; }}
.legenda span {{ display: inline-flex; align-items: center; gap: .4rem; }}
.legenda i {{ display: inline-block; width: 10px; height: 10px; border-radius: 3px; }}

/* Tab formulir dibuat seperti tombol bersegmen */
.st-key-kartu_form [role="tablist"] {{ background: {W['latar_lembut']}; border-radius: 12px; padding: 4px; gap: 4px; border: 0; box-shadow: none; }}
.st-key-kartu_form [data-testid="stTab"] {{ flex: 1 1 0; justify-content: center; height: 40px; padding: 0 .6rem; border-radius: 9px; color: {W['abu']}; }}
.st-key-kartu_form [data-testid="stTab"] p {{ font-size: .9rem; font-weight: 600; }}
.st-key-kartu_form [data-testid="stTab"][aria-selected="true"] {{ background: {W['kartu']}; color: {W['utama']}; box-shadow: 0 1px 3px {W['utama']}24; }}
.st-key-kartu_form .react-aria-SelectionIndicator {{ display: none; }}
.st-key-kartu_form {{ container-type: inline-size; }}
@container (max-width: 420px) {{ .st-key-kartu_form [data-testid="stTab"] {{ padding: 0 .25rem; }} .st-key-kartu_form [data-testid="stTab"] p {{ font-size: .8rem; }} }}
.st-key-kartu_form [data-testid="stHorizontalBlock"] {{ align-items: flex-end; }}

/* Isian putih bergaris, setinggi 44 px */
[data-testid="stNumberInputContainer"], [data-testid="stSelectbox"] [role="group"], [data-testid="stTextInputRootElement"] {{
    min-height: 44px; background: {W['kartu']}; border: 1px solid {W['garis_isian']}; border-radius: 10px; }}
[data-testid="stNumberInputContainer"] {{ align-items: center; }}
[data-testid="stNumberInputContainer"] > div {{ align-items: center; height: 100%; }}
[data-testid="stNumberInputContainer"] input, [data-testid="stSelectbox"] input {{ background: transparent; font-size: .9rem; }}
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] {{ background: {W['latar_lembut']}; border-radius: 8px; margin: 0 2px; width: 32px; height: 32px; }}

/* Tombol pilihan (pills): yang terpilih berwarna penuh */
button[data-variant="pills"] {{ min-height: 38px; padding: 0 .95rem; font-weight: 600; background: {W['kartu']}; }}
button[data-variant="pills"][aria-checked="true"], button[data-variant="pills"][data-selected="true"] {{ background: {W['utama']} !important; border-color: {W['utama']} !important; }}
button[data-variant="pills"][aria-checked="true"] *, button[data-variant="pills"][data-selected="true"] * {{ color: {W['putih']} !important; }}
.label-contoh {{ color: {W['abu']}; font-size: .85rem; font-weight: 600; white-space: nowrap; }}

/* Kartu hasil */
.kartu {{ background: {W['kartu']}; border: 1px solid {W['garis']}; border-radius: 16px; padding: 1.4rem 1.5rem; }}
.kartu .baris {{ display: flex; justify-content: space-between; align-items: flex-start; gap: .5rem 1rem; flex-wrap: wrap; }}
.kartu .label {{ color: {W['abu']}; font-size: .82rem; font-weight: 600; margin-bottom: .1rem; }}
.kartu .angka {{ color: {W['teks']}; font-size: 3.5rem; font-weight: 800; line-height: 1; letter-spacing: -.02em; font-variant-numeric: tabular-nums; }}
.kartu .ringkas {{ color: {W['teks']}; font-size: .95rem; line-height: 1.6; margin: .2rem 0 0; }}
.chip {{ display: inline-flex; align-items: center; height: 32px; padding: 0 .8rem; border-radius: 999px; font-size: .82rem; font-weight: 700; white-space: nowrap; }}
.chip-rendah {{ background: {W['rendah_latar']}; color: {W['rendah_teks']}; }}
.chip-konfirmasi {{ background: {W['konfirmasi_latar']}; color: {W['konfirmasi_teks']}; }}
.chip-overbooking {{ background: {W['overbooking_latar']}; color: {W['overbooking_teks']}; }}
.meter {{ position: relative; height: 12px; display: flex; margin: 1.4rem 0 2.2rem; }}
.meter .z1 {{ background: {W['meter_rendah']}; border-radius: 999px 0 0 999px; }}
.meter .z2 {{ background: {W['meter_konfirmasi']}; }}
.meter .z3 {{ background: {W['meter_overbooking']}; border-radius: 0 999px 999px 0; }}
.meter .penanda {{ position: absolute; top: -6px; width: 24px; height: 24px; margin-left: -12px; box-sizing: border-box; border-radius: 50%;
                  background: {W['utama']}; border: 4px solid {W['kartu']}; box-shadow: 0 2px 6px {W['utama']}59; }}
.kartu {{ container-type: inline-size; }}
@container (max-width: 330px) {{ .meter .tanda.ujung {{ display: none; }} .meter .tanda.b2 {{ margin-top: 16px; }} .meter {{ margin-bottom: 3.2rem; }} }}
.meter .tanda {{ position: absolute; top: 20px; color: {W['abu']}; font-size: .74rem; transform: translateX(-50%); white-space: nowrap; font-variant-numeric: tabular-nums; }}
.saran {{ display: flex; flex-direction: column; gap: .25rem; border-radius: 12px; padding: .9rem 1rem; margin-top: 1rem; font-size: .9rem; line-height: 1.6; }}
.saran b {{ font-size: .93rem; }}
.saran.rendah {{ background: {W['saran_rendah']}; color: {W['saran_rendah_teks']}; }}
.saran.konfirmasi {{ background: {W['saran_konfirmasi']}; color: {W['saran_konfirmasi_teks']}; }}
.saran.overbooking {{ background: {W['saran_overbooking']}; color: {W['saran_overbooking_teks']}; }}
.catatan {{ background: {W['catatan_latar']}; border: 1px solid {W['catatan_garis']}; border-radius: 12px; padding: .55rem .9rem; margin-top: .6rem;
           color: {W['catatan_teks']}; font-size: .86rem; line-height: 1.45; }}
div[data-testid="stColumn"]:has(.penanda-sticky) {{ position: sticky; top: 3rem; align-self: flex-start; }}
[data-testid="stElementContainer"]:has(> .stHtml .penanda-sticky), [data-testid="stElementContainer"]:has(.penanda-sticky) {{ display: none; }}

/* Unggah file: ikon, teks Indonesia, lalu tombol "Pilih file" */
[data-testid="stFileUploaderDropzone"] {{ min-height: 236px; box-sizing: border-box; flex-direction: column; justify-content: center; align-items: center;
                                          gap: .9rem; text-align: center; background: {W['kartu']}; border: 2px dashed {W['unggah_garis']}; border-radius: 16px; }}
[data-testid="stFileUploaderDropzone"]::before {{ content: "upload_file"; order: 0; font-family: "Material Symbols Rounded"; font-size: 26px; color: {W['utama']};
                                                  display: flex; align-items: center; justify-content: center; width: 52px; height: 52px; border-radius: 50%; background: {W['rendah_latar']}; }}
[data-testid="stFileUploaderDropzoneInstructions"] {{ order: 1; margin: 0; }}
[data-testid="stFileUploaderDropzone"] > span {{ order: 2; }}
[data-testid="stFileUploaderDropzoneInstructions"] > div {{ display: flex; flex-direction: column; align-items: center; }}
[data-testid="stFileUploaderDropzoneInstructions"] > div > span, [data-testid="stFileUploaderDropzoneInstructions"] > div > small {{ display: none; }}
[data-testid="stFileUploaderDropzoneInstructions"] > div::before {{ content: "Seret file CSV ke sini"; color: {W['teks']}; font-size: 1.02rem; font-weight: 700; }}
[data-testid="stFileUploaderDropzoneInstructions"] > div::after {{ content: "CSV, maksimal 20 MB dan 50.000 baris · pemisah koma atau titik koma";
                                                                   margin-top: .3rem; color: {W['abu']}; font-size: .82rem; }}
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {{ display: none; }}
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"]::after {{ content: "Pilih file"; font-weight: 600; }}
.st-key-kartu_contoh {{ min-height: 236px; }}
.langkah-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 1rem; }}
.langkah-kartu {{ background: {W['kartu']}; border: 1px solid {W['garis']}; border-radius: 16px; padding: 1.2rem 1.3rem; }}
.langkah-kartu .no {{ display: inline-flex; width: 2rem; height: 2rem; align-items: center; justify-content: center; margin-bottom: .6rem;
                     background: {W['utama']}; color: {W['putih']}; border-radius: 50%; font-size: .9rem; font-weight: 700; }}
.langkah-kartu h4 {{ margin: 0 0 .3rem; padding: 0; color: {W['teks']}; font-size: 1rem; font-weight: 700; }}
.langkah-kartu p {{ margin: 0; color: {W['abu']}; font-size: .88rem; line-height: 1.55; }}

/* Kartu angka */
.angka-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 1rem; }}
.angka-grid.kecil {{ grid-template-columns: repeat(3, minmax(0, 1fr)); gap: .7rem; margin: .7rem 0 .8rem; }}
.angka-grid.kecil .angka-kartu {{ padding: .9rem .95rem; }}
.angka-grid.kecil .nilai {{ font-size: 1.55rem; }}
.angka-kartu {{ display: flex; flex-direction: column; gap: .3rem; background: {W['kartu']}; border: 1px solid {W['garis']}; border-radius: 14px; padding: 1.1rem 1.2rem; }}
.angka-kartu .nama {{ color: {W['abu']}; font-size: .82rem; font-weight: 600; }}
.angka-kartu .nilai {{ color: {W['teks']}; font-size: 1.9rem; font-weight: 800; line-height: 1.15; font-variant-numeric: tabular-nums; }}
.angka-kartu .sub {{ color: {W['abu']}; font-size: .82rem; }}
.angka-kartu .status {{ margin-top: .3rem; font-size: .8rem; font-weight: 700; }}
.angka-kartu .status.ya {{ color: {W['aksen']}; }}
.angka-kartu .status.belum {{ color: {W['status_belum']}; }}

/* Tabel ringkas dan kartu waspada */
.tabel {{ width: 100%; border-collapse: collapse; background: {W['kartu']}; font-size: .9rem; font-variant-numeric: tabular-nums; }}
.tabel-bungkus {{ border: 1px solid {W['garis']}; border-radius: 14px; overflow-x: auto; background: {W['kartu']}; }}
.tabel th {{ height: 42px; padding: 0 1rem; background: {W['kepala_tabel']}; color: {W['abu']}; font-size: .74rem; font-weight: 700; letter-spacing: .04em;
            text-transform: uppercase; text-align: left; border-bottom: 1px solid {W['garis']}; white-space: nowrap; }}
.tabel td {{ height: 50px; padding: 0 1rem; border-bottom: 1px solid {W['garis_tabel']}; color: {W['teks']}; white-space: nowrap; }}
.tabel tr:last-child td {{ border-bottom: 0; }}
.tabel .kanan {{ text-align: right; }}
.waspada-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }}
.waspada {{ display: flex; flex-direction: column; gap: .45rem; background: {W['kartu']}; border: 1px solid {W['garis']}; border-radius: 14px; padding: 1.15rem 1.25rem; }}
.waspada .nama {{ display: flex; gap: .6rem; align-items: baseline; color: {W['teks']}; font-size: .95rem; font-weight: 700; }}
.waspada .nama span {{ color: {W['aksen']}; font-size: .8rem; font-variant-numeric: tabular-nums; }}
.waspada p {{ margin: 0; color: {W['abu']}; font-size: .87rem; line-height: 1.65; }}
.waspada b {{ color: {W['teks']}; }}

/* Lain-lain */
[data-testid="stExpander"] details {{ background: {W['kartu']}; border-color: {W['garis']}; border-radius: 12px; }}
[data-testid="stTabs"] [data-baseweb="tab"] p {{ font-weight: 600; }}

/* Menu samping */
[data-testid="stSidebar"][data-collapsed="false"] {{ width: 280px !important; min-width: 280px !important; max-width: 280px !important; }}
[data-testid="stSidebarUserContent"] {{ padding-top: 1.4rem; }}
.merek {{ display: flex; align-items: center; gap: 12px; padding: 0 6px 1.2rem; }}
.merek .logo {{ display: flex; align-items: center; justify-content: center; flex: none; width: 40px; height: 40px; border-radius: 11px; background: {W['logo_latar']}; }}
.merek .nama {{ margin: 0; color: {W['putih']}; font-size: .92rem; font-weight: 700; line-height: 1.25; white-space: nowrap; }}
.merek .sub {{ margin: 0; color: {W['sisi_redup']}; font-size: .76rem; line-height: 1.4; white-space: nowrap; }}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{ min-height: 44px; padding: 0 .85rem; border-radius: 10px; }}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {{ background: {W['sisi_sorot']}; }}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p {{ color: {W['sisi_teks']}; font-size: .9rem; font-weight: 500; }}
[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] span[data-testid="stIconMaterial"] {{ color: {W['sisi_teks']}; }}
.st-key-nav_aktif [data-testid="stPageLink-NavLink"] {{ background: {W['sisi_aktif']}; }}
.st-key-nav_aktif [data-testid="stPageLink-NavLink"] p, .st-key-nav_aktif [data-testid="stPageLink-NavLink"] span[data-testid="stIconMaterial"] {{ color: {W['putih']}; font-weight: 600; }}
.status-sisi {{ border: 1px solid {W['sisi_kartu_garis']}; background: {W['sisi_kartu']}; border-radius: 12px; padding: .9rem 1rem;
               display: flex; flex-direction: column; gap: .45rem; margin-top: 1.4rem; }}
.status-sisi .judul {{ color: {W['sisi_redup']}; font-size: .72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }}
.status-sisi .baris {{ display: flex; justify-content: space-between; color: {W['putih']}; font-size: .86rem; }}
.status-sisi .baris b {{ color: {W['sisi_angka']}; font-variant-numeric: tabular-nums; }}
.status-sisi .ket {{ color: {W['sisi_redup']}; font-size: .76rem; }}
.kredit {{ margin: 1rem 0 0; padding: 0 6px; color: {W['sisi_kredit']}; font-size: .72rem; line-height: 1.5; }}
</style>
"""

# Logo kalender reservasi. Ditulis sebagai gambar SVG di dalam kode supaya repositori tidak bertambah file.
LOGO_SVG = (f'<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" '
            f'stroke="{W["logo_garis"]}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<rect x="3" y="5" width="18" height="16" rx="2"/><path d="M3 10h18M8 3v4M16 3v4"/>'
            f'<path d="M8.5 15.5l2.5 2.5 4.5-4.5" stroke="{W["logo_centang"]}"/></svg>')
LOGO = f'<img src="data:image/svg+xml;base64,{base64.b64encode(LOGO_SVG.encode()).decode()}" width="22" height="22" alt="">'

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


# Nama kolom untuk tampilan. Dua nama riwayat dibuat lebih jelas di sini saja,
# supaya persiapan.py tetap sama persis dengan sel notebook yang menulisnya.
NAMA = {**P.NAMA, "previous_cancellations": "Reservasi lalu: batal",
        "previous_bookings_not_canceled": "Reservasi lalu: tidak batal"}


def ganti_nama(teks):
    """Menyamakan nama kolom di pesan dari persiapan.py dengan nama di tampilan."""
    for k in ["previous_bookings_not_canceled", "previous_cancellations"]:
        teks = teks.replace(P.NAMA[k], NAMA[k])
    return teks


def kepala(atas, judul, isi=None):
    teks = f'<p class="isi">{isi}</p>' if isi else ""
    st.html(f'<div class="kepala"><p class="atas">{atas}</p><p class="judul">{judul}</p>{teks}</div>')


def kartu_angka(nama, nilai, sub, status=None, tercapai=True, penjelasan=""):
    """Kartu angka seperti st.metric, tetapi teksnya boleh turun baris (tidak terpotong)."""
    baris_status = f'<span class="status {"ya" if tercapai else "belum"}">{status}</span>' if status else ""
    return (f'<div class="angka-kartu" title="{penjelasan}"><span class="nama">{nama}</span><span class="nilai">{nilai}</span>'
            f'<span class="sub">{sub}</span>{baris_status}</div>')


def bingkai(grafik, tinggi):
    """Latar putih dan jarak tepi pada grafik, supaya label sumbu tidak terpotong."""
    return (grafik.properties(height=tinggi, padding={"left": 16, "top": 6, "right": 8, "bottom": 4})
            .configure(background=W["kartu"]).configure_view(stroke=None))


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
                      "Contract": "Contract – kontrak", "Group": "Group – rombongan"},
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
    "Risiko rendah": {},
    "Perlu konfirmasi": {"f_lead": 117, "f_khusus": 1, "f_wkday": 4, "f_wkend": 1, "f_adr": 108.0, "f_negara": "NOR"},
    "Kandidat overbooking": {"f_lead": 40, "f_khusus": 0, "f_wkday": 3, "f_wkend": 0, "f_adr": 134.1, "f_negara": "CHN"},
}


def terapkan_contoh(nama):
    st.session_state.update({**DEFAULT_FORM, **CONTOH[nama]})


def contoh_yang_cocok():
    """Nama contoh yang isinya sama persis dengan formulir sekarang, supaya tombolnya tampil terpilih."""
    s = st.session_state
    for nama, isi in CONTOH.items():
        if all(s.get(k) == v for k, v in {**DEFAULT_FORM, **isi}.items()):
            return nama
    return None


def pilih_contoh():
    if st.session_state.get("contoh_pilih"):
        terapkan_contoh(st.session_state["contoh_pilih"])


def pulihkan_form():
    simpan = st.session_state.get("form_simpan", {})
    for k, v in DEFAULT_FORM.items():
        if k not in st.session_state:
            st.session_state[k] = simpan.get(k, v)


def simpan_form():
    st.session_state["form_simpan"] = {k: st.session_state[k] for k in DEFAULT_FORM if k in st.session_state}


def tidak_negatif(kunci):
    """Isian angka sengaja tidak diberi batas bawah dan atas. Pesan batas bawaan Streamlit hanya berbahasa Inggris,
    dan nilai besar tetap dihitung dengan catatan, sama seperti di Cek banyak reservasi. Angka negatif dikembalikan ke 0."""
    v = st.session_state.get(kunci)
    if v is not None and v < 0:
        st.session_state[kunci] = 0.0 if isinstance(v, float) else 0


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
    mepet = (bo - br) < 0.2  # supaya dua tulisan batas tidak bertumpuk
    return f"""
    <div class="meter">
      <div class="z1" style="width:{kiri(br)}"></div>
      <div class="z2" style="width:{(bo - br) * 100:.2f}%"></div>
      <div class="z3" style="width:{(1 - bo) * 100:.2f}%"></div>
      <div class="penanda" style="left:{kiri(p)}"></div>
      <div class="tanda ujung" style="left:0%;transform:none">0%</div>
      <div class="tanda" style="left:{kiri(br)}">retensi &ge; {persen(br)}</div>
      <div class="tanda b2" style="left:{kiri(bo)};{'margin-top:16px' if mepet else ''}">overbooking &ge; {persen(bo)}</div>
      <div class="tanda ujung" style="left:100%;transform:translateX(-100%)">100%</div>
    </div>"""


def teks_saran(tindakan, br, bo):
    if tindakan == P.TINDAKAN_RENDAH:
        return ("<b>Belum perlu tindakan khusus</b>"
                f"<span>Peluangnya di bawah batas retensi ({desimal(br)}). Pantau seperti reservasi biasa.</span>")
    if tindakan == P.TINDAKAN_KONFIRMASI:
        u = ukuran_di_uji(br)
        return ("<b>Sebaiknya hubungi tamu untuk konfirmasi</b>"
                f"<span>Peluangnya melewati batas retensi ({desimal(br)}). Pada data uji, dari 100 reservasi yang ditandai seperti ini "
                f"sekitar {koma(u['precision'] * 100, 0)} memang batal dan sisanya tetap datang. Sampaikan sebagai konfirmasi yang ramah, "
                "bukan dugaan bahwa tamu akan batal.</span>")
    u = ukuran_di_uji(bo)
    return ("<b>Layak diperhitungkan untuk overbooking</b>"
            f"<span>Peluangnya melewati batas overbooking ({desimal(bo)}), dan juga cukup tinggi untuk dikonfirmasi lebih dulu. "
            f"Pada data uji, dari 100 reservasi yang ditandai seperti ini sekitar {koma(u['precision'] * 100, 0)} memang batal; sisanya tetap datang, "
            "dan inilah risiko tamu tidak kebagian kamar. Berapa kamar yang boleh dijual lebih tetap keputusan revenue manager.</span>")


def grafik_faktor(kontribusi, X_baris, n=6):
    s = kontribusi.reindex(kontribusi.abs().sort_values(ascending=False).index).head(n)
    d = pd.DataFrame({
        "Faktor": [f"{NAMA[k]}: {teks_nilai(k, X_baris[k])}" for k in s.index],
        "Pengaruh": s.to_numpy(),
        "Arah": np.where(s.to_numpy() >= 0, "Menaikkan peluang", "Menurunkan peluang"),
    })
    batas = float(max(d["Pengaruh"].abs().max(), 0.3)) * 1.08
    dasar = alt.Chart(d).encode(
        y=alt.Y("Faktor:N", sort=None, axis=alt.Axis(title=None, labelLimit=300, labelFontSize=13, ticks=False, domain=False)),
        x=alt.X("Pengaruh:Q", scale=alt.Scale(domain=[-batas, batas]),
                axis=alt.Axis(title=None, labels=False, ticks=False, grid=False, domain=False)))
    batang = dasar.mark_bar(cornerRadiusEnd=4, size=16).encode(
        color=alt.Color("Arah:N", scale=alt.Scale(domain=["Menaikkan peluang", "Menurunkan peluang"], range=[W["naik"], W["turun"]]), legend=None),
        tooltip=[alt.Tooltip("Faktor:N"), alt.Tooltip("Arah:N"), alt.Tooltip("Pengaruh:Q", format="+.2f", title="Skor pengaruh")])
    nol = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color=W["sumbu_nol"]).encode(x="x:Q")
    return bingkai(batang + nol, 38 * len(d))


def panel_hasil(row):
    X, status = P.siapkan(row, INFO)
    if not status.loc[0, "lolos"]:
        st.error("Data belum bisa dihitung: " + ganti_nama(status.loc[0, "alasan"]) + ".")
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
        <span class="chip chip-{kls}">{t}</span>
      </div>
      {meter_html(p, br, bo)}
      <p class="ringkas">Dari 100 reservasi dengan ciri seperti ini, sekitar <b>{seratus}</b> diperkirakan batal.</p>
      <div class="saran {kls}">{teks_saran(t, br, bo)}</div>
    </div>""")
    for c in [c for c in pd.Series([status.loc[0, "catatan"]]).str.split(r"; (?=[A-Z])", regex=True)[0] if c]:
        st.html(f'<div class="catatan">&#9888;&nbsp; {ganti_nama(c)}.</div>')

    kontribusi, _ = P.hitung_faktor(MODEL, X)
    k = kontribusi.iloc[0]
    with st.container(border=True, key="kartu_faktor"):
        st.html(f'<div class="kartu-judul"><span class="nama">Faktor yang paling memengaruhi</span><span class="legenda">'
                f'<span><i style="background:{W['naik']}"></i>Menaikkan</span><span><i style="background:{W['turun']}"></i>Menurunkan</span></span></div>')
        st.altair_chart(grafik_faktor(k, X.iloc[0]), width="stretch")
        naik = [NAMA[x].lower().replace(": ", " yang ") for x in k[k > 0].sort_values(ascending=False).index[:2]]
        turun = [NAMA[x].lower().replace(": ", " yang ") for x in k[k < 0].sort_values().index[:2]]
        kalimat = []
        if naik:
            kalimat.append("Yang paling menaikkan peluang: " + " dan ".join(naik) + ".")
        if turun:
            kalimat.append("Yang paling menurunkan: " + " dan ".join(turun) + ".")
        st.caption(" ".join(kalimat))
        with st.expander("Cara membaca grafik ini"):
            st.markdown(
                "- Batang **merah bata** menaikkan peluang batal dibanding reservasi rata-rata, batang **biru toska** menurunkannya. "
                "Makin panjang, makin kuat pengaruhnya pada skor model.\n"
                "- Ini menjelaskan **cara model menghitung**, bukan sebab tamu membatalkan. Misalnya agen tertentu terlihat menaikkan peluang, "
                "bukan berarti agen itu yang membuat tamu batal; agen, negara, dan segmen pasar saling berkaitan.\n"
                "- Grafik ini hanya menampilkan enam faktor terbesar, dihitung dengan `pred_contrib` bawaan LightGBM yang setara dengan nilai SHAP.")


def halaman_satu():
    kepala("Cek satu reservasi", "Seberapa besar peluang reservasi ini dibatalkan?",
           "Isi data pemesanan. Peluang batal, alasannya, dan saran tindakan langsung muncul di panel hasil.")
    pulihkan_form()
    st.session_state["contoh_pilih"] = contoh_yang_cocok()
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.html('<span class="label-contoh">Isi dengan contoh</span>', width="content")
        st.pills("Isi dengan contoh", list(CONTOH), key="contoh_pilih", on_change=pilih_contoh, label_visibility="collapsed")
    kiri, kanan = st.columns([1.25, 1], gap="medium")

    with kiri:
        with st.container(border=True, key="kartu_form"):
            st.html('<div class="kartu-judul"><span class="nama">Data reservasi</span><span class="kecil">23 isian · 4 kelompok</span></div>')
            t1, t2, t3, t4 = st.tabs(["Pemesanan", "Menginap", "Asal tamu", "Riwayat"])
            with t1:
                st.radio("Jenis hotel", ["City Hotel", "Resort Hotel"], key="f_hotel", horizontal=True)
                a, b = st.columns(2)
                a.number_input("Hari sebelum menginap", step=1, key="f_lead", on_change=tidak_negatif, args=("f_lead",),
                               help="Dipesan berapa hari sebelum tanggal menginap (lead time). Makin jauh, makin besar peluang batal.")
                b.selectbox("Jenis deposit", opsi("deposit_type"), key="f_deposit", format_func=lambda v: LABEL["deposit_type"].get(v, v),
                            help="Tanpa deposit: tidak ada uang muka. Non Refund: uang muka tidak dikembalikan. Refundable: uang muka bisa dikembalikan.")
                a, b = st.columns(2)
                a.number_input("Permintaan khusus", step=1, key="f_khusus", on_change=tidak_negatif, args=("f_khusus",),
                               help="Jumlah permintaan khusus, misalnya kamar lantai atas atau tempat tidur tambahan.")
                b.number_input("Perubahan pemesanan", step=1, key="f_perubahan", on_change=tidak_negatif, args=("f_perubahan",),
                               help="Jumlah perubahan pada pesanan setelah dibuat.")
                st.number_input("Hari di daftar tunggu", step=1, key="f_tunggu", on_change=tidak_negatif, args=("f_tunggu",),
                                help="Lama reservasi menunggu konfirmasi sebelum diterima. Kebanyakan reservasi 0 hari.")
                st.caption("Permintaan khusus dan perubahan pemesanan bisa bertambah mendekati kedatangan. Isi dengan nilai terkini.")
            with t2:
                a, b = st.columns(2)
                a.number_input("Malam akhir pekan", step=1, key="f_wkend", on_change=tidak_negatif, args=("f_wkend",), help="Jumlah malam yang jatuh pada Sabtu dan Minggu.")
                b.number_input("Malam hari kerja", step=1, key="f_wkday", on_change=tidak_negatif, args=("f_wkday",), help="Jumlah malam yang jatuh pada Senin sampai Jumat.")
                a, b, c3 = st.columns(3)
                a.number_input("Dewasa", step=1, key="f_dewasa", on_change=tidak_negatif, args=("f_dewasa",))
                b.number_input("Anak", step=1, key="f_anak", on_change=tidak_negatif, args=("f_anak",))
                c3.number_input("Bayi", step=1, key="f_bayi", on_change=tidak_negatif, args=("f_bayi",))
                a, b = st.columns([1.5, 1])
                a.selectbox("Paket makan", opsi("meal"), key="f_meal", format_func=lambda v: LABEL["meal"].get(v, v),
                            help="BB: sarapan. HB: sarapan dan satu kali makan. FB: tiga kali makan. SC: tanpa paket makan.")
                b.selectbox("Tipe kamar dipesan", opsi("reserved_room_type"), key="f_kamar")
                st.number_input("Tarif rata-rata per malam", step=5.0, key="f_adr", on_change=tidak_negatif, args=("f_adr",), format="%.1f",
                                help="Total pendapatan kamar dibagi jumlah malam (ADR). Satuannya mengikuti data latih.")
            with t3:
                st.selectbox("Segmen pasar", opsi("market_segment"), key="f_segmen", format_func=lambda v: LABEL["market_segment"].get(v, v),
                             help="Online TA: biro perjalanan online. Offline TA/TO: biro atau operator konvensional. Direct: langsung ke hotel. Corporate: perusahaan. Groups: rombongan. Complementary: gratis.")
                a, b = st.columns(2)
                a.selectbox("Saluran distribusi", opsi("distribution_channel"), key="f_saluran", format_func=lambda v: LABEL["distribution_channel"].get(v, v),
                            help="Lewat mana pemesanan masuk. TA/TO: biro atau operator. GDS: sistem reservasi global.")
                b.selectbox("Tipe pelanggan", opsi("customer_type"), key="f_tipe", format_func=lambda v: LABEL["customer_type"].get(v, v),
                            help="Transient: tamu individu. Transient-Party: individu yang terkait dengan reservasi individu lain. Contract: ada kontrak. Group: bagian dari rombongan.")
                negara = [x for x in opsi("country") if x != "Unknown"]
                st.selectbox("Negara asal tamu", negara + ["Unknown", "Lainnya"], key="f_negara",
                             format_func=lambda v: "Negara lain" if v == "Lainnya" else (f"{nama_negara(v)} ({v})" if v != "Unknown" else "Tidak diketahui"))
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
                a.number_input(NAMA["previous_cancellations"], step=1, key="f_batal_lalu", on_change=tidak_negatif, args=("f_batal_lalu",),
                               help="Jumlah reservasi tamu ini sebelumnya yang dibatalkan.")
                b.number_input(NAMA["previous_bookings_not_canceled"], step=1, key="f_tidak_batal_lalu", on_change=tidak_negatif, args=("f_tidak_batal_lalu",),
                               help="Jumlah reservasi tamu ini sebelumnya yang tidak dibatalkan.")
                st.caption("Dua isian ini hanya berarti kalau tamunya pernah memesan sebelumnya.")

    with kanan:
        st.html('<span class="penanda-sticky"></span>')
        panel_hasil(baris_dari_form())

    simpan_form()


# ---------------------------------------------------------------------------
# HALAMAN 2 - Cek banyak reservasi
# ---------------------------------------------------------------------------
MAKS_BARIS = 50000
# Batas ukuran file diperiksa di sini, bukan lewat maxUploadSize di config.toml, karena pesan bawaan Streamlit
# ("File must be 20.0MB or smaller") hanya berbahasa Inggris dan baru terlihat kalau kursor diarahkan ke file.
BATAS_UNGGAH_MB = 20


def baca_csv(sumber):
    """Membaca CSV dengan pemisah koma atau titik koma, dan penyandian UTF-8 atau Latin-1."""
    isi = sumber.getvalue() if hasattr(sumber, "getvalue") else open(sumber, "rb").read()
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return format_excel_indonesia(pd.read_csv(io.BytesIO(isi), sep=None, engine="python", encoding=enc), isi)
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


@st.cache_data(show_spinner=False)
def jumlah_contoh():
    return len(baca_csv(P.FOLDER / "contoh_reservasi.csv"))


def csv_unduh(df, **kw):
    return df.to_csv(index=False, **kw).encode("utf-8-sig")


def ambil_data_banyak():
    """Mengembalikan (nama_sumber, DataFrame) dari unggahan atau contoh, atau (None, None)."""
    st.session_state.setdefault("pakai_contoh", False)
    kiri, kanan = st.columns([1.75, 1], gap="medium")
    with kiri:
        # Tanpa type=["csv"]: jenis file diperiksa sendiri supaya pesannya berbahasa Indonesia.
        berkas = st.file_uploader("Unggah file CSV reservasi", key="unggah_csv", label_visibility="collapsed")
    with kanan:
        with st.container(border=True, key="kartu_contoh"):
            st.html(f'<div class="kartu-judul"><span class="nama">Belum punya file?</span></div>'
                    f'<p class="kecil" style="margin:.35rem 0 0">Coba dulu dengan {ribu(jumlah_contoh())} reservasi contoh, '
                    'atau unduh template untuk diisi sendiri.</p>')
            if st.button("Pakai data contoh", width="stretch", icon=":material/science:", type="primary"):
                st.session_state["pakai_contoh"] = True
            st.download_button("Unduh template", (P.FOLDER / "template_reservasi.csv").read_bytes(), "template_reservasi.csv",
                               "text/csv", width="stretch", icon=":material/download:")
    if berkas is not None:
        st.session_state["pakai_contoh"] = False
        if not berkas.name.lower().endswith(".csv"):
            st.error(f"File {berkas.name} bukan file CSV. Dari Excel, simpan dulu lewat Save As dengan pilihan 'CSV UTF-8', lalu unggah file .csv-nya.")
            return None, None
        if berkas.size > BATAS_UNGGAH_MB * 1024 * 1024:
            st.error(f"Ukuran file {koma(berkas.size / 1024 / 1024, 1)} MB, lebih dari batas {BATAS_UNGGAH_MB} MB. "
                     "Pecah file menjadi beberapa bagian, lalu unggah satu per satu.")
            return None, None
        try:
            return berkas.name, baca_csv(berkas)
        except Exception as e:
            st.error(f"File tidak bisa dibaca sebagai CSV ({type(e).__name__}). Coba simpan ulang dari Excel sebagai 'CSV UTF-8'.")
            return None, None
    if st.session_state["pakai_contoh"]:
        return "contoh_reservasi.csv", baca_csv(P.FOLDER / "contoh_reservasi.csv")
    return None, None


def panduan_kosong():
    kartu = "".join(
        f'<div class="langkah-kartu"><div class="no">{no}</div><h4>{judul}</h4><p>{isi}</p></div>' for no, judul, isi in [
            ("1", "Siapkan file", "Unduh template, lalu isi satu baris untuk setiap reservasi. Ekspor dari sistem reservasi juga bisa dipakai "
                                  "selama nama kolomnya sama."),
            ("2", "Unggah", "Seret file ke kotak di atas atau pilih dari komputer. Pemisah koma dan titik koma sama-sama terbaca."),
            ("3", "Lihat hasil", "Peluang batal tiap reservasi, daftar yang perlu dikonfirmasi, dan perkiraan jumlah batal per tanggal kedatangan."),
        ])
    st.html(f'<div class="kartu-judul" style="margin:.4rem 0 .9rem"><span class="nama">Cara pakai</span></div><div class="langkah-grid">{kartu}</div>')
    with st.expander("Kolom yang harus ada di file"):
        contoh = pd.read_csv(P.FOLDER / "template_reservasi.csv").iloc[0]
        tabel = pd.DataFrame({"Kolom": P.FITUR, "Arti": [NAMA[k] for k in P.FITUR],
                              "Contoh isi": [str(contoh[k]) if pd.notna(contoh[k]) else "(kosong)" for k in P.FITUR]})
        st.dataframe(tabel, hide_index=True, width="stretch", height=420)
        st.markdown(
            "**Kolom tambahan (boleh tidak ada):**\n"
            "- `tanggal_datang` (format 2017-05-14), atau tiga kolom `arrival_date_year`, `arrival_date_month`, `arrival_date_day_of_month` "
            "seperti di data asli. Dengan kolom ini muncul perkiraan jumlah batal per tanggal.\n"
            "- `is_canceled` (0/1) kalau hasil sebenarnya sudah diketahui, untuk membandingkan perkiraan dengan kenyataan.\n\n"
            "Kolom `children`, `country`, `agent`, dan `company` boleh kosong. Kolom lain yang tidak dikenal diabaikan.")


def halaman_dua():
    kepala("Cek banyak reservasi", "Pantau semua reservasi sekaligus",
           "Unggah file CSV berisi daftar reservasi. Aplikasi menghitung peluang batal tiap reservasi, menandai yang perlu dikonfirmasi, "
           "dan memperkirakan jumlah kamar yang mungkin kosong per tanggal kedatangan.")
    nama, df = ambil_data_banyak()
    if df is None:
        panduan_kosong()
        return

    if len(df) > MAKS_BARIS:
        st.warning(f"File berisi {ribu(len(df))} baris; hanya {ribu(MAKS_BARIS)} baris pertama yang dihitung.")
        df = df.head(MAKS_BARIS)
    try:
        hasil, status, tanggal = hitung_semua(df)
    except P.KolomKurang as e:
        st.error("File belum punya semua kolom yang dibutuhkan.")
        st.markdown("**Kolom yang belum ada:** " + ", ".join(f"`{k}`" for k in e.kolom))
        st.caption("Unduh template untuk melihat nama kolom yang benar (huruf kecil, dengan garis bawah).")
        return

    b = batas_pakai()
    br, bo = b["Retensi"], b["Overbooking"]
    n, n_ok = len(df), int(status["lolos"].sum())
    if n == 0:
        st.error("File ini hanya berisi judul kolom. Belum ada baris reservasi yang bisa dihitung.")
        return
    if n_ok == 0:
        st.error("Tidak ada baris yang bisa dihitung. Lihat alasan penolakan di bawah.")
    hasil = hasil.copy()
    if n_ok:
        hasil["tindakan"] = P.tentukan_tindakan(hasil["peluang_batal"], br, bo)
    if batas_diatur():
        st.info(f"Memakai batas yang Anda atur: retensi {desimal(br)} dan overbooking {desimal(bo)}. "
                "Kembali ke batas bawaan lewat halaman **Atur batas**.", icon=":material/tune:")

    if n_ok == n:
        st.success(f"**{nama}**: {ribu(n)} baris dibaca, semuanya berhasil dihitung.", icon=":material/check_circle:")
    elif n_ok:
        st.warning(f"**{nama}**: {ribu(n)} baris dibaca, {ribu(n_ok)} dihitung. {ribu(n - n_ok)} baris ditolak, alasannya ada di bawah.",
                   icon=":material/warning:")
    ada_nyata = "is_canceled" in df.columns
    if n_ok:
        nyata_total = None
        if ada_nyata:
            nyata_total = int(pd.to_numeric(df["is_canceled"], errors="coerce").reindex(hasil.index).sum())
        kartu = [
            kartu_angka("Perkiraan jumlah batal", koma(hasil["peluang_batal"].sum(), 0),
                        f"{persen(hasil['peluang_batal'].mean(), 1)} dari {ribu(n_ok)} reservasi",
                        penjelasan="Jumlah semua peluang batal. Ini perkiraan untuk seluruh file, bukan daftar siapa yang pasti batal."),
            kartu_angka("Perlu dikonfirmasi", ribu((hasil["peluang_batal"] >= br).sum()), f"batas retensi {desimal(br)}",
                        penjelasan="Reservasi yang sebaiknya dihubungi staf reservasi (keputusan retensi). Sudah termasuk kandidat overbooking."),
            kartu_angka("Kandidat overbooking", ribu((hasil["peluang_batal"] >= bo).sum()), f"batas overbooking {desimal(bo)}",
                        penjelasan="Reservasi yang boleh dipertimbangkan revenue manager dalam hitungan overbooking."),
        ]
        if ada_nyata:
            kartu.append(kartu_angka("Batal sebenarnya", ribu(nyata_total), f"{persen(nyata_total / n_ok, 1)} · dari kolom is_canceled",
                                     penjelasan="Dari kolom is_canceled di file. Bandingkan dengan perkiraan di kiri."))
        st.html('<div class="angka-grid">' + "".join(kartu) + "</div>")
        if nama == "contoh_reservasi.csv":
            st.caption("Data contoh berisi reservasi dari data uji yang datang 1 sampai 14 Mei 2017 (20% reservasi periode itu). "
                       "Pembatalan sebenarnya lebih banyak dari perkiraan, karena model cenderung terlalu rendah pada periode dengan tingkat batal "
                       "yang naik (lihat poin 1 di halaman Tentang model).")

    if (~status["lolos"]).any():
        with st.expander(f"{int((~status['lolos']).sum())} baris ditolak", icon=":material/error:", expanded=True):
            tolak = status[~status["lolos"]].copy()
            tolak.insert(0, "Baris di file", tolak.index + 2)
            tolak["alasan"] = tolak["alasan"].map(ganti_nama)
            st.dataframe(tolak[["Baris di file", "alasan"]].rename(columns={"alasan": "Alasan"}), hide_index=True, width="stretch",
                         height=int(min(240, 35 * (len(tolak) + 1) + 3)),
                         column_config={"Baris di file": st.column_config.NumberColumn(width=100, alignment="left"),
                                        "Alasan": st.column_config.TextColumn(width=760)})
            st.caption("Nomor baris dihitung seperti di Excel (baris 1 adalah judul kolom).")
    n_cat = int((status.loc[status["lolos"], "catatan"] != "").sum())
    if n_cat:
        with st.expander(f"{n_cat} baris punya catatan (tetap dihitung)", icon=":material/info:"):
            ringkas = status.loc[status["lolos"], "catatan"].str.split(r"; (?=[A-Z])", regex=True).explode()
            ringkas = ringkas[ringkas != ""].map(ganti_nama).value_counts().rename_axis("Catatan").reset_index(name="Jumlah baris")
            st.dataframe(ringkas, hide_index=True, width="stretch")
    if not n_ok:
        return

    # data pendukung
    hasil["baris_di_file"] = hasil.index + 2
    if tanggal is not None:
        hasil["tanggal_datang"] = tanggal.reindex(hasil.index).dt.date
    if ada_nyata:
        hasil["batal_nyata"] = pd.to_numeric(df["is_canceled"], errors="coerce").reindex(hasil.index)

    tab1, tab2, tab3 = st.tabs(["Daftar reservasi", "Perkiraan per tanggal", "Unduh"])
    with tab1:
        jumlah = hasil["tindakan"].value_counts()
        a, b2 = st.columns([2, 1])
        pilih = a.pills("Tindakan", P.URUTAN_TINDAKAN, selection_mode="multi", default=[P.TINDAKAN_KONFIRMASI, P.TINDAKAN_OVERBOOKING],
                        key="filter_tindakan", format_func=lambda t: f"{t}  {ribu(jumlah.get(t, 0))}")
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
        warna = {t: f"background-color:{W[k + '_latar']};color:{W[k + '_teks']}" for t, k in
                 [(P.TINDAKAN_RENDAH, "rendah"), (P.TINDAKAN_KONFIRMASI, "konfirmasi"), (P.TINDAKAN_OVERBOOKING, "overbooking")]}
        st.caption(f"{ribu(len(v))} reservasi, diurutkan dari peluang batal tertinggi.")
        st.dataframe(tampil.style.map(lambda x: warna.get(x, ""), subset=["Tindakan"]), hide_index=True, width="stretch", height=int(min(430, 40 + 35 * max(len(v), 1))),
                     # lebar kolom Baris sampai Agen 873 px, muat di layar 1.366 px; kolom sesudahnya digeser, Baris tetap terlihat
                     column_config={"Baris": st.column_config.NumberColumn(width=50, pinned=True),
                                    "Peluang batal": st.column_config.ProgressColumn("Peluang batal", min_value=0, max_value=100, format="%.0f%%", width=115),
                                    "Tindakan": st.column_config.TextColumn("Tindakan", width=178),
                                    "Tanggal datang": st.column_config.DateColumn(width=122, format="YYYY-MM-DD"),
                                    "Hotel": st.column_config.TextColumn(width=90),
                                    "Lead time": st.column_config.NumberColumn(width=84, help="Hari antara pemesanan dan kedatangan"),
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
        lengkap["status"] = np.where(status["lolos"].to_numpy(), "dihitung", "ditolak: " + status["alasan"].map(ganti_nama).to_numpy())
        lengkap["peluang_batal"] = hasil["peluang_batal"].reindex(lengkap.index).round(4)
        lengkap["tindakan"] = hasil["tindakan"].reindex(lengkap.index)
        lengkap["catatan"] = status["catatan"].map(ganti_nama).to_numpy()
        st.markdown("Hasil disimpan sebagai CSV (UTF-8, bisa dibuka di Excel). Semua kolom asli dipertahankan.")
        a, b2 = st.columns(2)
        a.download_button("Unduh hasil semua reservasi", csv_unduh(lengkap), "hasil_prediksi_reservasi.csv", "text/csv", icon=":material/download:", type="primary", width="stretch")
        perlu = lengkap[lengkap["tindakan"].isin([P.TINDAKAN_KONFIRMASI, P.TINDAKAN_OVERBOOKING])].sort_values("peluang_batal", ascending=False)
        b2.download_button(f"Unduh daftar yang ditandai ({ribu(len(perlu))})", csv_unduh(perlu), "reservasi_ditandai.csv", "text/csv", icon=":material/download:", width="stretch")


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
    pita = alt.Chart(rentang).mark_area(opacity=.2, color=W["turun"]).encode(sumbu_x, y=alt.Y("Bawah:Q", title="Jumlah reservasi batal"), y2="Atas:Q")
    garis = alt.Chart(d).mark_line(color=W["turun"], strokeWidth=2.4, point=alt.OverlayMarkDef(size=55, filled=True, color=W["turun"])).encode(
        sumbu_x, y=alt.Y("perkiraan_batal:Q"),
        tooltip=[alt.Tooltip("Tanggal:T", format="%d/%m/%Y", title="Tanggal"), alt.Tooltip("reservasi:Q", title="Reservasi di file"),
                 alt.Tooltip("perkiraan_batal:Q", format=".1f", title="Perkiraan batal"), alt.Tooltip("bawah:Q", title="Rentang bawah"), alt.Tooltip("atas:Q", title="Rentang atas")])
    lapis = pita + garis
    if ada_nyata:
        titik = alt.Chart(d.dropna(subset=["nyata"])).mark_point(shape="diamond", size=110, color=W["naik"], filled=True, opacity=.95).encode(
            sumbu_x, y="nyata:Q", tooltip=[alt.Tooltip("Tanggal:T", format="%d/%m/%Y"), alt.Tooltip("nyata:Q", title="Batal sebenarnya")])
        lapis = lapis + titik
    st.altair_chart(bingkai(lapis, 300), width="stretch")
    legenda = [f'<span><i style="background:{W['turun']};border-radius:50%"></i>perkiraan jumlah batal</span>',
               f'<span><i style="background:{W['turun']};opacity:.3"></i>rentang 90%</span>']
    if ada_nyata:
        legenda.append(f'<span><i style="background:{W['naik']};transform:rotate(45deg) scale(.85);border-radius:1px"></i>batal sebenarnya</span>')
    st.html('<div class="legenda">' + "".join(legenda) + "</div>")
    st.caption("**Cara membaca:** garis adalah jumlah reservasi yang diperkirakan batal pada tanggal itu (jumlah semua peluang), yaitu "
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
    def nilai(kunci_slider, kunci):
        # Tombol geser memakai 3 desimal. Kalau posisinya sama dengan batas bawaan, pakai batas bawaan yang persis
        # (0,30334... dan 0,62985...), supaya menggeser batas yang satu tidak ikut menggeser batas yang lain.
        v = float(st.session_state[kunci_slider])
        return BATAS_BAWAAN[kunci] if v == round(BATAS_BAWAAN[kunci], 3) else v
    st.session_state["batas_pakai"] = {"Retensi": nilai("w_ret", "Retensi"), "Overbooking": nilai("w_ov", "Overbooking")}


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
    d["Ukuran"] = d["Ukuran"].map({"Precision": "Precision: yang ditandai, berapa yang benar batal", "Recall": "Recall: pembatalan yang tertangkap"})
    warna = alt.Scale(domain=list(d["Ukuran"].unique()), range=[W["turun"], W["naik"]])
    garis = alt.Chart(d).mark_line(strokeWidth=2.6).encode(
        x=alt.X("Batas:Q", scale=alt.Scale(domain=[0.05, 0.95]),
                axis=alt.Axis(title="Batas peluang batal", values=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9], grid=False,
                              labelExpr="replace(format(datum.value, '.1f'), '.', ',')")),
        y=alt.Y("Nilai:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(title=None, format="%")),
        color=alt.Color("Ukuran:N", scale=warna, legend=alt.Legend(orient="bottom", title=None, labelLimit=420, labelFontSize=12, columns=1)),
        tooltip=[alt.Tooltip("Batas:Q", format=".2f"), alt.Tooltip("Ukuran:N"), alt.Tooltip("Nilai:Q", format=".0%")])
    ket = pd.DataFrame({"Batas": [batas], "Teks": [f"batas {desimal(batas)}"], "y": [1.0]})
    aturan = alt.Chart(ket).mark_rule(color=W["utama_tua"], strokeDash=[5, 4], strokeWidth=1.8).encode(x="Batas:Q")
    label = alt.Chart(ket).mark_text(align="left", dx=6, dy=-2, baseline="top", color=W["utama_tua"], fontWeight="bold", fontSize=12).encode(
        x="Batas:Q", y=alt.Y("y:Q", scale=alt.Scale(domain=[0, 1])), text="Teks:N")
    return bingkai(garis + aturan + label, 300)


def sub_ukuran(kunci, u):
    """Teks kecil di bawah precision dan recall: dibandingkan dengan sasaran di laporan (Subbab 1.4)."""
    prec, rec = u["precision"], u["recall"]
    if kunci == "Retensi":
        sp = "syarat ≥ 0,50 " + ("terpenuhi" if prec >= 0.50 else "belum terpenuhi")
        sr = "sasaran 0,80 tercapai" if rec >= 0.80 else "di bawah sasaran 0,80"
    else:
        sp = "sasaran 0,80 tercapai" if prec >= 0.80 else f"kurang {desimal(0.80 - prec)} dari sasaran 0,80"
        p, y = muat_uji()
        sr = f"{ribu(((p >= batas_pakai()[kunci]) & (y == 1)).sum())} dari {ribu((y == 1).sum())} pembatalan"
    return sp, sr


def kartu_batas(nama, kunci, judul, sasaran, penjelasan, kunci_slider, awal):
    b = batas_pakai()
    with st.container(border=True, key=f"kartu_batas_{kunci_slider}"):
        a, c = st.columns([1.1, 1], gap="large")
        with a:
            st.html(f'<div class="kartu-judul"><span class="nama">{judul}</span></div>')
            st.markdown(penjelasan)
            st.select_slider("Batas peluang batal", options=OPSI_BATAS, value=round(awal, 3), format_func=desimal, key=kunci_slider,
                             on_change=simpan_batas,
                             help="Reservasi dengan peluang batal di atas atau sama dengan angka ini ditandai.")
            st.caption(f"Bawaan {desimal(BATAS_BAWAAN[kunci])}. {sasaran}")
            st.button("Kembali ke batas bawaan", on_click=kembali_bawaan, icon=":material/restart_alt:", disabled=not batas_diatur(),
                      key=f"kembali_{kunci_slider}")
        u = ukuran_di_uji(b[kunci])
        with c:
            st.html(f'<div class="kartu-judul"><span class="nama">Hasil pada data uji</span><span class="kecil">{ribu(len(muat_uji()[0]))} reservasi</span></div>')
            sp, sr = sub_ukuran(kunci, u)
            st.html('<div class="angka-grid kecil">' + "".join([
                kartu_angka("Ditandai", persen(u["ditandai"], 0), f"{ribu(u['jumlah'])} reservasi",
                            penjelasan="Bagian data uji yang ditandai pada batas ini."),
                kartu_angka("Precision", desimal(u["precision"]) if u["jumlah"] else "-", sp if u["jumlah"] else "",
                            penjelasan="Dari reservasi yang ditandai, berapa bagian yang memang batal."),
                kartu_angka("Recall", desimal(u["recall"]), sr,
                            penjelasan="Dari semua reservasi yang batal, berapa bagian yang berhasil ditandai."),
            ]) + "</div>")
            if u["jumlah"]:
                st.caption(f"Dari 100 reservasi yang ditandai, sekitar **{koma(u['precision'] * 100, 0)}** memang batal dan sisanya tetap datang. "
                           f"Dari 100 pembatalan, sekitar **{koma(u['recall'] * 100, 0)}** berhasil tertangkap.")
    with st.container(border=True, key=f"kartu_grafik_{kunci_slider}"):
        st.html('<div class="kartu-judul"><span class="nama">Precision dan recall di setiap batas</span></div>')
        st.altair_chart(grafik_batas(b[kunci], nama), width="stretch")
        st.caption("Batas yang Anda atur berlaku di halaman Cek satu reservasi dan Cek banyak reservasi selama sesi ini.")


def halaman_tiga():
    kepala("Atur batas", "Geser batas, lihat akibatnya",
           "Batas menentukan kapan reservasi ditandai. Batas rendah menangkap lebih banyak pembatalan tetapi lebih sering salah tandai. "
           "Batas tinggi lebih tepat, tetapi lebih banyak pembatalan terlewat.")
    st.info(f"Dihitung dari {ribu(len(muat_uji()[0]))} reservasi data uji (2015 sampai 2017). Pada periode yang berbeda hasilnya bisa lebih rendah "
            "(lihat halaman Tentang model), jadi batas sebaiknya dicek ulang dengan data terbaru.", icon=":material/info:")
    b = batas_pakai()
    tr, to = st.tabs(["Retensi", "Overbooking"])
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
        st.warning("Batas overbooking sebaiknya tidak lebih rendah dari batas retensi.")


# ---------------------------------------------------------------------------
# HALAMAN 4 - Tentang model
# ---------------------------------------------------------------------------
def halaman_empat():
    k, dt = INFO["kinerja"], INFO["data"]
    kepala("Tentang model", "Cara kerja model dan batas keandalannya")
    st.markdown(
        f"Model memperkirakan **peluang sebuah reservasi dibatalkan sebelum tamu tiba** dari 23 ciri pemesanan, misalnya lead time, segmen pasar, "
        f"negara, agen, dan deposit. Model dilatih pada {koma(dt['n_latih'], 0)} reservasi City Hotel dan Resort Hotel di Portugal "
        f"(kedatangan {dt['awal'][:4]} sampai {dt['akhir'][:4]}), lalu diuji pada {koma(dt['n_uji'], 0)} reservasi lain yang tidak dipakai saat pelatihan. "
        f"Algoritmanya LightGBM, yaitu kumpulan pohon keputusan.")

    st.markdown("#### Seberapa baik hasilnya")
    r, o, m = k["retensi"], k["overbooking"], k["mae_tanggal"]
    kartu = [
        kartu_angka("ROC-AUC", desimal(k["auc"], 4), f"interval 95%: {desimal(k['auc_ci'][0])}–{desimal(k['auc_ci'][1])}",
                    "Sasaran ≥ 0,85 " + ("tercapai" if k["auc"] >= 0.85 else "belum tercapai"), k["auc"] >= 0.85,
                    "1,0 berarti sempurna, 0,5 sama dengan menebak."),
        kartu_angka("Retensi: recall", desimal(r["recall"]), f"precision {desimal(r['precision'])}",
                    "Sasaran 0,80 " + ("tercapai" if r["recall"] >= 0.80 and r["precision"] >= 0.50 else "belum tercapai"),
                    r["recall"] >= 0.80 and r["precision"] >= 0.50,
                    "Recall: dari semua pembatalan, yang berhasil ditandai. Sasaran: recall minimal 0,80 dengan precision minimal 0,50."),
        kartu_angka("Overbooking: precision", desimal(o["precision"]), f"recall {desimal(o['recall'])}",
                    "Sasaran 0,80 tercapai" if o["precision"] >= 0.80 else f"Kurang {desimal(0.80 - o['precision'])} dari sasaran 0,80",
                    o["precision"] >= 0.80,
                    "Precision: dari reservasi yang ditandai, yang memang batal. Selisih dengan sasaran masih di dalam ketidakpastian pengukuran."),
        kartu_angka("Galat per tanggal (MAE)", koma(m["model"], 3), f"rata-rata historis {koma(m['sederhana'], 3)}",
                    f"Galat {persen(1 - m['model'] / m['sederhana'], 1)} lebih kecil", m["model"] < m["sederhana"],
                    "Rata-rata selisih jumlah batal yang diperkirakan dan yang terjadi per tanggal dan hotel. Pembandingnya memakai rata-rata "
                    "tingkat batal historis tiap hotel."),
    ]
    st.html('<div class="angka-grid">' + "".join(kartu) + "</div>")
    st.caption("Semua angka dari data uji. Pada periode yang berbeda hasilnya lebih rendah, lihat poin 1 di bawah.")

    st.markdown("#### Dua batas keputusan")
    baris = "".join(
        f'<tr><td><b>{nama}</b> · {arti}</td><td>{oleh}</td><td class="kanan">{desimal(x["batas"])}</td><td class="kanan">{persen(x["ditandai"], 1)}</td>'
        f'<td class="kanan">{desimal(x["precision"])}</td><td class="kanan">{desimal(x["recall"])}</td></tr>'
        for nama, arti, oleh, x in [("Retensi", "hubungi untuk konfirmasi", "Staf reservasi", r),
                                    ("Overbooking", "kandidat kamar kosong", "Revenue manager", o)])
    st.html('<div class="tabel-bungkus"><table class="tabel"><thead><tr><th>Keputusan</th><th>Dipakai oleh</th><th class="kanan">Batas</th>'
            '<th class="kanan">Ditandai</th><th class="kanan">Precision</th><th class="kanan">Recall</th></tr></thead>'
            f'<tbody>{baris}</tbody></table></div>')
    st.caption(f"Pada overbooking, {koma(o['salah_tandai'], 0)} reservasi ditandai batal padahal datang, yaitu risiko tamu tidak kebagian kamar. "
               f"Pada retensi, {koma(r['terlewat'], 0)} pembatalan tidak tertandai.")

    st.markdown("#### Kolom yang paling memengaruhi")
    imp = pd.DataFrame({"Kolom": [NAMA[x] for x in k["kolom_berpengaruh"]], "Pengaruh": list(k["kolom_berpengaruh"].values())})
    grafik = alt.Chart(imp).mark_bar(color=W["utama"], cornerRadiusEnd=4, size=16).encode(
        y=alt.Y("Kolom:N", sort=None, axis=alt.Axis(title=None, labelLimit=300, labelFontSize=13, ticks=False, domain=False)),
        x=alt.X("Pengaruh:Q", axis=alt.Axis(title="Rata-rata pengaruh pada skor model (SHAP)", grid=False,
                                            values=[round(i * 0.2, 1) for i in range(int(imp["Pengaruh"].max() / 0.2) + 2)],
                                            labelExpr="replace(format(datum.value, '.1f'), '.', ',')")),
        tooltip=["Kolom:N", alt.Tooltip("Pengaruh:Q", format=".2f")])
    grafik = bingkai(grafik, 330)
    with st.container(border=True, key="kartu_shap"):
        st.altair_chart(grafik, width="stretch")
    st.caption("Negara, agen, dan segmen pasar saling berkaitan, jadi pengaruhnya tidak bisa dipisahkan dengan tegas. "
               "Grafik ini menunjukkan cara model bekerja, bukan penyebab tamu membatalkan.")

    st.markdown("#### Yang perlu diwaspadai")
    w, tl = k["uji_waktu"], k["titik_lemah"]
    poin = [
        ("Hasil turun di periode yang berbeda",
         f"Model yang dilatih dengan data sampai 2016 dan diuji pada 2017 mencapai ROC-AUC {desimal(w['auc'], 4)} (di bawah sasaran 0,85). "
         f"Dengan batas yang sama, recall retensi turun menjadi {desimal(w['retensi_recall'])} dan precision overbooking menjadi "
         f"{desimal(w['overbooking_precision'])}, karena tingkat batal 2017 lebih tinggi ({persen(w['tingkat_batal'], 1)}) daripada yang diperkirakan model "
         f"(rata-rata prediksi {persen(w['rata_prediksi'], 1)}). <b>Batas perlu dicek ulang dengan data terbaru secara berkala.</b>"),
        ("Ada kelompok yang sulit ditebak",
         f"Reservasi dengan lead time 0 sampai 7 hari: hanya {persen(tl['lead_0_7']['recall_retensi'], 0)} pembatalannya tertangkap "
         f"(AUC {desimal(tl['lead_0_7']['auc'])}). Segmen Direct (AUC {desimal(tl['direct']['auc'])}) dan Corporate (AUC {desimal(tl['corporate']['auc'])}) "
         "juga lebih sulit."),
        ("Dua kolom bisa belum terisi saat pemesanan",
         "Perubahan pemesanan dan permintaan khusus bisa baru terisi mendekati tanggal menginap. Tanpa keduanya, ROC-AUC turun ke sekitar 0,864. "
         "Isi dengan nilai terkini."),
        ("Pengaruh negara perlu dibaca hati-hati",
         "Kewarganegaraan tamu sering baru dikoreksi saat check-in. Pada tamu no-show, yang tidak pernah check-in, porsi Portugal 60,0%, jauh di atas "
         "tamu yang datang (27,9%). Jadi sebagian pengaruh Portugal mungkin berasal dari cara pencatatan, bukan dari perilaku tamu. Tanpa kolom negara, "
         "ROC-AUC turun ke 0,834. Contohnya, reservasi \"Risiko rendah\" naik dari 11% ke 21% hanya karena negaranya diganti dari Austria ke Portugal."),
        ("Data terbatas",
         "Hanya dua hotel di Portugal tahun 2015 sampai 2017. Pola hotel lain atau periode setelahnya bisa berbeda."),
        ("Keputusan tetap di tangan manusia",
         "Data kapasitas kamar, harga, dan biaya memindahkan tamu tidak tersedia, jadi model hanya memberi peluang batal tiap reservasi. "
         "Jumlah kamar yang aman untuk overbooking tetap diputuskan revenue manager, dan konfirmasi ke tamu tetap dilakukan staf reservasi."),
    ]
    st.html('<div class="waspada-grid">' + "".join(
        f'<div class="waspada"><div class="nama"><span>{i:02d}</span>{judul}</div><p>{isi}</p></div>' for i, (judul, isi) in enumerate(poin, 1)) + "</div>")
    with st.expander("Rincian teknis"):
        v = INFO["versi_library"]
        st.markdown(
            f"- **Model:** {INFO['model']} dengan parameter {', '.join(f'{a}={b}' for a, b in INFO['parameter'].items())}\n"
            f"- **Kolom masuk:** {len(P.KAT)} kategori dan {len(P.ANGKA)} angka (278 kolom setelah *one-hot encoding*), tanpa bulan kedatangan\n"
            f"- **Versi library:** scikit-learn {v['scikit-learn']}, LightGBM {v['lightgbm']}, pandas {v['pandas']}, numpy {v['numpy']}\n"
            f"- **Aturan pembersihan input** sama dengan notebook (bagian 3.1): total tamu atau total malam 0 ditolak, agen dan perusahaan kosong menjadi 'Tanpa', "
            f"negara kosong menjadi 'Unknown'. Kategori yang tidak dikenal dihitung sebagai kategori jarang dan diberi catatan.\n"
            f"- **Data tidak disimpan:** file yang diunggah hanya diproses selama sesi dan tidak ditulis ke mana pun.")


# ---------------------------------------------------------------------------
# Pembantu: CSV dari Excel berpengaturan Indonesia (dipakai baca_csv di halaman 2)
# ---------------------------------------------------------------------------
def format_excel_indonesia(df, isi):
    """Excel berpengaturan Indonesia menyimpan CSV dengan titik koma, desimal koma (130,5), dan tanggal
    hari/bulan/tahun (01/05/2017). Untuk file seperti itu, keduanya diubah ke bentuk yang dikenal persiapan.py:
    130.5 dan 2017-05-01. File berpemisah koma tidak diubah."""
    baris_judul = isi.split(b"\n", 1)[0]
    if baris_judul.count(b";") <= baris_judul.count(b","):
        return df
    df = df.copy()
    for k in df.columns:
        if pd.api.types.is_numeric_dtype(df[k]):
            continue
        teks = df[k].astype("string").str.strip()
        if str(k).strip().lower() == "tanggal_datang":
            tgl = pd.to_datetime(teks.str.replace(r"[.-]", "/", regex=True), format="%d/%m/%Y", errors="coerce")
            df[k] = df[k].astype(object).where(tgl.isna(), tgl.dt.strftime("%Y-%m-%d"))
        else:
            koma = teks.str.fullmatch(r"-?\d+,\d+").fillna(False).astype(bool)
            df[k] = df[k].astype(object).where(~koma, teks.str.replace(",", ".", regex=False))
    return df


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
nav = st.navigation(halaman, position="hidden")
with st.sidebar:
    st.html(f'<div class="merek"><div class="logo">{LOGO}</div><div><p class="nama">Prediksi Pembatalan</p>'
            '<p class="sub">City Hotel &amp; Resort Hotel</p></div></div>')
    for pg in halaman:
        with st.container(key="nav_aktif" if pg.title == nav.title else f"nav_{pg.url_path}"):
            st.page_link(pg, width="stretch")
    b_ = batas_pakai()
    st.html(f"""<div class="status-sisi"><div class="judul">Batas aktif</div>
      <div class="baris"><span>Retensi</span><b>{desimal(b_['Retensi'])}</b></div>
      <div class="baris"><span>Overbooking</span><b>{desimal(b_['Overbooking'])}</b></div>
      <div class="ket">{'Diatur oleh Anda' if batas_diatur() else 'Batas bawaan model'}</div></div>
      <p class="kredit">Prototype Kelompok 6 · AM552 Data Science of IS, UKSW</p>""")
nav.run()
