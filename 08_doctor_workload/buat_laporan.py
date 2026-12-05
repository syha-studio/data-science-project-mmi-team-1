"""Laporan HTML beban dokter. Hanya membaca hasil/. Tidak melatih ulang."""

from __future__ import annotations

import base64
import html
from io import BytesIO
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

FOLDER = Path(__file__).resolve().parent
HASIL = FOLDER / "hasil"
KELUAR = FOLDER / "laporan.html"
NAMA_MODEL = {
    "XGBoost": "Sistem prediksi otomatis",
    "Naive praktik lalu": "Jumlah pasien pada hari praktik sebelumnya",
    "Naive minggu lalu": "Jumlah pasien pada hari yang sama minggu lalu",
}
BULAN = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]


def angka(nilai: float, desimal: int = 1) -> str:
    teks = f"{nilai:,.{desimal}f}"
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def tanggal(nilai: pd.Timestamp) -> str:
    return f"{nilai.day} {BULAN[nilai.month - 1]} {nilai.year}"


def gambar(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def tabel(baris: list[list[str]], judul: list[str]) -> str:
    kepala = "".join(f"<th>{html.escape(k)}</th>" for k in judul)
    tubuh = []
    for baris_satu in baris:
        sel = "".join(f"<td>{html.escape(s)}</td>" for s in baris_satu)
        tubuh.append(f"<tr>{sel}</tr>")
    return f"<table><thead><tr>{kepala}</tr></thead><tbody>{''.join(tubuh)}</tbody></table>"


def main() -> None:
    kunjungan = pd.read_csv(HASIL / "08_visits_clean.csv", parse_dates=["TANGGAL"])
    uji = pd.read_csv(HASIL / "08_uji_luar.csv").iloc[0]
    kons = pd.read_csv(HASIL / "08_konsentrasi_uji.csv").sort_values("pangsa_uji", ascending=False)
    awal = tanggal(kunjungan["TANGGAL"].min())
    akhir = tanggal(kunjungan["TANGGAL"].max())

    plt.rcParams["font.size"] = 11
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(kons["FS_NM_LAYANAN"], kons["pangsa_uji"], color="#5b7c99")
    ax.axvline(0.60, color="#a33b3b", linestyle="--", label="60%")
    ax.set_xlabel("Pangsa dokter tersibuk masa latih")
    ax.set_title("September–Desember 2019")
    ax.legend()
    fig.tight_layout()
    gambar_pangsa = gambar(fig)

    baris = []
    for _, r in kons.iterrows():
        baris.append([
            str(r["FS_NM_LAYANAN"]).title(),
            str(r["INISIAL_DOKTER"]),
            f"{angka(r['pangsa_latih'] * 100, 0)}%",
            f"{angka(r['pangsa_uji'] * 100, 0)}%",
            f"{angka(r['pangsa_uji_ci_bawah'] * 100, 0)}–{angka(r['pangsa_uji_ci_atas'] * 100, 0)}%",
            "Masih di atas 60%" if bool(r["masih_di_atas_60"]) else "Tidak",
        ])
    tinggi = kons.loc[kons["masih_di_atas_60"].astype(bool), "FS_NM_LAYANAN"].tolist()
    kalimat_tinggi = (
        "Pada masa uji, pangsa dokter tersibuk masa latih masih di atas 60% di: "
        + ", ".join(str(nama).title() for nama in tinggi)
        + "."
        if tinggi
        else "Pada masa uji, tidak ada dari enam poli yang masih di atas 60% untuk dokter tersibuk masa latih."
    )
    presisi = uji["presisi_p90"]
    teks_presisi = "tidak ada hari yang ditandai" if pd.isna(presisi) else f"{angka(presisi * 100, 0)}%"

    dokumen = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Beban dokter dan ketergantungan poli</title>
<style>
  body {{ font-family: Georgia, "Times New Roman", serif; max-width: 980px; margin: 2rem auto; padding: 0 1.2rem 3rem; color: #1c1c1c; line-height: 1.5; }}
  h1 {{ font-size: 1.65rem; margin-bottom: 0.3rem; }}
  h2 {{ font-size: 1.15rem; margin-top: 2rem; border-bottom: 1px solid #ddd; padding-bottom: 0.25rem; }}
  p, li {{ font-size: 1.02rem; }}
  .meta {{ color: #444; }}
  img {{ width: 100%; height: auto; margin: 0.6rem 0 1rem; }}
  table {{ border-collapse: collapse; width: 100%; font-family: Calibri, sans-serif; font-size: 0.95rem; }}
  th, td {{ border-bottom: 1px solid #ddd; text-align: left; padding: 0.45rem 0.5rem; vertical-align: top; }}
  th {{ background: #f4f6f8; }}
  .catatan {{ background: #f7f5f0; padding: 0.8rem 1rem; }}
</style>
</head>
<body>
<h1>Beban dokter dan ketergantungan poli</h1>
<p class="meta">Catatan registrasi rawat jalan {awal} – {akhir}. Metode dikunci pada Mei–Agustus 2019 dan diuji sekali pada September–Desember 2019.</p>

<h2>1. Tujuan</h2>
<ul>
  <li>Melihat poli mana yang masih bertumpu pada satu dokter, dan seberapa jauh jumlah pasien pada hari praktik meleset dari pola dokter itu.</li>
  <li>Enam poli sudah ditetapkan: Syaraf, Anak, Gigi dan Mulut, Dalam, Paru, serta Jantung. Unit gawat darurat tidak masuk karena jaga shiftnya berbeda.</li>
  <li>Tidak ada jadwal jaga di data. Hari tanpa kunjungan tidak bisa dibedakan dari hari dokter memang tidak praktik, jadi laporan ini tidak membuat prakiraan minggu depan.</li>
</ul>

<h2>2. Cara membaca hasil</h2>
<ul>
  <li><strong>{angka(len(kunjungan), 0)} kunjungan</strong> tidak batal. Nama pasien dan nama lengkap dokter tidak ditampilkan. Dokter dikenali dari inisial.</li>
  <li>Dokter tersibuk tiap poli dikunci dari kunjungan sampai April 2019. Peringkat tidak dihitung ulang pada September–Desember.</li>
  <li>Metode prakiraan dipilih dari selisih rata-rata terkecil pada hari praktik Mei–Agustus. Presisi hari beban tinggi hanya dilaporkan, tidak dipakai untuk mengganti metode.</li>
</ul>

<h2>3. Apakah ketergantungan satu dokter masih ada?</h2>
<p>{kalimat_tinggi} Rentang di tabel adalah interval Wilson 95% pada pangsa masa uji.</p>
<img alt="Pangsa dokter tersibuk pada masa uji" src="data:image/png;base64,{gambar_pangsa}">
{tabel(baris, ["Poli", "Inisial dokter tersibuk masa latih", "Pangsa sampai April 2019", "Pangsa September–Desember", "Rentang pangsa uji", "Status"])}

<h2>4. Prakiraan jumlah pasien pada hari praktik</h2>
<ul>
  <li>Metode yang dikunci: <strong>{html.escape(NAMA_MODEL.get(str(uji['model_terkunci']), str(uji['model_terkunci'])))}</strong>.</li>
  <li>Pada {angka(uji['n_hari'], 0)} hari praktik di masa uji, rata-rata meleset <strong>{angka(uji['MAE'])} pasien</strong> (rentang {angka(uji['MAE_ci_bawah'])}–{angka(uji['MAE_ci_atas'])}).</li>
  <li>Dari hari yang ditandai berada pada atau di atas garis beban tinggi masa latih, yang benar-benar tinggi adalah {teks_presisi}. Garis itu adalah persentil 90 hari praktik dokter tersebut sampai April 2019.</li>
</ul>
<p class="catatan">Metode tetap dikunci meskipun {'kalah dari pembanding pada masa uji' if not bool(uji['masih_terbaik']) else 'pada masa uji selisihnya masih yang terkecil'}.</p>

<h2>5. Keputusan untuk manajemen</h2>
<ul>
  <li>Poli yang statusnya masih di atas 60% perlu dokter cadangan atau redistribusi slot. Angka ini menggambarkan ketergantungan, bukan mutu klinis.</li>
  <li>Pakai metode terkunci hanya untuk memperkirakan ramainya hari praktik yang memang terjadwal. Jangan membaca angka nol sebagai dokter absen.</li>
</ul>
</body>
</html>
"""
    KELUAR.write_text(dokumen, encoding="utf-8")
    print(KELUAR)


if __name__ == "__main__":
    main()
