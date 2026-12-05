"""Laporan HTML jam sibuk. Hanya membaca hasil/. Tidak melatih ulang."""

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
    "Naive lag 168": "Jam yang sama minggu lalu",
    "Naive lag 24": "Jam yang sama kemarin",
}
BULAN = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]
HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]


def angka(nilai: float, desimal: int = 1) -> str:
    teks = f"{nilai:,.{desimal}f}"
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def nama_seri(kode: str) -> str:
    if kode == "RUMAH_SAKIT":
        return "Total rumah sakit"
    if "GAWAT" in str(kode).upper():
        return "Unit gawat darurat"
    return str(kode).title()


def nama_model(kode: str) -> str:
    return NAMA_MODEL.get(str(kode), str(kode))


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
    kunjungan = pd.read_csv(HASIL / "07_visits_clean.csv", parse_dates=["TANGGAL"])
    uji = pd.read_csv(HASIL / "07_uji_luar.csv")
    kunci = pd.read_csv(HASIL / "07_klinik_terkunci.csv").sort_values("urutan")
    depan = pd.read_csv(HASIL / "07_prakiraan_7_hari.csv", parse_dates=["stempel"])
    if depan.empty:
        raise FileNotFoundError("Jalankan 06_prakiraan_7_hari.py dulu.")

    awal = tanggal(kunjungan["TANGGAL"].min())
    akhir = tanggal(kunjungan["TANGGAL"].max())
    n = len(kunjungan)
    jam = kunjungan["JAM"].dropna().astype(int)
    sebar = jam.value_counts().sort_index()
    jam_puncak = int(sebar.idxmax())

    plt.rcParams["font.size"] = 11
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(sebar.index, sebar.values, color="#5b7c99")
    ax.set_xlabel("Jam (WIB)")
    ax.set_ylabel("Kunjungan")
    ax.set_title("Jam registrasi setelah digeser ke WIB")
    fig.tight_layout()
    gambar_jam = gambar(fig)

    uji["urutan"] = uji["seri"].map(dict(zip(kunci["seri"], kunci["urutan"])))
    uji = uji.sort_values("urutan")
    baris = []
    for _, r in uji.iterrows():
        baris.append([
            nama_seri(r["seri"]),
            nama_model(r["model_terkunci"]),
            "06–16" if r["metrik"] == "jam_06_16" else "24 jam",
            f"± {angka(r['MAE'])}",
            f"{angka(r['MAE_ci_bawah'])} – {angka(r['MAE_ci_atas'])}",
            f"{angka(r['jam_puncak_tepat'] * 100, 0)}%",
        ])

    asal = pd.Timestamp(depan["asal"].iloc[0])
    rs = depan[depan["seri"].eq("RUMAH_SAKIT")].sort_values("stempel")
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ax.plot(rs["stempel"], rs["prediksi"], color="#c47b2b", lw=1.2)
    ax.set_ylabel("Pasien per jam")
    ax.set_title(f"Prakiraan total rumah sakit, {tanggal(rs['stempel'].min())} – {tanggal(rs['stempel'].max())}")
    fig.tight_layout()
    gambar_depan = gambar(fig)

    harian = []
    for hari, grup in depan.groupby(depan["stempel"].dt.normalize()):
        rumah = grup[grup["seri"].eq("RUMAH_SAKIT")]
        puncak = int(rumah.loc[rumah["prediksi"].idxmax(), "stempel"].hour)
        harian.append([
            f"{hari.day} {BULAN[hari.month - 1]}",
            HARI[hari.day_of_week],
            angka(rumah["prediksi"].sum(), 0),
            f"{puncak:02d}.00",
        ])

    dokumen = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Prakiraan jam sibuk untuk jadwal jaga</title>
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
<h1>Prakiraan jam sibuk untuk jadwal jaga</h1>
<p class="meta">Catatan registrasi rawat jalan {awal} – {akhir}. Model dikunci pada Mei–Agustus 2019 dan diuji sekali pada September–Desember 2019.</p>

<h2>1. Tujuan perencanaan</h2>
<ul>
  <li>Bagian operasional perlu tahu berapa pasien yang datang pada tiap jam, agar loket dan ruang poli tidak menunggu sampai antrean sudah panjang.</li>
  <li>Prakiraan dibuat untuk total rumah sakit, enam klinik terbesar pada masa belajar (sampai April 2019), dan unit gawat darurat.</li>
  <li>Unit gawat darurat dinilai pada seluruh 24 jam. Klinik dan total rumah sakit dinilai pada jam layanan 06.00–16.00.</li>
</ul>

<h2>2. Cara kami mengolah data</h2>
<ul>
  <li><strong>Menyaring data valid dan menjaga privasi.</strong> Transaksi ganda dan kunjungan batal dibuang, menyisakan <strong>{angka(n, 0)} kunjungan</strong>. Nama pasien dan nama lengkap dokter tidak masuk laporan.</li>
  <li><strong>Menyesuaikan jam ke WIB.</strong> Jam di berkas diperlakukan sebagai GMT+0 lalu digeser tujuh jam. Pada seluruh catatan, jam dengan kedatangan terbanyak adalah <strong>pukul {jam_puncak:02d}.00</strong>.</li>
  <li><strong>Tidak melihat masa depan saat memilih metode.</strong> Sistem belajar sampai April 2019. Metode dengan selisih rata-rata terkecil pada Mei–Agustus dikunci, lalu dinilai sekali pada September–Desember.</li>
</ul>
<img alt="Sebaran jam registrasi" src="data:image/png;base64,{gambar_jam}">

<h2>3. Seberapa akurat pada September–Desember 2019?</h2>
<p>Angka meleset adalah rata-rata selisih absolut pada jam yang dipakai untuk memilih metode. Persen jam puncak adalah bagian hari uji yang jam tersibuk hasil prediksi sama dengan jam tersibuk yang benar-benar terjadi.</p>
{tabel(baris, ["Unit", "Metode yang dikunci", "Jam yang dinilai", "Rata-rata meleset per jam", "Rentang meleset", "Hari dengan jam puncak tepat"])}
<p class="catatan">Metode tidak diganti meskipun pada masa uji ada pembanding yang selisihnya lebih kecil. Rentang meleset adalah interval bootstrap 95%.</p>

<h2>4. Keputusan untuk manajemen</h2>
<ul>
  <li>Pakai metode pada tabel di atas untuk tiap unit. Jangan mengganti metode hanya karena satu bulan terlihat lebih cocok dengan cara lain.</li>
  <li>Siapkan loket pendaftaran sebelum pukul {jam_puncak:02d}.00. Gelombang pagi terlihat pada jam lokal, bukan pada jam mentah di berkas.</li>
  <li>Jaga unit gawat darurat dengan pola 24 jam. Kesalahan pada malam hari ikut dihitung untuk unit itu, dan tidak ikut memilih metode klinik.</li>
</ul>

<h2>5. Tujuh hari ke depan ({tanggal(depan['stempel'].min())} – {tanggal(depan['stempel'].max())})</h2>
<ul>
  <li>Dihitung dari data lengkap terakhir pada <strong>{tanggal(asal)}</strong>. Hari sesudahnya di berkas sumber belum utuh, jadi tidak dipakai sebagai riwayat.</li>
  <li>Bobot sistem prediksi tetap yang dipelajari sampai April 2019. Angka jam sebelumnya yang sudah terjadi dipakai sebagai masukan.</li>
</ul>
<img alt="Prakiraan per jam rumah sakit" src="data:image/png;base64,{gambar_depan}">
{tabel(harian, ["Tanggal", "Hari", "Perkiraan pasien rumah sakit", "Jam tersibuk perkiraan"])}
</body>
</html>
"""
    KELUAR.write_text(dokumen, encoding="utf-8")
    print(KELUAR)


if __name__ == "__main__":
    main()
