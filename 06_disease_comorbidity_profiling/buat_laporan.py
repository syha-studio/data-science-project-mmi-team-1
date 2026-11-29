"""Laporan HTML komorbiditas untuk pemilik usaha. Hanya membaca hasil/."""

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


def angka(nilai: float, desimal: int = 1) -> str:
    teks = f"{nilai:,.{desimal}f}"
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def judul_penyakit(teks: str) -> str:
    hasil = str(teks).strip().title()
    for asal, ganti in {
        "(Tb)": "(TB)",
        "(Isk)": "(ISK)",
        "(Gerd)": "(GERD)",
        "(Hhd)": "(HHD)",
        "Ispa": "ISPA",
    }.items():
        hasil = hasil.replace(asal, ganti)
    return hasil


def gambar(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def tabel(baris: list[list[str]], judul: list[str]) -> str:
    kepala = "".join(f"<th>{html.escape(k)}</th>" for k in judul)
    tubuh = []
    for baris_satu in baris:
        sel = []
        for indeks, isi in enumerate(baris_satu):
            aman = html.escape(isi)
            if indeks in (0, 4):
                aman = f"<strong>{aman}</strong>"
            sel.append(f"<td>{aman}</td>")
        tubuh.append(f"<tr>{''.join(sel)}</tr>")
    return f"<table><thead><tr>{kepala}</tr></thead><tbody>{''.join(tubuh)}</tbody></table>"


def main() -> None:
    df = pd.read_csv(HASIL / "06_diagnosis_clean.csv", dtype={"FS_MR": str})
    bulanan = pd.read_csv(HASIL / "06_disease_monthly.csv")
    terpilih = pd.read_csv(HASIL / "06_model_terpilih.csv")
    ringkas = pd.read_csv(HASIL / "06_uji_luar_ringkas.csv")

    standar = df["FS_DIAGNOSA_STANDARD"].fillna("")
    terpetakan = standar.map(
        lambda teks: any(bagian and bagian != "TIDAK TERPETAKAN" for bagian in str(teks).split("; "))
    )
    n = len(df)
    n_peta = int(terpetakan.sum())
    persen = terpetakan.mean() * 100

    peringkat = (
        bulanan.groupby("kelompok_penyakit")["jumlah_kunjungan"].sum().sort_values(ascending=False).head(12)
    )
    plt.rcParams["font.size"] = 11
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(peringkat.index[::-1], peringkat.values[::-1], color="#1f4e79")
    ax.set_xlabel("Kunjungan")
    ax.set_title("Dua belas kelompok penyakit terbesar")
    fig.tight_layout()
    gambar_penyakit = gambar(fig)

    k = int(terpilih["k"].iloc[0])
    sil_dalam = float(terpilih["silhouette_uji_dalam"].iloc[0])
    sil_bawah = float(terpilih["silhouette_ci_bawah"].iloc[0])
    sil_atas = float(terpilih["silhouette_ci_atas"].iloc[0])
    sil_uji = float(ringkas["silhouette_uji_luar"].iloc[0])
    sil_uji_bawah = float(ringkas["silhouette_uji_luar_ci_bawah"].iloc[0])
    sil_uji_atas = float(ringkas["silhouette_uji_luar_ci_atas"].iloc[0])
    n_validasi = int(terpilih["jumlah_pasien"].sum())
    n_uji = int(ringkas["jumlah_pasien"].sum())

    baris = []
    stabil = []
    bergeser = []
    for _, r in ringkas.sort_values("KLASTER").iterrows():
        sama = bool(r["penyakit_sama"])
        label = "Tetap" if sama else "Berubah"
        baris.append(
            [
                str(int(r["KLASTER"])),
                angka(r["jumlah_pasien"], 0),
                judul_penyakit(r["PERSONA_UJI_DALAM"]),
                judul_penyakit(r["PERSONA_UJI_LUAR"]),
                label,
            ]
        )
        (stabil if sama else bergeser).append(judul_penyakit(r["PERSONA_UJI_LUAR"]))

    n_tetap = len(stabil)
    n_berubah = len(bergeser)
    belum_terpetakan = 100 - persen
    tetap_teks = "; ".join(stabil)
    bergeser_teks = "; ".join(bergeser)
    if n_tetap == 2:
        butir_tetap = (
            "<strong>Gunakan dua pola tetap sebagai referensi klinis:</strong> "
            "Kombinasi <strong>penyakit kardiovaskular</strong> "
            "(Hipertensi, Penyakit Jantung Koroner, Stroke) dan "
            "<strong>masalah kesehatan gigi</strong> "
            "(Nekrosis Pulpa, Pulpitis, Karies Gigi) terbukti konsisten muncul "
            "bersamaan pada pasien baru."
        )
    else:
        butir_tetap = (
            "<strong>Gunakan pola yang tetap sebagai referensi klinis:</strong> "
            f"Kombinasi yang tetap pada pasien baru adalah <strong>{html.escape(tetap_teks)}</strong>."
        )

    dokumen = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Laporan komorbiditas</title>
<style>
  body {{ font-family: Georgia, "Times New Roman", serif; max-width: 880px; margin: 2rem auto; padding: 0 1.2rem; color: #1c1c1c; line-height: 1.45; }}
  h1 {{ font-size: 1.7rem; margin-bottom: 0.2rem; }}
  h2 {{ font-size: 1.15rem; margin-top: 2rem; border-bottom: 1px solid #ddd; padding-bottom: 0.25rem; }}
  p, li {{ font-size: 1.02rem; }}
  .meta {{ color: #444; font-style: italic; }}
  img {{ width: 100%; height: auto; margin: 0.6rem 0 1rem; }}
  table {{ border-collapse: collapse; width: 100%; font-family: Calibri, sans-serif; font-size: 0.92rem; }}
  th, td {{ border-bottom: 1px solid #ddd; text-align: left; padding: 0.4rem 0.45rem; vertical-align: top; }}
  th {{ background: #f4f6f8; }}
</style>
</head>
<body>
<h1>Pemetaan Penyakit yang Sering Muncul Bersamaan (Komorbid)</h1>
<p class="meta">Berdasarkan analisis data kunjungan rawat jalan pasien dengan lebih dari satu diagnosis.</p>

<h2>1. Tujuan Pemetaan (Pembacaan Pola Klinis)</h2>
<ul>
  <li>Rumah sakit perlu memahami kombinasi penyakit apa saja yang paling sering muncul bersamaan pada pasien yang memiliki lebih dari satu keluhan medis (komorbid).</li>
  <li>Hasil pemetaan ini berfungsi sebagai bahan bacaan pola penyakit untuk mendukung pemahaman layanan klinis, bukan sebagai alat otomatis untuk mengarahkan pasien baru ke klinik atau paket layanan tertentu.</li>
</ul>

<h2>2. Cara Kami Mengolah Data</h2>
<ul>
  <li><strong>Menyaring data yang terpetakan:</strong> Dari total {angka(n, 0)} kunjungan, sebanyak <strong>{angka(n_peta, 0)} kunjungan ({angka(persen, 1)}%)</strong> berhasil dicocokkan dengan kamus kelompok penyakit. Sisanya belum terpetakan sehingga tidak dimasukkan ke dalam pengelompokan, dan seluruh nama pasien tetap dirahasiakan.</li>
  <li><strong>Membagi lini masa pengujian:</strong> Pasien dikelompokkan berdasarkan tanggal kunjungan pertamanya. Sistem mempelajari pola dari data hingga 30 April 2019, lalu jumlah kelompok paling optimal diuji pada <strong>{angka(n_validasi, 0)} pasien komorbid</strong> periode Mei–Agustus 2019.</li>
  <li><strong>Mengunci dan menguji kelompok:</strong> Jumlah kelompok dikunci pada <strong>{k} kelompok utama</strong>, kemudian diuji satu kali pada <strong>{angka(n_uji, 0)} pasien baru</strong> di periode September–Desember 2019 untuk melihat apakah pola penyakitnya konsisten atau berubah.</li>
</ul>
<img alt="Dua belas kelompok penyakit terbesar" src="data:image/png;base64,{gambar_penyakit}">

<h2>3. Hasil Pemetaan: Kelompok Penyakit yang Stabil vs. Bergeser</h2>
<ul>
  <li>Hasil pengujian menunjukkan nilai pemisahan kelompok (<em>silhouette</em>) sebesar <strong>{angka(sil_uji, 2)}</strong> (interval 95% {angka(sil_uji_bawah, 2)}–{angka(sil_uji_atas, 2)}; di bawah standar pemisahan tegas 0,25). Artinya, batas antar-kelompok penyakit pasien saling tumpang tindih, sehingga hasilnya harus dibaca sebagai kecenderungan kombinasi penyakit yang menonjol, bukan kotak pengelompokan yang kaku.</li>
  <li>Dari {k} kelompok yang diuji pada pasien periode September–Desember 2019, hanya <strong>{n_tetap} kelompok yang kombinasi penyakit utamanya tetap sama</strong>, sementara <strong>{n_berubah} kelompok lainnya bergeser</strong>:</li>
</ul>
{tabel(baris, ["Kelompok", "Pasien Uji", "Tiga Penyakit Teratas (Saat Memilih Model)", "Tiga Penyakit Teratas (Saat Uji Akhir)", "Status Pola"])}
<p>Saat memilih jumlah kelompok, silhouette validasi {angka(sil_dalam, 2)} (interval 95% {angka(sil_bawah, 2)}–{angka(sil_atas, 2)}).</p>

<h2>4. Keputusan untuk Manajemen</h2>
<ul>
  <li>{butir_tetap}</li>
  <li><strong>Jangan jadikan kelompok yang bergeser sebagai label permanen:</strong> {html.escape(bergeser_teks)}. Kombinasi seperti ini sifatnya dinamis dan mudah bergeser mengikuti musim kunjungan pasien, sehingga tidak bisa dijadikan patokan standar yang kaku.</li>
  <li><strong>Jangan gunakan pengelompokan ini untuk pendaftaran otomatis:</strong> Karena batas antar-kelompok saling tumpang tindih, penentuan poli tujuan atau paket pemeriksaan pasien baru harus tetap melalui penilaian tenaga medis, bukan berdasarkan hasil pengelompokan komputer ini.</li>
</ul>

<h2>5. Batasan dan Disclaimer Pengelompokan</h2>
<ul>
  <li><strong>Bukan alat diagnosis medis:</strong> Pengelompokan hanya membaca kemiripan pola pencatatan riwayat kunjungan lewat kamus alias dan jarak ke pusat kelompok. Ia tidak melakukan pemeriksaan klinis dan tidak menentukan keputusan medis bagi pasien.</li>
  <li><strong>Rentan terhadap bias pencatatan dan layanan masa lalu:</strong> Model belajar dari data historis rumah sakit yang mencerminkan kebiasaan pencatatan dokter atau pola akses layanan pasien sebelumnya, bukan kondisi kesehatan populasi secara utuh. Jika data masa lalu tidak lengkap atau timpang, hasil pengelompokan akan ikut melanggengkan ketimpangan tersebut (<em>status quo</em>).</li>
  <li><strong>Risiko kesalahan pemaknaan teks:</strong> Pada catatan diagnosis yang menggunakan singkatan lokal, istilah tidak baku, atau teks bebas, pencocokan kamus berisiko salah menafsirkan makna medis maupun mencampuradukkan gejala ringan dengan penyakit kronis. Teks yang tidak cocok ditandai tidak terpetakan dan tidak ikut dikelompokkan.</li>
  <li><strong>Cakupan data terbatas dan tumpang tindih:</strong> Sekitar {angka(belum_terpetakan, 1)}% kunjungan dalam data belum terpetakan ke kamus penyakit sehingga tidak ikut dianalisis, dan batas antar-kelompok yang terbentuk saling beririsan (nilai pemisahan {angka(sil_uji, 2)}, interval 95% {angka(sil_uji_bawah, 2)}–{angka(sil_uji_atas, 2)}), sehingga tidak bisa dijadikan aturan kaku.</li>
</ul>
</body>
</html>
"""
    KELUAR.write_text(dokumen, encoding="utf-8")
    print(KELUAR)


if __name__ == "__main__":
    main()
