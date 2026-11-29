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
        sel = "".join(f"<td>{html.escape(s)}</td>" for s in baris_satu)
        tubuh.append(f"<tr>{sel}</tr>")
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

    kesimpulan = f"""
    <ul>
      <li>Kelompok dikunci di <strong>k = {k}</strong>. Silhouette uji {angka(sil_uji, 2)}
      (interval 95% {angka(sil_uji_bawah, 2)}–{angka(sil_uji_atas, 2)}).
      Di bawah 0,25 artinya kelompok saling tumpang tindih. Baca sebagai penyakit yang menonjol, bukan segmen kaku.</li>
      <li>Yang tetap pada pasien baru: <strong>{"; ".join(stabil)}</strong>.</li>
      <li>Yang bergeser, jangan dijadikan label tetap: {"; ".join(bergeser)}.</li>
      <li>Jangan menempatkan pasien baru ke klinik atau paket layanan hanya dari kelompok ini.</li>
    </ul>
    """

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
  .meta {{ color: #444; }}
  img {{ width: 100%; height: auto; margin: 0.6rem 0 1rem; }}
  table {{ border-collapse: collapse; width: 100%; font-family: Calibri, sans-serif; font-size: 0.92rem; }}
  th, td {{ border-bottom: 1px solid #ddd; text-align: left; padding: 0.4rem 0.45rem; vertical-align: top; }}
  th {{ background: #f4f6f8; }}
</style>
</head>
<body>
<h1>Penyakit yang sering muncul bersama</h1>
<p class="meta">{angka(n, 0)} kunjungan. {angka(n_peta, 0)} ({angka(persen, 1)}%) punya minimal satu kelompok di kamus. Sisanya bertuliskan tidak terpetakan dan tidak masuk klaster. Nama pasien tidak ditampilkan.</p>

<h2>Untuk apa</h2>
<p>Melihat penyakit yang menonjol bersamaan pada pasien yang sudah punya lebih dari satu kelompok. Ini bacaan pola, bukan alat untuk menaruh pasien baru ke paket layanan.</p>

<h2>Penyakit yang paling sering</h2>
<img alt="Kelompok penyakit terbesar" src="data:image/png;base64,{gambar_penyakit}">

<h2>Tujuh kelompok yang dikunci</h2>
<p>Pasien dibagi menurut tanggal kunjungan pertama. Model dilatih sampai 30 April 2019 ({angka(n_validasi, 0)} pasien komorbid di validasi Mei–Agustus dipakai memilih k). Uji September–Desember menilai pilihan itu sekali ({angka(n_uji, 0)} pasien).</p>
<p>Silhouette validasi {angka(sil_dalam, 2)} (interval 95% {angka(sil_bawah, 2)}–{angka(sil_atas, 2)}).</p>
{tabel(baris, ["Kelompok", "Pasien uji", "Penyakit menonjol saat memilih model", "Penyakit menonjol pada uji", "Tiga penyakit teratas"])}

<h2>Kesimpulan</h2>
{kesimpulan}
</body>
</html>
"""
    KELUAR.write_text(dokumen, encoding="utf-8")
    print(KELUAR)


if __name__ == "__main__":
    main()
