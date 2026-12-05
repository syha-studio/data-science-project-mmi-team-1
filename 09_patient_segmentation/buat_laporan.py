"""Laporan HTML segmentasi pasien. Hanya membaca hasil/. Tidak melatih ulang."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

FOLDER = Path(__file__).resolve().parent
HASIL = FOLDER / "hasil"
KELUAR = FOLDER / "laporan.html"
NAMA = {
    "JUMLAH_KUNJUNGAN": "Jumlah kunjungan",
    "JUMLAH_POLI": "Jumlah poli",
    "JUMLAH_DOKTER": "Jumlah dokter",
    "RASIO_UGD": "Rasio UGD",
    "RENTANG_HARI": "Rentang hari",
}
BULAN = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]


def angka(nilai: float, desimal: int = 1) -> str:
    if pd.isna(nilai):
        return "–"
    teks = f"{nilai:,.{desimal}f}"
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def tanggal(nilai: pd.Timestamp) -> str:
    return f"{nilai.day} {BULAN[nilai.month - 1]} {nilai.year}"


def tabel(baris: list[list[str]], judul: list[str]) -> str:
    kepala = "".join(f"<th>{html.escape(k)}</th>" for k in judul)
    tubuh = []
    for baris_satu in baris:
        sel = "".join(f"<td>{html.escape(s)}</td>" for s in baris_satu)
        tubuh.append(f"<tr>{sel}</tr>")
    return f"<table><thead><tr>{kepala}</tr></thead><tbody>{''.join(tubuh)}</tbody></table>"


def main() -> None:
    kunjungan = pd.read_csv(HASIL / "09_visits_clean.csv", parse_dates=["TANGGAL"])
    fitur = pd.read_csv(HASIL / "09_fitur_pasien.csv", parse_dates=["PERTAMA", "SELESAI"])
    uji = pd.read_csv(HASIL / "09_uji_luar.csv").sort_values("KLASTER")
    validasi = pd.read_csv(HASIL / "09_model_terpilih.csv")[["KLASTER", "jumlah_pasien"]].rename(
        columns={"jumlah_pasien": "jumlah_validasi"}
    )
    uji = uji.merge(validasi, on="KLASTER", how="left")
    awal = tanggal(kunjungan["TANGGAL"].min())
    akhir = tanggal(kunjungan["TANGGAL"].max())
    jumlah = fitur["POTONGAN"].value_counts()
    sil = float(uji["silhouette_uji_luar"].iloc[0])
    sil_lo = float(uji["silhouette_ci_bawah"].iloc[0])
    sil_hi = float(uji["silhouette_ci_atas"].iloc[0])
    k = int(uji["k"].iloc[0])
    longgar = pd.notna(sil) and sil < 0.25

    baris = []
    for _, r in uji.iterrows():
        baris.append([
            str(int(r["KLASTER"])),
            str(r["PERSONA"]),
            angka(r["jumlah_validasi"], 0),
            angka(r["jumlah_pasien"], 0),
            "Sama" if bool(r["top2_sama"]) else "Berubah",
            f"{angka(r['cohens_d_1'], 2)} / {angka(r['cohens_d_2'], 2)}",
            (
                f"{NAMA.get(r['fitur_1'], r['fitur_1'])}: {angka(r['selisih_1'])} "
                f"({angka(r['selisih_1_ci_bawah'])} s/d {angka(r['selisih_1_ci_atas'])})"
            ),
        ])
    stabil = uji.loc[uji["top2_sama"].astype(bool), "PERSONA"].tolist()
    kalimat_stabil = (
        "Ciri yang himpunannya tidak berubah pada pasien baru: " + "; ".join(str(x) for x in stabil) + "."
        if stabil
        else "Tidak ada persona yang dua cirinya tetap sama pada pasien baru."
    )
    catatan_longgar = (
        " Silhouette di bawah 0,25 berarti kelompok saling tumpang tindih. Baca persona sebagai ciri yang menonjol, bukan label keras."
        if longgar
        else ""
    )

    dokumen = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Segmentasi perilaku kunjungan pasien</title>
<style>
  body {{ font-family: Georgia, "Times New Roman", serif; max-width: 980px; margin: 2rem auto; padding: 0 1.2rem 3rem; color: #1c1c1c; line-height: 1.5; }}
  h1 {{ font-size: 1.65rem; margin-bottom: 0.3rem; }}
  h2 {{ font-size: 1.15rem; margin-top: 2rem; border-bottom: 1px solid #ddd; padding-bottom: 0.25rem; }}
  p, li {{ font-size: 1.02rem; }}
  .meta {{ color: #444; }}
  table {{ border-collapse: collapse; width: 100%; font-family: Calibri, sans-serif; font-size: 0.95rem; }}
  th, td {{ border-bottom: 1px solid #ddd; text-align: left; padding: 0.45rem 0.5rem; vertical-align: top; }}
  th {{ background: #f4f6f8; }}
  .catatan {{ background: #f7f5f0; padding: 0.8rem 1rem; }}
</style>
</head>
<body>
<h1>Segmentasi perilaku kunjungan pasien</h1>
<p class="meta">Catatan registrasi rawat jalan {awal} – {akhir}. Jumlah kelompok dikunci pada pasien yang pertama datang Mei–Agustus 2019, lalu ditempel sekali ke pasien baru.</p>

<h2>1. Tujuan</h2>
<ul>
  <li>Membedakan pasien sekali datang, pasien yang kembali ke sedikit poli, pasien yang berpindah poli, dan pasien yang sering lewat unit gawat darurat.</li>
  <li>Profil dihitung pada 90 hari sejak kunjungan pertama, supaya pasien baru tidak dihukum hanya karena riwayatnya lebih pendek.</li>
</ul>

<h2>2. Siapa yang masuk perhitungan</h2>
<ul>
  <li>Dari <strong>{angka(len(kunjungan), 0)} kunjungan</strong> tidak batal, yang jendelanya utuh adalah {angka(jumlah.get('latih', 0), 0)} pasien latih, {angka(jumlah.get('uji_dalam', 0), 0)} pasien untuk memilih jumlah kelompok, dan {angka(jumlah.get('uji_luar', 0), 0)} pasien uji.</li>
  <li>Pasien yang 90 harinya melewati batas potongan tidak dipakai. Nama pasien tidak ditampilkan.</li>
  <li>Kode diagnosis dan obat Prolanis tidak dipakai karena pada data ini keduanya tidak terisi secara berguna.</li>
  <li>Skala fitur dipasang hanya pada pasien latih. Pasien baru menempel ke pusat kelompok yang sudah ada. Jumlah kelompok tidak diubah setelah melihat pasien baru.</li>
</ul>

<h2>3. Hasil pada pasien baru</h2>
<p>Jumlah kelompok yang dikunci: <strong>{k}</strong>. Silhouette pada pasien uji: <strong>{angka(sil, 2)}</strong> (rentang {angka(sil_lo, 2)}–{angka(sil_hi, 2)}).{catatan_longgar}</p>
<p>{kalimat_stabil}</p>
{tabel(baris, ["Kelompok", "Ciri yang dikunci", "Pasien saat memilih k", "Pasien uji", "Dua ciri pada pasien baru", "Cohen's d", "Selisih ciri pertama terhadap pasien lain"])}
<p class="catatan">Cohen's d membandingkan pasien di dalam kelompok dengan pasien di luar kelompok pada ciri yang dikunci. Selisih disertai interval bootstrap 95%. Interval yang memuat nol berarti ciri itu belum terpisah jelas pada pasien baru.</p>

<h2>4. Keputusan untuk manajemen</h2>
<ul>
  <li>Pakai ciri yang himpunannya tetap sama sebagai bahasa operasional. Jangan menjadikan kelompok yang cirinya berubah sebagai label tetap untuk pasien yang baru pertama kali datang.</li>
  <li>Kelompok dengan rasio UGD yang menonjol adalah sinyal jalur gawat darurat, bukan diagnosis.</li>
</ul>
</body>
</html>
"""
    KELUAR.write_text(dokumen, encoding="utf-8")
    print(KELUAR)


if __name__ == "__main__":
    main()
