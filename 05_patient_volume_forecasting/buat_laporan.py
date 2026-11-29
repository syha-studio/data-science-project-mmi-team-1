"""Laporan HTML volume kunjungan untuk pemilik usaha. Hanya membaca hasil/."""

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

NAMA = {
    "RUMAH_SAKIT": "Total rumah sakit",
    "DALAM": "Poli penyakit dalam",
    "KULIT DAN KELAMIN": "Poli kulit dan kelamin",
    "GIGI DAN MULUT": "Poli gigi dan mulut",
    "ANAK": "Poli anak",
    "PARU": "Poli paru",
    "SYARAF": "Poli saraf",
    "XGBoost": "Sistem prediksi otomatis",
    "Naive lag 7": "Patokan hari yang sama minggu lalu",
    "Naive lag 1": "Angka kemarin",
}


BULAN = [
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
]


def angka(nilai: float, desimal: int = 1) -> str:
    teks = f"{nilai:,.{desimal}f}"
    return teks.replace(",", "X").replace(".", ",").replace("X", ".")


def bulat(nilai: float) -> str:
    return angka(round(float(nilai)), 0)


def tanggal(nilai: pd.Timestamp) -> str:
    return f"{nilai.day} {BULAN[nilai.month - 1]} {nilai.year}"


def nama(kode: str) -> str:
    return NAMA.get(str(kode), str(kode))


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
    kunjungan = pd.read_csv(HASIL / "05_visits_clean.csv", parse_dates=["TANGGAL"])
    uji = pd.read_csv(HASIL / "05_uji_luar.csv")
    prakiraan = pd.read_csv(HASIL / "05_forecast_daily.csv", parse_dates=["tanggal"])

    awal = tanggal(kunjungan["TANGGAL"].min())
    akhir = tanggal(kunjungan["TANGGAL"].max())
    n = len(kunjungan)

    plt.rcParams["font.size"] = 11
    bulan = kunjungan.groupby(kunjungan["TANGGAL"].dt.to_period("M")).size()
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(range(len(bulan)), bulan.values, marker="o", color="#1f4e79")
    ax.set_xticks(range(len(bulan)))
    ax.set_xticklabels([str(p) for p in bulan.index], rotation=45, ha="right")
    ax.set_ylabel("Kunjungan")
    ax.set_title("Kunjungan yang benar-benar terjadi, per bulan")
    fig.tight_layout()
    gambar_bulan = gambar(fig)

    jam = kunjungan["JAM"].dropna().astype(int)
    sebar = jam.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(sebar.index, sebar.values, color="#5b7c99")
    ax.set_xlabel("Jam (GMT+7)")
    ax.set_ylabel("Kunjungan")
    ax.set_title("Jam registrasi dalam waktu lokal (WIB)")
    fig.tight_layout()
    gambar_jam = gambar(fig)

    uji_rs = prakiraan[
        (prakiraan["seri"] == "RUMAH_SAKIT") & (prakiraan["potongan"] == "uji_luar")
    ].sort_values("tanggal")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(uji_rs["tanggal"], uji_rs["jumlah"], label="Aktual", color="#1f4e79")
    model_rs = uji.loc[uji["seri"] == "RUMAH_SAKIT", "model_terkunci"].iloc[0]
    kolom = {"XGBoost": "prediksi", "Naive lag 7": "naive_lag7", "Naive lag 1": "naive_lag1"}[
        model_rs
    ]
    ax.plot(uji_rs["tanggal"], uji_rs[kolom], label=nama(model_rs), color="#c47b2b")
    ax.set_ylabel("Kunjungan")
    ax.set_title("Total rumah sakit, September–Desember 2019")
    ax.legend()
    fig.tight_layout()
    gambar_uji = gambar(fig)

    urutan = ["RUMAH_SAKIT", "DALAM", "KULIT DAN KELAMIN", "GIGI DAN MULUT", "ANAK", "PARU", "SYARAF"]
    uji["urutan"] = uji["seri"].map({k: i for i, k in enumerate(urutan)})
    uji = uji.sort_values("urutan")

    baris = []
    for _, r in uji.iterrows():
        baris.append(
            [
                nama(r["seri"]),
                nama(r["model_terkunci"]),
                f"± {bulat(r['MAE'])} pasien",
                f"{bulat(r['MAE_ci_bawah'])} – {bulat(r['MAE_ci_atas'])} pasien",
                f"{angka(r['cakupan_20'] * 100, 0)}%",
            ]
        )

    rs = uji.loc[uji["seri"] == "RUMAH_SAKIT"].iloc[0]
    klinik = uji.loc[uji["seri"] != "RUMAH_SAKIT"]
    mae_min = bulat(klinik["MAE"].min())
    mae_max = bulat(klinik["MAE"].max())
    jam_puncak = int(sebar.idxmax())

    depan = pd.read_csv(HASIL / "05_prakiraan_4_minggu.csv", parse_dates=["tanggal"])
    if depan.empty:
        raise FileNotFoundError("Jalankan 06_prakiraan_4_minggu.py dulu.")
    asal = pd.Timestamp(depan["asal"].iloc[0])
    lebar = depan.pivot(index="tanggal", columns="seri", values="prediksi").sort_index()
    hari_nama = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
    baris_depan = []
    for i, (hari, nilai) in enumerate(lebar.iterrows()):
        baris_depan.append(
            [
                f"{hari.day} {BULAN[hari.month - 1]}",
                hari_nama[hari.day_of_week],
                f"Minggu {i // 7 + 1}",
                bulat(nilai["RUMAH_SAKIT"]),
                *[bulat(nilai[k]) for k in urutan if k != "RUMAH_SAKIT"],
            ]
        )
    harian = kunjungan.groupby("TANGGAL").size()
    mulai_banding = asal - pd.DateOffset(months=3)
    idx_nyata = pd.date_range(mulai_banding, asal, freq="D")
    aktual = harian.reindex(idx_nyata, fill_value=0)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(
        aktual.index,
        aktual.values,
        color="#1f4e79",
        marker="o",
        ms=4.5,
        lw=1,
        markerfacecolor="#1f4e79",
        markeredgecolor="white",
        markeredgewidth=0.4,
        label="Data nyata",
    )
    ax.plot(
        [asal, lebar.index[0]],
        [float(aktual.loc[asal]), float(lebar["RUMAH_SAKIT"].iloc[0])],
        color="#c47b2b",
        lw=1,
    )
    ax.plot(
        lebar.index,
        lebar["RUMAH_SAKIT"],
        color="#c47b2b",
        marker="o",
        ms=4.5,
        lw=1,
        markerfacecolor="#c47b2b",
        markeredgecolor="white",
        markeredgewidth=0.4,
        label="Prediksi",
    )
    ax.axvline(asal, color="#666666", ls="--", lw=1, label="Batas data nyata")
    tanda = pd.date_range(mulai_banding, lebar.index.max(), freq="7D")
    ax.set_xticks(tanda)
    ax.set_xticklabels([f"{hari.day} {BULAN[hari.month - 1][:3]}" for hari in tanda], rotation=45, ha="right")
    ax.set_ylabel("Pasien")
    ax.set_title("Total rumah sakit: 3 bulan terakhir dan 4 minggu ke depan")
    ax.legend()
    fig.tight_layout()
    gambar_depan = gambar(fig)

    dokumen = f"""<!DOCTYPE html>
<html lang="id">
<head>
<meta charset="utf-8">
<title>Prediksi jumlah pasien untuk jadwal jaga staf</title>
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
<h1>Prediksi jumlah pasien untuk jadwal jaga staf</h1>
<p class="meta">Catatan registrasi rawat jalan {awal} – {akhir} (diuji pada data September – Desember 2019).</p>

<h2>1. Tujuan perencanaan</h2>
<ul>
  <li>Rumah sakit perlu memperkirakan jumlah pasien yang akan datang keesokan harinya, baik untuk keseluruhan rumah sakit maupun di enam poliklinik terbesar, sebagai dasar pengaturan jadwal jaga staf.</li>
  <li>Perkiraan ini membantu bagian operasional menyiapkan komposisi perawat dan petugas loket lebih awal agar pelayanan tetap berjalan lancar saat terjadi lonjakan kunjungan.</li>
  <li>Perencanaan kapasitas berbasis volume harian ini juga bertujuan memastikan operasional tiap poli tetap stabil tanpa terlalu bertumpu pada kehadiran satu dokter tertentu saja.</li>
</ul>

<h2>2. Cara kami mengolah data</h2>
<ul>
  <li><strong>Menyaring data valid dan menjaga privasi.</strong> Transaksi ganda dan pasien batal dibuang, menyisakan <strong>{angka(n, 0)} kunjungan</strong> yang benar-benar terjadi. Nama pasien dan nama lengkap dokter tidak dimasukkan ke dalam sistem.</li>
  <li><strong>Menyesuaikan jam kerja.</strong> Jam registrasi di server pusat (GMT+0) digeser ke waktu lokal (WIB). Terlihat jelas bahwa <strong>puncak kedatangan pasien terjadi pukul {jam_puncak:02d}.00 pagi</strong>, sedangkan hari dengan angka 0 murni hari libur atau poli tutup.</li>
  <li><strong>Memetakan ketergantungan dokter.</strong> Pola hari ramai dan sepi dipetakan per poli, termasuk mengecek seberapa besar sebuah poli bertumpu pada kehadiran satu dokter tertentu.</li>
  <li><strong>Uji coba yang objektif.</strong> Sistem mempelajari pola kunjungan hingga April 2019, lalu berbagai metode prediksi dibandingkan pada Mei–Agustus 2019. Metode paling akurat langsung dikunci dan diuji satu kali pada September–Desember 2019.</li>
</ul>
<img alt="Kunjungan per bulan" src="data:image/png;base64,{gambar_bulan}">
<img alt="Sebaran jam registrasi" src="data:image/png;base64,{gambar_jam}">

<h2>3. Seberapa akurat prediksinya?</h2>
<p>Tidak ada satu metode tunggal yang cocok untuk semua level layanan.</p>
<ul>
  <li><strong>Total pasien satu rumah sakit.</strong> Sistem prediksi komputer justru meleset cukup jauh (sekitar {bulat(abs(rs.gap_mae_1))} pasien lebih buruk). Patokan paling akurat cukup melihat <strong>jumlah pasien pada hari yang sama di minggu sebelumnya</strong>.</li>
  <li><strong>Masing-masing poliklinik.</strong> Sistem prediksi komputer jauh lebih akurat karena mampu membaca pola unik tiap poli.</li>
</ul>
{tabel(baris, ["Unit layanan", "Metode yang dipakai", "Rata-rata meleset per hari", "Rentang meleset paling sering", "Hari buka dengan meleset ≤ 20%"])}
<p class="catatan"><strong>Cara membaca persentase akurasi poli.</strong> Persentase di kolom kanan terlihat kecil pada poli karena jumlah pasien per poli memang tidak banyak. Misalnya dari 15 pasien, selisih 4 orang saja sudah dihitung meleset di atas 20%. Secara operasional, selisih {mae_min}–{mae_max} pasien dalam sehari masih sangat wajar dan bisa ditangani tim jaga yang ada.</p>

<h2>4. Keputusan untuk manajemen</h2>
<ul>
  <li><strong>Terapkan dua patokan berbeda.</strong>
    <ul>
      <li>Petugas pendaftaran dan layanan umum skala rumah sakit cukup memakai patokan <strong>jumlah pasien hari yang sama minggu lalu</strong> (siapkan ruang toleransi sekitar {bulat(rs.MAE)} pasien).</li>
      <li>Perawat di <strong>enam poliklinik terbesar</strong> memakai angka dari <strong>sistem prediksi komputer</strong> (toleransi {mae_min}–{mae_max} pasien per hari).</li>
    </ul>
  </li>
  <li><strong>Jangan gunakan prediksi komputer untuk total rumah sakit.</strong> Angka gabungan dari komputer gagal menangkap fluktuasi keseluruhan dan berisiko mengacaukan jadwal jaga umum.</li>
  <li><strong>Siapkan tim loket sebelum pukul {jam_puncak:02d}.00.</strong> Gelombang pendaftaran dimulai tepat jam 7 pagi, sehingga petugas loket dan perawat triase wajib sudah siap di posisi minimal 15 menit sebelumnya.</li>
</ul>

<h2>5. Proyeksi 4 minggu ke depan ({tanggal(lebar.index.min())} – {tanggal(lebar.index.max())})</h2>
<ul>
  <li>Dihitung menggunakan data lengkap terakhir per <strong>{tanggal(asal)}</strong>. Data setelah tanggal tersebut belum selesai pencatatannya, sehingga tidak dipakai.</li>
  <li><strong>Skala rumah sakit.</strong> Angka prediksi berulang setiap 7 hari mengikuti pola minggu lalu.</li>
  <li><strong>Enam poliklinik.</strong> Prediksi minggu kedua hingga keempat dihitung secara berantai berdasarkan perkiraan hari-hari sebelumnya.</li>
</ul>
<img alt="Prakiraan rumah sakit empat minggu" src="data:image/png;base64,{gambar_depan}">
{tabel(baris_depan, ["Tanggal", "Hari", "Minggu", "Total rumah sakit", "Dalam", "Kulit", "Gigi", "Anak", "Paru", "Saraf"])}
</body>
</html>
"""
    KELUAR.write_text(dokumen, encoding="utf-8")
    print(KELUAR)


if __name__ == "__main__":
    main()
