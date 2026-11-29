"""Prakiraan 28 hari setelah tanggal terakhir. Metode mengikuti model yang sudah dikunci.

Model XGBoost dilatih hanya sampai 30 April 2019, sama seperti uji.
Angka hari ke depan memakai kunjungan yang sudah ada. Setelah hari terakhir,
perkiraan hari sebelumnya menjadi lag. Prediksi di bawah 0 dipotong jadi 0
karena jumlah pasien tidak bisa negatif.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

FOLDER = Path(__file__).resolve().parent
HASIL = FOLDER / "hasil"
AKHIR_LATIH = pd.Timestamp("2019-04-30")
HORIZON = 28
FITUR = [
    "lag_1", "lag_7", "lag_14", "lag_28", "roll_7",
    "sin_dow", "cos_dow", "sin_bulan", "cos_bulan", "is_weekend",
]


def cari_root() -> Path:
    for kandidat in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        if (kandidat / "data" / "medis_jalan.csv").exists():
            return kandidat
    raise FileNotFoundError("Jalankan dari dalam folder proyek.")


def lengkapi(frame: pd.DataFrame, nama_seri: str, idx: pd.DatetimeIndex) -> pd.DataFrame:
    out = frame.set_index("tanggal")[["jumlah"]].reindex(idx, fill_value=0)
    out.index.name = "tanggal"
    out = out.reset_index()
    out["seri"] = nama_seri
    return out[["tanggal", "seri", "jumlah"]]


def model_xgb() -> XGBRegressor:
    return XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )


def siapkan_latih(frame: pd.DataFrame, pakai_seri: bool) -> tuple[pd.DataFrame, pd.Series]:
    bagian = []
    for nama, grup in frame.groupby("seri"):
        g = grup.sort_values("tanggal").copy()
        g["lag_1"] = g["jumlah"].shift(1)
        g["lag_7"] = g["jumlah"].shift(7)
        g["lag_14"] = g["jumlah"].shift(14)
        g["lag_28"] = g["jumlah"].shift(28)
        g["roll_7"] = g["jumlah"].shift(1).rolling(7).mean()
        g["dow"] = g["tanggal"].dt.day_of_week
        g["bulan"] = g["tanggal"].dt.month
        g["sin_dow"] = np.sin(2 * np.pi * g["dow"] / 7)
        g["cos_dow"] = np.cos(2 * np.pi * g["dow"] / 7)
        g["sin_bulan"] = np.sin(2 * np.pi * g["bulan"] / 12)
        g["cos_bulan"] = np.cos(2 * np.pi * g["bulan"] / 12)
        g["is_weekend"] = (g["dow"] >= 5).astype(int)
        g["seri"] = nama
        bagian.append(g)
    kerja = pd.concat(bagian, ignore_index=True).dropna(subset=FITUR)
    latih = kerja[kerja["tanggal"] <= AKHIR_LATIH]
    kolom = FITUR + (["seri"] if pakai_seri else [])
    X = pd.get_dummies(latih[kolom], columns=["seri"] if pakai_seri else [])
    return X, latih["jumlah"]


def fitur_hari(riwayat: pd.Series, hari: pd.Timestamp) -> dict:
    def ambil(jarak: int) -> float:
        return float(riwayat.loc[hari - pd.Timedelta(days=jarak)])

    dow = hari.day_of_week
    bulan = hari.month
    return {
        "lag_1": ambil(1),
        "lag_7": ambil(7),
        "lag_14": ambil(14),
        "lag_28": ambil(28),
        "roll_7": float(riwayat.loc[hari - pd.Timedelta(days=7): hari - pd.Timedelta(days=1)].mean()),
        "sin_dow": np.sin(2 * np.pi * dow / 7),
        "cos_dow": np.cos(2 * np.pi * dow / 7),
        "sin_bulan": np.sin(2 * np.pi * bulan / 12),
        "cos_bulan": np.cos(2 * np.pi * bulan / 12),
        "is_weekend": int(dow >= 5),
    }


def prakira_seri(riwayat: pd.Series, hari_depan: pd.DatetimeIndex, cara: str, model, kolom, seri: str) -> list[dict]:
    jalan = riwayat.copy()
    baris = []
    for hari in hari_depan:
        if cara == "Naive lag 7":
            nilai = float(jalan.loc[hari - pd.Timedelta(days=7)])
        else:
            fitur = fitur_hari(jalan, hari)
            X = pd.DataFrame([fitur])
            if seri != "RUMAH_SAKIT":
                X["seri"] = seri
                X = pd.get_dummies(X, columns=["seri"])
            X = X.reindex(columns=kolom, fill_value=0)
            nilai = max(0.0, float(model.predict(X)[0]))
        jalan.loc[hari] = nilai
        baris.append({"tanggal": hari, "seri": seri, "prediksi": nilai, "metode": cara})
    return baris


def main() -> None:
    root = cari_root()
    kunjungan = pd.read_csv(root / "05_patient_volume_forecasting" / "hasil" / "05_visits_clean.csv", parse_dates=["TANGGAL"])
    terkunci = pd.read_csv(HASIL / "05_model_terpilih.csv")
    cara = dict(zip(terkunci["seri"], terkunci["model"]))

    hari_di_file = kunjungan["TANGGAL"].max()
    # Hari terakhir di file terpotong (5 Desember 2019 hanya puluhan kunjungan).
    # Prediksi memakai hari lengkap sebelumnya sebagai data terakhir.
    terakhir = hari_di_file - pd.Timedelta(days=1)
    kunjungan = kunjungan[kunjungan["TANGGAL"] <= terakhir].copy()
    idx = pd.date_range(kunjungan["TANGGAL"].min(), terakhir, freq="D")
    depan = pd.date_range(terakhir + pd.Timedelta(days=1), periods=HORIZON, freq="D")

    total = kunjungan.groupby("TANGGAL").size().rename("jumlah").rename_axis("tanggal").reset_index()
    rumah = lengkapi(total, "RUMAH_SAKIT", idx)
    latih_rs = kunjungan[kunjungan["TANGGAL"] <= AKHIR_LATIH]
    top_poli = latih_rs["FS_NM_LAYANAN"].value_counts().head(6).index.tolist()
    panel = (
        kunjungan[kunjungan["FS_NM_LAYANAN"].isin(top_poli)]
        .groupby(["TANGGAL", "FS_NM_LAYANAN"]).size()
        .rename("jumlah").reset_index()
        .rename(columns={"TANGGAL": "tanggal", "FS_NM_LAYANAN": "seri"})
    )
    poli = pd.concat(
        [lengkapi(g.drop(columns="seri"), nama, idx) for nama, g in panel.groupby("seri")],
        ignore_index=True,
    )

    X_rs, y_rs = siapkan_latih(rumah, pakai_seri=False)
    X_poli, y_poli = siapkan_latih(poli, pakai_seri=True)
    xgb_rs = model_xgb().fit(X_rs, y_rs)
    xgb_poli = model_xgb().fit(X_poli, y_poli)

    hasil = []
    rs = rumah.set_index("tanggal")["jumlah"].astype(float)
    hasil.extend(prakira_seri(rs, depan, cara["RUMAH_SAKIT"], xgb_rs, X_rs.columns, "RUMAH_SAKIT"))
    for nama, grup in poli.groupby("seri"):
        riwayat = grup.set_index("tanggal")["jumlah"].astype(float)
        hasil.extend(prakira_seri(riwayat, depan, cara[nama], xgb_poli, X_poli.columns, nama))

    keluar = pd.DataFrame(hasil)
    keluar["asal"] = terakhir.date().isoformat()
    path = HASIL / "05_prakiraan_4_minggu.csv"
    keluar.to_csv(path, index=False)
    print(f"Tersimpan: {path}")
    print(f"Dari {depan.min().date()} sampai {depan.max().date()}")


if __name__ == "__main__":
    main()
