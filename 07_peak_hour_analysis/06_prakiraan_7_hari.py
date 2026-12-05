"""Prakiraan 7 hari setelah hari lengkap terakhir. Metode mengikuti model yang sudah dikunci.

Model XGBoost dilatih hanya sampai 30 April 2019, sama seperti uji.
Jam ke depan memakai kunjungan yang sudah ada. Setelah jam terakhir,
perkiraan jam sebelumnya menjadi lag. Prediksi di bawah 0 dipotong jadi 0
karena jumlah pasien tidak bisa negatif.

Hari terakhir di berkas (5 Desember 2019) tidak lengkap, jadi riwayat berhenti
pada 4 Desember 2019 pukul 23.00 dan prakiraan mulai 5 Desember 2019 pukul 00.00.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

FOLDER = Path(__file__).resolve().parent
HASIL = FOLDER / "hasil"
AKHIR_LATIH = pd.Timestamp("2019-04-30")
JAM_DEPAN = 24 * 7
FITUR = ["lag_24", "lag_168", "roll_24", "sin_jam", "cos_jam", "sin_dow", "cos_dow"]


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


def lengkapi(hitung: pd.Series, nama: str, idx: pd.DatetimeIndex) -> pd.DataFrame:
    out = hitung.reindex(idx, fill_value=0).rename("jumlah").rename_axis("stempel").reset_index()
    out["seri"] = nama
    return out


def siapkan_latih(frame: pd.DataFrame, pakai_seri: bool) -> tuple[pd.DataFrame, pd.Series]:
    bagian = []
    for nama, grup in frame.groupby("seri"):
        g = grup.sort_values("stempel").copy()
        g["lag_24"] = g["jumlah"].shift(24)
        g["lag_168"] = g["jumlah"].shift(168)
        g["roll_24"] = g["jumlah"].shift(1).rolling(24).mean()
        g["jam"] = g["stempel"].dt.hour
        g["dow"] = g["stempel"].dt.day_of_week
        g["sin_jam"] = np.sin(2 * np.pi * g["jam"] / 24)
        g["cos_jam"] = np.cos(2 * np.pi * g["jam"] / 24)
        g["sin_dow"] = np.sin(2 * np.pi * g["dow"] / 7)
        g["cos_dow"] = np.cos(2 * np.pi * g["dow"] / 7)
        g["seri"] = nama
        bagian.append(g)
    kerja = pd.concat(bagian, ignore_index=True).dropna(subset=FITUR)
    latih = kerja[kerja["stempel"] <= AKHIR_LATIH + pd.Timedelta(hours=23)]
    kolom = FITUR + (["seri"] if pakai_seri else [])
    X = pd.get_dummies(latih[kolom], columns=["seri"] if pakai_seri else [])
    return X, latih["jumlah"]


def fitur_jam(riwayat: pd.Series, jam: pd.Timestamp) -> dict:
    hour = int(jam.hour)
    dow = int(jam.day_of_week)
    return {
        "lag_24": float(riwayat.loc[jam - pd.Timedelta(hours=24)]),
        "lag_168": float(riwayat.loc[jam - pd.Timedelta(hours=168)]),
        "roll_24": float(riwayat.loc[jam - pd.Timedelta(hours=24): jam - pd.Timedelta(hours=1)].mean()),
        "sin_jam": np.sin(2 * np.pi * hour / 24),
        "cos_jam": np.cos(2 * np.pi * hour / 24),
        "sin_dow": np.sin(2 * np.pi * dow / 7),
        "cos_dow": np.cos(2 * np.pi * dow / 7),
    }


def prakira_seri(
    riwayat: pd.Series,
    depan: pd.DatetimeIndex,
    cara: str,
    model: XGBRegressor,
    kolom: pd.Index,
    seri: str,
) -> list[dict]:
    jalan = riwayat.reindex(riwayat.index.union(depan)).astype(float)
    baris = []
    for jam in depan:
        if cara == "Naive lag 168":
            nilai = float(jalan.loc[jam - pd.Timedelta(hours=168)])
        elif cara == "Naive lag 24":
            nilai = float(jalan.loc[jam - pd.Timedelta(hours=24)])
        else:
            fitur = fitur_jam(jalan, jam)
            X = pd.DataFrame([fitur])
            if seri != "RUMAH_SAKIT":
                X["seri"] = seri
                X = pd.get_dummies(X, columns=["seri"])
            X = X.reindex(columns=kolom, fill_value=0)
            nilai = max(0.0, float(model.predict(X)[0]))
        jalan.loc[jam] = nilai
        baris.append({
            "stempel": jam,
            "seri": seri,
            "prediksi": nilai,
            "metode": cara,
        })
    return baris


def main() -> None:
    kunjungan = pd.read_csv(HASIL / "07_visits_clean.csv", parse_dates=["TANGGAL"])
    kunci = pd.read_csv(HASIL / "07_klinik_terkunci.csv")
    terkunci = pd.read_csv(HASIL / "07_model_terpilih.csv")
    cara = dict(zip(terkunci["seri"], terkunci["model"]))
    if set(kunci["seri"]) != set(cara):
        raise RuntimeError("Daftar seri terkunci tidak sama dengan daftar klinik.")

    hari_di_file = kunjungan["TANGGAL"].max().normalize()
    terakhir = hari_di_file - pd.Timedelta(days=1)
    kunjungan = kunjungan[kunjungan["TANGGAL"] <= terakhir].copy()
    kunjungan["JAM"] = kunjungan["JAM"].astype(int)
    kunjungan["STEMPEL"] = kunjungan["TANGGAL"] + pd.to_timedelta(kunjungan["JAM"], unit="h")
    idx = pd.date_range(kunjungan["TANGGAL"].min(), terakhir + pd.Timedelta(hours=23), freq="h")
    depan = pd.date_range(idx.max() + pd.Timedelta(hours=1), periods=JAM_DEPAN, freq="h")

    rumah = lengkapi(kunjungan.groupby("STEMPEL").size(), "RUMAH_SAKIT", idx)
    potongan = []
    for nama in kunci.loc[kunci["seri"].ne("RUMAH_SAKIT"), "seri"]:
        bagian = kunjungan[kunjungan["FS_NM_LAYANAN"].eq(nama)]
        potongan.append(lengkapi(bagian.groupby("STEMPEL").size(), nama, idx))
    poli = pd.concat(potongan, ignore_index=True)

    X_rs, y_rs = siapkan_latih(rumah, pakai_seri=False)
    X_poli, y_poli = siapkan_latih(poli, pakai_seri=True)
    xgb_rs = model_xgb().fit(X_rs, y_rs)
    xgb_poli = model_xgb().fit(X_poli, y_poli)

    hasil = []
    rs = rumah.set_index("stempel")["jumlah"].astype(float)
    hasil.extend(prakira_seri(rs, depan, cara["RUMAH_SAKIT"], xgb_rs, X_rs.columns, "RUMAH_SAKIT"))
    for nama, grup in poli.groupby("seri"):
        riwayat = grup.set_index("stempel")["jumlah"].astype(float)
        hasil.extend(prakira_seri(riwayat, depan, cara[nama], xgb_poli, X_poli.columns, nama))

    keluar = pd.DataFrame(hasil)
    keluar["asal"] = terakhir.date().isoformat()
    path = HASIL / "07_prakiraan_7_hari.csv"
    keluar.to_csv(path, index=False)
    print(f"Tersimpan: {path}")
    print(f"Dari {depan.min()} sampai {depan.max()}")


if __name__ == "__main__":
    main()
