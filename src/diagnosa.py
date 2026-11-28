"""Pembersihan teks diagnosa dan pemetaan ke kelompok penyakit lewat kamus alias.

Sumber pemetaan satu-satunya adalah ``kamus_diagnosa.csv``. Kamus yang gagal
validasi ditolak sebelum satu baris pun dipetakan.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import pandas as pd

TIDAK_TERPETAKAN = "TIDAK TERPETAKAN"
KOLOM_KAMUS = ("alias", "kelompok", "tipe_cocok", "sumber")
TIPE_COCOK = frozenset({"exact", "token"})
BATAS_ALIAS_PENDEK = 3
KAMUS_DEFAULT = Path(__file__).resolve().parent / "kamus_diagnosa.csv"

KELOMPOK_KANONIK = frozenset(
    {
        "AKNE VULGARIS",
        "ANEMIA / KELAINAN DARAH",
        "ARITMIA / ATRIAL FIBRILLATION",
        "ASMA BRONKIAL",
        "BPH / GANGGUAN PROSTAT",
        "BRONKIEKTASIS",
        "BRONKITIS / BRONKIOLITIS",
        "CEDERA / FRAKTUR / KONTROL POST-OP",
        "CEPHALGIA / NYERI KEPALA",
        "CERVICAL SYNDROME",
        "CHOLELITHIASIS",
        "DEMAM / INFEKSI SISTEMIK",
        "DERMATITIS / EKSIM",
        "DIABETES MELLITUS",
        "DISLIPIDEMIA",
        "DYSPEPSIA / GASTRITIS / GERD",
        "EPILEPSI / KEJANG",
        "GAGAL JANTUNG (CHF)",
        "GASTROENTERITIS / DIARE AKUT",
        "GANGGUAN GIGI & JARINGAN PENDUKUNG",
        "GANGGUAN MATA & REFRAKSI",
        "GANGGUAN TIDUR / ANXIETAS",
        "GANGGUAN TUMBUH KEMBANG ANAK",
        "HEMOROID / PERDARAHAN SALURAN CERNA",
        "HERNIA",
        "HIPERTENSI / HHD",
        "HIPERURISEMIA / GOUT",
        "IMPAKSI / MALPOSISI GIGI",
        "IMUNISASI / VAKSINASI",
        "INFEKSI JAMUR & PARASIT KULIT",
        "INFEKSI SALURAN KEMIH (ISK)",
        "INFEKSI VIRUS KULIT / KUTIL",
        "ISPA / FARINGITIS / RHINITIS",
        "KARIES GIGI",
        "KEHAMILAN & KESEHATAN REPRODUKSI",
        "KELAINAN KULIT & JARINGAN SUBKUTAN LAIN",
        "LOW BACK PAIN / HNP / ISCHIALGIA",
        "MYALGIA / GANGGUAN JARINGAN LUNAK",
        "NEKROSIS PULPA GIGI",
        "NEOPLASMA / TUMOR / KANKER",
        "NEUROPATI PERIFER",
        "OSTEOARTHRITIS / ARTRALGIA",
        "OTITIS / GANGGUAN TELINGA",
        "PARKINSON",
        "PEMERIKSAAN BAYI BARU LAHIR / IKTERIK",
        "PENYAKIT GINJAL KRONIS (CKD)",
        "PENYAKIT JANTUNG KORONER / ANGINA",
        "PENYAKIT PERIODONTAL / GINGIVITIS",
        "PNEUMONIA",
        "PPOK / COPD",
        "PSORIASIS",
        "PULPITIS",
        "SERUMEN PROP TELINGA",
        "STROKE / SEQUELE STROKE",
        "TUBERKULOSIS (TB)",
        "VERTIGO",
    }
)

_NOISE_TOKENS = frozenset(
    {
        "",
        "-",
        "A",
        "S",
        "COBA",
        "NDA JADI",
        "OKLUSI OK",
        "NAN",
        "NONE",
        "NULL",
        "TERAPI",
    }
)


class KamusTidakValid(ValueError):
    """Kamus alias gagal cek dan tidak boleh dipakai untuk memetakan diagnosa."""


def validasi_kamus(kamus: pd.DataFrame) -> list[str]:
    """Kumpulkan seluruh pelanggaran kamus. Daftar kosong berarti kamus layak dipakai."""
    masalah: list[str] = []
    hilang = [kolom for kolom in KOLOM_KAMUS if kolom not in kamus.columns]
    if hilang:
        return [f"Kolom wajib tidak ada: {', '.join(hilang)}"]
    if kamus.empty:
        return ["Kamus tidak berisi alias."]

    alias_ke_kelompok: dict[str, str] = {}
    for nomor, baris in enumerate(kamus.itertuples(index=False), start=2):
        alias = str(getattr(baris, "alias", ""))
        kelompok = str(getattr(baris, "kelompok", ""))
        tipe = str(getattr(baris, "tipe_cocok", ""))
        sumber = str(getattr(baris, "sumber", ""))
        letak = f"baris {nomor}"

        if alias.strip() == "":
            masalah.append(f"{letak}: alias kosong.")
            continue
        if alias != alias.strip() or alias != alias.upper():
            masalah.append(f"{letak}: alias harus huruf besar tanpa spasi tepi ({alias!r}).")
        if kelompok.strip() == "":
            masalah.append(f"{letak}: kelompok kosong untuk alias {alias!r}.")
        elif kelompok not in KELOMPOK_KANONIK:
            masalah.append(f"{letak}: kelompok {kelompok!r} tidak ada di daftar kanonik.")
        if tipe not in TIPE_COCOK:
            masalah.append(f"{letak}: tipe_cocok {tipe!r} harus exact atau token.")
        else:
            pendek = len(alias.strip()) <= BATAS_ALIAS_PENDEK
            if pendek and tipe != "exact":
                masalah.append(
                    f"{letak}: alias pendek {alias!r} wajib exact agar tidak menelan kata yang lebih panjang."
                )
            if not pendek and tipe != "token":
                masalah.append(
                    f"{letak}: alias panjang {alias!r} wajib token, bukan exact."
                )
        if sumber.strip() == "":
            masalah.append(f"{letak}: sumber kosong untuk alias {alias!r}.")

        kunci = alias.strip().upper()
        if kunci in alias_ke_kelompok and alias_ke_kelompok[kunci] != kelompok.strip():
            masalah.append(
                f"{letak}: alias {kunci!r} mengarah ke {kelompok.strip()!r} "
                f"dan {alias_ke_kelompok[kunci]!r}."
            )
        elif kunci in alias_ke_kelompok:
            masalah.append(f"{letak}: alias {kunci!r} muncul lebih dari satu kali.")
        else:
            alias_ke_kelompok[kunci] = kelompok.strip()

    return masalah


def muat_kamus(path: Path | str = KAMUS_DEFAULT) -> pd.DataFrame:
    """Baca kamus dan tolak isinya bila validasi gagal."""
    kamus = pd.read_csv(path, dtype=str, keep_default_na=False)
    kamus = kamus[list(KOLOM_KAMUS)].copy() if set(KOLOM_KAMUS).issubset(kamus.columns) else kamus
    masalah = validasi_kamus(kamus)
    if masalah:
        daftar = "\n- ".join(masalah)
        raise KamusTidakValid(f"Kamus diagnosa ditolak:\n- {daftar}")
    return kamus.reset_index(drop=True)


def susun_pencocok(kamus: pd.DataFrame) -> list[tuple[re.Pattern[str], str]]:
    """Alias paling panjang didahulukan. Pencocokan memakai batas kata, bukan substring."""
    urut = kamus.assign(_panjang=kamus["alias"].str.len()).sort_values(
        ["_panjang", "alias"], ascending=[False, True]
    )
    pencocok: list[tuple[re.Pattern[str], str]] = []
    for alias, kelompok in zip(urut["alias"], urut["kelompok"]):
        pencocok.append((re.compile(rf"\b{re.escape(alias)}\b"), kelompok))
    return pencocok


def cocokkan_item(item: str, pencocok: list[tuple[re.Pattern[str], str]]) -> str | None:
    """Kembalikan kelompok kanonik, atau None bila teks tidak ada di kamus."""
    for pola, kelompok in pencocok:
        if pola.search(item):
            return kelompok
    return None


def clean_fs_diagnosa(raw_val) -> str:
    """Rapikan HTML dan template SIMRS pada FS_DIAGNOSA menjadi potongan teks."""
    if pd.isna(raw_val):
        return ""

    text = html.unescape(str(raw_val))
    text = re.sub(r"</p\s*>|<br\s*/?>", "|", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"diagnosis\s*(medis|fungsi)\s*:", "|", text, flags=re.IGNORECASE)
    text = re.sub(r"--->.*|terapi\s*:.*", "", text, flags=re.IGNORECASE)

    cleaned_items: list[str] = []
    for part in text.split("|"):
        item = part.replace("\xa0", " ")
        item = re.sub(r"\s+", " ", item).strip(" .,:;-/\\?")
        item_upper = item.upper()
        if len(item_upper) >= 2 and item_upper not in _NOISE_TOKENS:
            if item_upper not in cleaned_items:
                cleaned_items.append(item_upper)
    return "; ".join(cleaned_items)


def standarkan_diagnosa(
    clean_str: str, pencocok: list[tuple[re.Pattern[str], str]]
) -> str:
    """Petakan tiap potongan diagnosa. Potongan yang tidak dikenal menjadi TIDAK TERPETAKAN."""
    if not clean_str:
        return ""
    std_items: list[str] = []
    for item in clean_str.split("; "):
        kelompok = cocokkan_item(item, pencocok)
        label = kelompok if kelompok else TIDAK_TERPETAKAN
        if label not in std_items:
            std_items.append(label)
    return "; ".join(std_items)


def kelompok_terpetakan(standard_str: str) -> list[str]:
    """Daftar kelompok kanonik pada satu kunjungan, tanpa label tidak terpetakan."""
    if not isinstance(standard_str, str) or not standard_str:
        return []
    keluar: list[str] = []
    for bagian in standard_str.split("; "):
        if bagian and bagian != TIDAK_TERPETAKAN and bagian not in keluar:
            keluar.append(bagian)
    return keluar


def hitung_tidak_terpetakan(
    clean_series: pd.Series,
    pencocok: list[tuple[re.Pattern[str], str]],
    n: int = 30,
) -> pd.DataFrame:
    """Frekuensi teks diagnosa yang tidak ada di kamus. Tidak mengubah kamus."""
    jumlah: dict[str, int] = {}
    for clean in clean_series.fillna(""):
        if not clean:
            continue
        for item in str(clean).split("; "):
            if item and cocokkan_item(item, pencocok) is None:
                jumlah[item] = jumlah.get(item, 0) + 1
    if not jumlah:
        return pd.DataFrame(columns=["teks_diagnosa", "jumlah"])
    tabel = (
        pd.Series(jumlah, name="jumlah")
        .sort_values(ascending=False)
        .head(n)
        .rename_axis("teks_diagnosa")
        .reset_index()
    )
    return tabel
