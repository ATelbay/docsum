"""
DocSum: профилирование, очистка данных и Data Pipeline.

Скрипт выполняет четыре шага:
  1. загрузка и первичное профилирование dataset;
  2. подсчёт проблем качества по правилам допустимых значений;
  3. Data Pipeline: load -> validate -> clean -> transform -> сохранение;
  4. проверка результата (отчёт «после» и assert-проверки).

Запуск:  python docsum_data_pipeline.py [входной_csv] [выходной_csv]
Зависимости: pandas, numpy.
"""
import sys

import numpy as np
import pandas as pd

# ---------- Правила допустимых значений ----------
MAX_LIMITS = {"pages": 100, "word_count": 100_000, "processing_time_sec": 300}
DOC_TYPES = ["contract", "report", "regulation", "letter", "unknown"]
REQUIRED_COLUMNS = {
    "doc_id", "doc_type", "language", "file_format", "is_scanned", "pages",
    "word_count", "ocr_confidence", "upload_date", "summary_words",
    "processing_time_sec",
}


# ---------- 1. Загрузка и профилирование ----------
def profile(df):
    """Выводит первичное профилирование dataset."""
    print("Размер:", df.shape)
    print("\nТипы данных:\n", df.dtypes)
    print("\nПропуски:\n", df.isna().sum())
    print("\nДубликаты:", df.duplicated().sum())
    print("\nСтатистика:\n", df.describe())
    print("\ndoc_type:\n", df["doc_type"].value_counts(dropna=False))
    print("\nlanguage:\n", df["language"].value_counts(dropna=False))


# ---------- 2. Подсчёт проблем качества ----------
def count_wrong(d):
    """Ошибочные значения по столбцам."""
    pages = pd.to_numeric(d["pages"], errors="coerce")
    words = pd.to_numeric(d["word_count"], errors="coerce")
    ocr = pd.to_numeric(d["ocr_confidence"], errors="coerce")
    dates = pd.to_datetime(d["upload_date"], format="%Y-%m-%d", errors="coerce")
    bad_cat = ((d["doc_type"].notna() & ~d["doc_type"].isin(DOC_TYPES)).sum()
               + (d["language"].notna() & ~d["language"].isin(["ru", "en"])).sum())
    return {
        "pages <= 0": int((pages <= 0).sum()),
        "word_count <= 0": int((words <= 0).sum()),
        "ocr_confidence вне [0, 1]": int(((ocr < 0) | (ocr > 1)).sum()),
        "неверный формат даты": int((d["upload_date"].notna() & dates.isna()).sum()),
        "некорректные категории (регистр/пробелы)": int(bad_cat),
    }


def count_outliers(d):
    """Выбросы: значения выше допустимых границ."""
    return {c: int((pd.to_numeric(d[c], errors="coerce") > lim).sum())
            for c, lim in MAX_LIMITS.items()}


def quality_report(d):
    """Сводный Data Quality Report."""
    wrong, out = count_wrong(d), count_outliers(d)
    rep = {"rows": len(d), "missing": int(d.isna().sum().sum()),
           "duplicates": int(d.duplicated().sum()),
           "wrong": sum(wrong.values()), "outliers": sum(out.values())}
    return rep, wrong, out


# ---------- 3. Data Pipeline ----------
def load(path):
    """Data Collection: чтение CSV."""
    return pd.read_csv(path)


def validate(d):
    """Validation: проверка обязательных столбцов."""
    assert REQUIRED_COLUMNS.issubset(d.columns), "Отсутствуют обязательные столбцы"
    return d


def clean(d):
    """Cleaning: дубликаты, категории, типы, ошибки, выбросы, пропуски."""
    d = d.drop_duplicates().copy()

    # категории: убрать пробелы и регистр
    d["doc_type"] = d["doc_type"].str.strip().str.lower().fillna("unknown")
    d["language"] = d["language"].str.strip().str.lower()
    d["language"] = d["language"].fillna(d["language"].mode()[0])

    # типы данных
    d["upload_date"] = pd.to_datetime(d["upload_date"], format="%Y-%m-%d", errors="coerce")

    # ошибочные значения и выбросы -> NaN
    d.loc[d["pages"] <= 0, "pages"] = np.nan
    d.loc[d["word_count"] <= 0, "word_count"] = np.nan
    d.loc[(d["ocr_confidence"] < 0) | (d["ocr_confidence"] > 1), "ocr_confidence"] = np.nan
    for c, lim in MAX_LIMITS.items():
        d.loc[d[c] > lim, c] = np.nan

    # строки без корректной даты загрузки удаляем
    d = d.dropna(subset=["upload_date"])

    # pages и word_count заполняем друг через друга
    wpp = (d["word_count"] / d["pages"]).median()
    d["word_count"] = d["word_count"].fillna(d["pages"] * wpp)
    d["pages"] = d["pages"].fillna(d["word_count"] / wpp)

    # остальные пропуски: медиана по типу документа
    for c in MAX_LIMITS:
        d[c] = d[c].fillna(d.groupby("doc_type")[c].transform("median"))
        d[c] = d[c].fillna(d[c].median())

    # OCR: у нескановых файлов 1.0, у сканов - медиана по сканам
    med_scan = d.loc[d["is_scanned"], "ocr_confidence"].median()
    fill = pd.Series(np.where(d["is_scanned"], med_scan, 1.0), index=d.index)
    d["ocr_confidence"] = d["ocr_confidence"].fillna(fill)

    d["pages"] = d["pages"].round().astype(int)
    d["word_count"] = d["word_count"].round().astype(int)
    return d.reset_index(drop=True)


def transform(d):
    """Transformation: новые признаки."""
    d = d.copy()
    d["words_per_page"] = (d["word_count"] / d["pages"]).round(1)
    d["upload_month"] = d["upload_date"].dt.to_period("M").astype(str)
    d["is_long_doc"] = d["pages"] > 20
    d["low_ocr"] = d["ocr_confidence"] < 0.85
    return d


def run_pipeline(path, out_path="prepared_dataset.csv"):
    """Полный pipeline: Source -> Collection -> Validation -> Cleaning -> Transformation -> Prepared Dataset."""
    d = validate(load(path))
    d = transform(clean(d))
    d.to_csv(out_path, index=False)
    return d


# ---------- 4. Основной сценарий ----------
def main(src="docsum_dataset.csv", dst="prepared_dataset.csv"):
    raw = load(src)
    profile(raw)

    before, wrong_b, out_b = quality_report(raw)
    print("\nДО очистки:", before, wrong_b, out_b, sep="\n")

    prepared = run_pipeline(src, dst)

    after, wrong_a, out_a = quality_report(prepared)
    print("\nПОСЛЕ очистки:", after, wrong_a, out_a, sep="\n")

    assert prepared.isna().sum().sum() == 0 and prepared.duplicated().sum() == 0
    print(prepared.describe().round(1))
    return prepared


if __name__ == "__main__":
    main(*sys.argv[1:3])
