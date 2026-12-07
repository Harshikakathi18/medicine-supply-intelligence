"""Regression tests for the vectorised consumption validator in data/loader.py."""

import time

import pandas as pd

from data import loader
from data.generator import generate_all_data

_SAMPLE = generate_all_data(output_dir=None, seed=42)
FAC = set(_SAMPLE["facilities"]["facility_id"])
MED = set(_SAMPLE["medicines"]["medicine_id"])


def _consumption(rows: int | None = None) -> pd.DataFrame:
    df = _SAMPLE["daily_consumption"].copy().reset_index(drop=True)
    return df if rows is None else df.head(rows).copy()


def test_large_consumption_file_validates_quickly():
    big = pd.concat([_consumption()] * 10, ignore_index=True)
    start = time.perf_counter()
    cleaned, errors, _ = loader._validate_consumption(big, FAC, MED)
    elapsed = time.perf_counter() - start
    assert errors == []
    assert len(cleaned) == len(big)
    assert elapsed < 15, f"validating {len(big):,} rows took {elapsed:.1f}s"


def test_error_rows_are_numbered_and_reported_in_order():
    df = _consumption(10)
    df["date"] = df["date"].astype(str)
    df.loc[2, "date"] = "not-a-date"
    df.loc[5, "units_dispensed"] = -4
    cleaned, errors, _ = loader._validate_consumption(df, FAC, MED)
    assert len(errors) == 2
    assert f"row {loader._row_num(2)}" in errors[0]
    assert "invalid date" in errors[0]
    assert f"row {loader._row_num(5)}" in errors[1]
    assert "units_dispensed" in errors[1]
    assert len(cleaned) == 8


def test_mixed_date_formats_are_accepted():
    df = _consumption(10)
    df["date"] = df["date"].astype(str)
    df.loc[1, "date"] = "02/10/2026"
    cleaned, errors, _ = loader._validate_consumption(df, FAC, MED)
    assert errors == []
    assert len(cleaned) == 10


def test_datetime_column_is_accepted():
    df = _consumption(10)
    df["date"] = pd.to_datetime(df["date"])
    cleaned, errors, _ = loader._validate_consumption(df, FAC, MED)
    assert errors == []
    assert list(cleaned.columns) == ["date", "facility_id", "medicine_id", "units_dispensed"]


def test_ids_with_spaces_are_cleaned():
    df = _consumption(10)
    df["facility_id"] = " " + df["facility_id"].astype(str) + " "
    cleaned, errors, _ = loader._validate_consumption(df, FAC, MED)
    assert errors == []
    assert cleaned["facility_id"].str.strip().eq(cleaned["facility_id"]).all()
