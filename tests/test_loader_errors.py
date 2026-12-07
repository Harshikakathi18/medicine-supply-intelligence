"""Edge-case tests for data/loader.py: every kind of bad upload must give a clear error, never a crash."""

import pandas as pd
import pytest

from data import loader
from data.generator import generate_all_data

KEYS = ["facilities", "medicines", "inventory_batches", "daily_consumption", "pending_orders"]
CORE_KEYS = KEYS[:4]
_SAMPLE = generate_all_data(output_dir=None, seed=42)

REQUIRED = {
    "facilities": ["facility_id", "facility_name", "facility_type", "region", "latitude", "longitude"],
    "medicines": [
        "medicine_id",
        "medicine_name",
        "category",
        "cold_chain_required",
        "unit_cost_inr",
        "criticality",
        "supplier_lead_time_days",
        "min_order_qty",
    ],
    "inventory_batches": [
        "batch_id",
        "facility_id",
        "medicine_id",
        "quantity_on_hand",
        "received_date",
        "expiry_date",
    ],
    "daily_consumption": ["date", "facility_id", "medicine_id", "units_dispensed"],
    "pending_orders": ["order_id", "facility_id", "medicine_id", "quantity_ordered", "expected_arrival_date"],
}


class FakeUpload:
    """Stands in for Streamlit's UploadedFile."""

    def __init__(self, data: bytes) -> None:
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def base() -> dict[str, pd.DataFrame]:
    """A fresh, valid copy of the sample data."""
    return {k: _SAMPLE[k].copy().reset_index(drop=True) for k in KEYS}


def run(datasets: dict[str, pd.DataFrame]):
    """Validate and check the return shape (it must never raise)."""
    cleaned, errors, warnings = loader.validate_datasets(datasets)
    assert isinstance(errors, list)
    assert isinstance(warnings, list)
    return cleaned, errors, warnings


def upload_all() -> dict[str, FakeUpload]:
    return {k: FakeUpload(_SAMPLE[k].to_csv(index=False).encode("utf-8")) for k in KEYS}


def test_sample_data_is_valid():
    cleaned, errors, _ = run(base())
    assert errors == []
    assert set(CORE_KEYS) <= set(cleaned)


@pytest.mark.parametrize(
    ("file_key", "column"),
    [(k, c) for k, cols in REQUIRED.items() for c in cols],
)
def test_missing_required_column_is_reported(file_key, column):
    data = base()
    data[file_key] = data[file_key].drop(columns=[column])
    _, errors, _ = run(data)
    assert errors, f"dropping {file_key}.{column} should be an error"


@pytest.mark.parametrize("file_key", CORE_KEYS)
def test_missing_core_file_is_reported(file_key):
    data = base()
    data.pop(file_key)
    _, errors, _ = run(data)
    assert errors


def test_pending_orders_file_is_optional():
    data = base()
    data.pop("pending_orders")
    _, errors, _ = run(data)
    assert errors == []


@pytest.mark.parametrize(
    ("file_key", "column"),
    [
        ("inventory_batches", "expiry_date"),
        ("inventory_batches", "received_date"),
        ("daily_consumption", "date"),
        ("pending_orders", "expected_arrival_date"),
    ],
)
def test_unparseable_date_is_reported(file_key, column):
    data = base()
    frame = data[file_key]
    frame[column] = frame[column].astype(str)
    frame.loc[0, column] = "not-a-date"
    _, errors, _ = run(data)
    assert errors


@pytest.mark.parametrize(
    ("file_key", "column", "value"),
    [
        ("inventory_batches", "quantity_on_hand", -5),
        ("daily_consumption", "units_dispensed", -1),
        ("pending_orders", "quantity_ordered", -3),
    ],
)
def test_negative_quantity_is_reported(file_key, column, value):
    data = base()
    data[file_key].loc[0, column] = value
    _, errors, _ = run(data)
    assert errors


@pytest.mark.parametrize(
    ("file_key", "column"),
    [
        ("inventory_batches", "quantity_on_hand"),
        ("daily_consumption", "units_dispensed"),
        ("pending_orders", "quantity_ordered"),
    ],
)
def test_non_numeric_quantity_is_reported(file_key, column):
    data = base()
    frame = data[file_key]
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = "abc"
    _, errors, _ = run(data)
    assert errors


@pytest.mark.parametrize(
    ("file_key", "column"),
    [
        ("facilities", "facility_id"),
        ("medicines", "medicine_id"),
        ("inventory_batches", "batch_id"),
        ("pending_orders", "order_id"),
    ],
)
def test_duplicate_id_is_reported(file_key, column):
    data = base()
    frame = data[file_key]
    frame.loc[1, column] = frame.loc[0, column]
    _, errors, _ = run(data)
    assert errors


@pytest.mark.parametrize(
    ("file_key", "column", "bad_value"),
    [
        ("inventory_batches", "facility_id", "FAC-ZZZ"),
        ("inventory_batches", "medicine_id", "MED-ZZZ"),
        ("daily_consumption", "facility_id", "FAC-ZZZ"),
        ("daily_consumption", "medicine_id", "MED-ZZZ"),
        ("pending_orders", "facility_id", "FAC-ZZZ"),
        ("pending_orders", "medicine_id", "MED-ZZZ"),
    ],
)
def test_unknown_reference_is_reported(file_key, column, bad_value):
    data = base()
    data[file_key].loc[0, column] = bad_value
    _, errors, _ = run(data)
    assert errors


def test_expiry_before_received_is_reported():
    data = base()
    inv = data["inventory_batches"]
    inv["received_date"] = pd.to_datetime(inv["received_date"])
    inv["expiry_date"] = pd.to_datetime(inv["expiry_date"])
    inv.loc[0, "expiry_date"] = inv.loc[0, "received_date"] - pd.Timedelta(days=1)
    _, errors, _ = run(data)
    assert errors


@pytest.mark.parametrize(("column", "value"), [("latitude", 999.0), ("longitude", -999.0)])
def test_out_of_range_coordinates_are_reported(column, value):
    data = base()
    data["facilities"].loc[0, column] = value
    _, errors, _ = run(data)
    assert errors


def test_odd_cold_chain_value_is_handled():
    data = base()
    med = data["medicines"]
    med["cold_chain_required"] = med["cold_chain_required"].astype(object)
    med.loc[0, "cold_chain_required"] = "maybe"
    run(data)


@pytest.mark.parametrize(("truthy", "falsy"), [("yes", "no"), ("true", "false"), (1, 0)])
def test_cold_chain_synonyms_are_handled(truthy, falsy):
    data = base()
    med = data["medicines"]
    med["cold_chain_required"] = [truthy if i % 2 == 0 else falsy for i in range(len(med))]
    run(data)


def test_short_history_produces_a_warning():
    data = base()
    cons = data["daily_consumption"]
    first = cons.iloc[0]
    pair = (cons["facility_id"] == first["facility_id"]) & (cons["medicine_id"] == first["medicine_id"])
    data["daily_consumption"] = pd.concat([cons[~pair], cons[pair].head(5)], ignore_index=True)
    _, _, warnings = run(data)
    assert warnings


@pytest.mark.parametrize("file_key", KEYS)
def test_empty_file_is_handled(file_key):
    data = base()
    data[file_key] = data[file_key].iloc[0:0]
    run(data)


def test_missing_values_are_handled():
    data = base()
    inv = data["inventory_batches"]
    inv["quantity_on_hand"] = inv["quantity_on_hand"].astype(float)
    inv.loc[0, "quantity_on_hand"] = float("nan")
    run(data)


def test_upload_round_trip_is_valid():
    datasets, errors, _ = loader.load_uploaded_csvs(upload_all())
    assert errors == []
    assert set(CORE_KEYS) <= set(datasets)


def test_upload_over_size_limit_is_rejected():
    datasets, errors, _ = loader.load_uploaded_csvs(upload_all(), max_bytes=10)
    assert datasets == {}
    assert errors


def test_upload_empty_file_is_rejected():
    uploads = upload_all()
    uploads["facilities"] = FakeUpload(b"")
    datasets, errors, _ = loader.load_uploaded_csvs(uploads)
    assert datasets == {}
    assert errors


def test_upload_bad_encoding_is_rejected():
    uploads = upload_all()
    uploads["medicines"] = FakeUpload(b"\xff\xfe\xfa\n\xff\xfe\n")
    datasets, errors, _ = loader.load_uploaded_csvs(uploads)
    assert datasets == {}
    assert errors


def test_partial_upload_is_reported():
    datasets, errors, _ = loader.load_uploaded_csvs({"facilities": upload_all()["facilities"]})
    assert errors or datasets == {}
