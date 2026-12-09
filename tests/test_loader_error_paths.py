"""Error-path tests for data.loader: validation branches and upload limits."""

from __future__ import annotations

import pandas as pd
import pytest

from data.loader import (
    _parse_bool_value,
    _parse_dates,
    compute_datasets_hash,
    load_uploaded_csvs,
    validate_datasets,
)

FAC = {
    "facility_id": "F1",
    "facility_name": "Clinic",
    "facility_type": "Clinic",
    "region": "North",
    "latitude": 28.5,
    "longitude": 77.1,
}
MED = {
    "medicine_id": "M1",
    "medicine_name": "Paracetamol",
    "category": "Analgesic",
    "cold_chain_required": "no",
    "unit_cost_inr": 2.5,
    "criticality": "High",
    "supplier_lead_time_days": 7,
    "min_order_qty": 10,
}
INV = {
    "batch_id": "B1",
    "facility_id": "F1",
    "medicine_id": "M1",
    "quantity_on_hand": 100,
    "received_date": "2026-01-01",
    "expiry_date": "2027-01-01",
}
CONS = {
    "date": "2026-01-01",
    "facility_id": "F1",
    "medicine_id": "M1",
    "units_dispensed": 5,
}
PO = {
    "order_id": "PO1",
    "facility_id": "F1",
    "medicine_id": "M1",
    "quantity_ordered": 50,
    "expected_arrival_date": "2026-02-01",
}


def _df(base, *rows):
    rows = rows or ({},)
    return pd.DataFrame([{**base, **r} for r in rows])


def _datasets(**replace):
    ds = {
        "facilities": _df(FAC),
        "medicines": _df(MED),
        "inventory_batches": _df(INV),
        "daily_consumption": _df(CONS),
        "pending_orders": _df(PO),
    }
    ds.update(replace)
    return ds


def _has(items, text):
    return any(text in item for item in items)


def test_valid_datasets_pass():
    cleaned, errors, _ = validate_datasets(_datasets())
    assert errors == []
    assert set(cleaned) == {
        "facilities",
        "medicines",
        "inventory_batches",
        "daily_consumption",
        "pending_orders",
    }


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        (2, None),
        ("YES", True),
        (" n ", False),
        ("maybe", None),
        (None, None),
        (float("nan"), None),
    ],
)
def test_parse_bool_value(value, expected):
    assert _parse_bool_value(value) is expected


def test_parse_dates_handles_garbage_and_blanks():
    parsed = _parse_dates(pd.Series(["2026-01-05", "garbage", None]))
    assert parsed.iloc[0] == pd.Timestamp("2026-01-05")
    assert parsed.iloc[1:].isna().all()


def test_dataset_hash_is_stable_and_sensitive():
    a = _datasets()
    b = _datasets()
    assert compute_datasets_hash(a) == compute_datasets_hash(b)
    b["facilities"] = _df(FAC, {"facility_name": "Other"})
    assert compute_datasets_hash(a) != compute_datasets_hash(b)
    assert compute_datasets_hash({})


@pytest.mark.parametrize(
    ("table", "base"),
    [
        ("facilities", FAC),
        ("medicines", MED),
        ("inventory_batches", INV),
        ("daily_consumption", CONS),
    ],
)
def test_required_table_problems(table, base):
    _, errors, _ = validate_datasets(_datasets(**{table: None}))
    assert _has(errors, "is required")

    last_col = list(base)[-1]
    _, errors, _ = validate_datasets(
        _datasets(**{table: _df(base).drop(columns=[last_col])})
    )
    assert _has(errors, "missing required column")

    _, errors, _ = validate_datasets(
        _datasets(**{table: pd.DataFrame(columns=list(base))})
    )
    assert _has(errors, "0 rows")


def test_pending_orders_optional_paths():
    _, errors, warnings = validate_datasets(_datasets(pending_orders=None))
    assert errors == []
    assert _has(warnings, "not provided")

    cleaned, errors, _ = validate_datasets(
        _datasets(pending_orders=pd.DataFrame(columns=list(PO)))
    )
    assert errors == []
    assert cleaned["pending_orders"].empty

    _, errors, _ = validate_datasets(
        _datasets(pending_orders=_df(PO).drop(columns=["quantity_ordered"]))
    )
    assert _has(errors, "missing required column")


ROW_ERROR_CASES = [
    ("facilities", FAC, [{"facility_id": ""}], "facility_id is blank"),
    ("facilities", FAC, [{}, {}], "duplicate facility_id"),
    ("facilities", FAC, [{"facility_name": " "}], "must be non-empty"),
    ("facilities", FAC, [{"latitude": 95}], "invalid latitude"),
    ("facilities", FAC, [{"latitude": "abc"}], "invalid latitude"),
    ("facilities", FAC, [{"longitude": 200}], "invalid longitude"),
    ("facilities", FAC, [{"storage_capacity_units": -5}], "storage_capacity_units"),
    ("medicines", MED, [{"medicine_id": ""}], "medicine_id is blank"),
    ("medicines", MED, [{}, {}], "duplicate medicine_id"),
    ("medicines", MED, [{"category": ""}], "must be non-empty"),
    ("medicines", MED, [{"cold_chain_required": "maybe"}], "invalid cold_chain_required"),
    ("medicines", MED, [{"unit_cost_inr": -1}], "unit_cost_inr"),
    ("medicines", MED, [{"supplier_lead_time_days": 0}], "supplier_lead_time_days"),
    ("medicines", MED, [{"min_order_qty": 0}], "min_order_qty"),
    ("medicines", MED, [{"shelf_life_days": 0}], "shelf_life_days"),
    ("inventory_batches", INV, [{"batch_id": ""}], "batch_id is blank"),
    ("inventory_batches", INV, [{}, {}], "duplicate batch_id"),
    ("inventory_batches", INV, [{"facility_id": "FX"}], "unknown facility_id"),
    ("inventory_batches", INV, [{"medicine_id": "MX"}], "unknown medicine_id"),
    ("inventory_batches", INV, [{"quantity_on_hand": -1}], "quantity_on_hand"),
    ("inventory_batches", INV, [{"received_date": "nope"}], "invalid received_date"),
    ("inventory_batches", INV, [{"expiry_date": "nope"}], "invalid expiry_date"),
    (
        "inventory_batches",
        INV,
        [{"received_date": "2026-06-01", "expiry_date": "2026-01-01"}],
        "is before received_date",
    ),
    ("daily_consumption", CONS, [{"date": "nope"}, {}], "invalid date"),
    ("daily_consumption", CONS, [{"facility_id": "FX"}, {}], "unknown facility_id"),
    ("daily_consumption", CONS, [{"medicine_id": "MX"}, {}], "unknown medicine_id"),
    ("daily_consumption", CONS, [{"units_dispensed": -3}, {}], "cannot be negative"),
    ("pending_orders", PO, [{"order_id": ""}], "order_id is blank"),
    ("pending_orders", PO, [{}, {}], "duplicate order_id"),
    ("pending_orders", PO, [{"facility_id": "FX"}], "unknown facility_id"),
    ("pending_orders", PO, [{"medicine_id": "MX"}], "unknown medicine_id"),
    ("pending_orders", PO, [{"quantity_ordered": 0}], "must be greater than 0"),
    (
        "pending_orders",
        PO,
        [{"expected_arrival_date": "nope"}],
        "invalid expected_arrival_date",
    ),
]


@pytest.mark.parametrize(("table", "base", "rows", "expected"), ROW_ERROR_CASES)
def test_row_level_errors(table, base, rows, expected):
    cleaned, errors, _ = validate_datasets(_datasets(**{table: _df(base, *rows)}))
    assert cleaned == {}
    assert _has(errors, expected)


def test_optional_columns_get_defaults():
    cleaned, errors, _ = validate_datasets(_datasets())
    assert errors == []
    assert cleaned["facilities"].loc[0, "storage_capacity_units"] == 10000
    assert cleaned["medicines"].loc[0, "unit"] == "units"
    assert cleaned["medicines"].loc[0, "shelf_life_days"] == 365
    assert cleaned["inventory_batches"].loc[0, "lot_number"] == "LOT-B1"
    assert cleaned["pending_orders"].loc[0, "status"] == "Confirmed"


def test_supplied_optional_values_are_kept_or_defaulted():
    ds = _datasets(
        facilities=_df(
            FAC,
            {"storage_capacity_units": float("nan")},
            {"facility_id": "F2", "storage_capacity_units": 500},
        ),
        medicines=_df(MED, {"unit": " ", "shelf_life_days": float("nan")}),
        inventory_batches=_df(
            INV,
            {"lot_number": "L9"},
            {"batch_id": "B2", "lot_number": " "},
        ),
        pending_orders=_df(
            PO,
            {"status": " "},
            {"order_id": "PO2", "status": "Shipped"},
        ),
    )
    cleaned, errors, _ = validate_datasets(ds)
    assert errors == []
    assert list(cleaned["facilities"]["storage_capacity_units"]) == [10000, 500]
    assert cleaned["medicines"].loc[0, "unit"] == "units"
    assert cleaned["medicines"].loc[0, "shelf_life_days"] == 365
    assert list(cleaned["inventory_batches"]["lot_number"]) == ["L9", "LOT-B2"]
    assert list(cleaned["pending_orders"]["status"]) == ["Confirmed", "Shipped"]


def test_short_history_warning():
    _, errors, warnings = validate_datasets(_datasets())
    assert errors == []
    assert _has(warnings, "fewer than 14 days")


class _Upload:
    def __init__(self, data: bytes):
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


def _csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def test_upload_happy_path():
    files = {
        name: _Upload(_csv(df))
        for name, df in _datasets().items()
        if name != "pending_orders"
    }
    cleaned, errors, warnings = load_uploaded_csvs(files)
    assert errors == []
    assert len(cleaned) == 5
    assert _has(warnings, "not provided")


def test_upload_size_limit():
    _, errors, _ = load_uploaded_csvs({"facilities": _Upload(b"a,b\n1,2\n")}, max_bytes=1)
    assert _has(errors, "size limit")


def test_upload_empty_file():
    _, errors, _ = load_uploaded_csvs({"facilities": _Upload(b"")})
    assert _has(errors, "could not be parsed")


def test_upload_bad_encoding():
    _, errors, _ = load_uploaded_csvs({"facilities": _Upload(b"a,b\n\xff\xfe,1\n")})
    assert _has(errors, "could not be parsed")


def test_upload_row_limit(monkeypatch):
    monkeypatch.setattr("data.loader.MAX_ROWS_PER_FILE", 1)
    _, errors, _ = load_uploaded_csvs({"facilities": _Upload(b"a,b\n1,2\n3,4\n")})
    assert _has(errors, "row limit")


def test_upload_column_limit(monkeypatch):
    monkeypatch.setattr("data.loader.MAX_COLUMNS_PER_FILE", 1)
    _, errors, _ = load_uploaded_csvs({"facilities": _Upload(b"a,b\n1,2\n")})
    assert _has(errors, "column limit")
