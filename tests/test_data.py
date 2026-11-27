import pandas as pd
import pytest

import src.data as data


def test_preprocess_normalizes_schema_and_gender(tmp_path, monkeypatch):
    raw_path = tmp_path / "Mall_Customers.csv"
    processed_path = tmp_path / "processed.csv"
    pd.DataFrame(
        {
            "CustomerID": [1, 2],
            "Gender": [" Male ", "Female"],
            "Age": [19, 23],
            "Annual Income (k$)": [15, 16],
            "Spending Score (1-100)": [39, 77],
        }
    ).to_csv(raw_path, index=False)
    monkeypatch.setattr(data, "RAW_DATA_PATH", raw_path)
    monkeypatch.setattr(data, "PROCESSED_DATA_PATH", processed_path)

    result = data.preprocess_data()

    assert result.columns.tolist() == [
        "gender",
        "age",
        "annual_income_k",
        "spending_score",
    ]
    assert result["gender"].tolist() == [1, 0]
    assert processed_path.exists()


def test_preprocess_rejects_unknown_gender(tmp_path, monkeypatch):
    raw_path = tmp_path / "Mall_Customers.csv"
    pd.DataFrame(
        {
            "Gender": ["Other"],
            "Age": [19],
            "Annual Income (k$)": [15],
            "Spending Score (1-100)": [39],
        }
    ).to_csv(raw_path, index=False)
    monkeypatch.setattr(data, "RAW_DATA_PATH", raw_path)
    monkeypatch.setattr(data, "PROCESSED_DATA_PATH", tmp_path / "processed.csv")

    with pytest.raises(ValueError, match="Male o Female"):
        data.preprocess_data()
