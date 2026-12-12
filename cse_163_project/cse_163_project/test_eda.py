# Sahana Ganesan
# CSE 163 AB - Autumn 2026
# Tests for the NHANES EDA project
# This file checks that the data-cleaning function removes
# missing and invalid responses correctly.

import pandas as pd
from eda import clean_data
from modeling import evaluate_model


def test_clean_data():
    """
    Tests whether cleaning removes younger participants,
    missing scores, and invalid sleep responses.
    """
    # Include valid rows, a younger adult, and invalid or missing responses.
    data = pd.DataFrame({
        "RIDAGEYR": [65, 72, 55, 68, 75],
        "SLD010H": [7, 99, 8, 6, 5],
        "PAQ650": [1, 2, 1, 2, 1],
        "CFDDS": [50, 40, 60, None, 55]
    })

    result = clean_data(data)

    # Only the two adults with complete, valid responses should remain.
    assert len(result) == 2
    assert result["RIDAGEYR"].min() >= 60
    assert result["SLD010H"].isna().sum() == 0
    assert result["CFDDS"].isna().sum() == 0
    assert result["PAQ650"].isna().sum() == 0
    assert 99 not in result["SLD010H"].values
    assert result["CFDDS"].tolist() == [50, 55]


def test_evaluate_model():
    """
    Checks the error metrics using scores with known differences.
    """
    actual = [10, 20, 30]
    predicted = [12, 18, 32]
    results = evaluate_model(actual, predicted)

    assert results["MAE"] == 2
    assert results["RMSE"] == 2
    assert abs(results["R2"] - 0.94) < 0.000001


def main():
    """
    Runs the data-cleaning and model evaluation tests.
    """
    test_clean_data()
    test_evaluate_model()
    print("All tests passed!")


if __name__ == "__main__":
    main()
