import pandas as pd
from src.monitoring import population_stability_index, compare_feature_distributions

def test_psi_same_distribution_is_near_zero():
    values = pd.Series(range(1000))
    assert population_stability_index(values, values) < 1e-8

def test_drift_comparison_returns_feature_rows():
    ref = pd.DataFrame({"V1": range(1000), "Amount": range(1000)})
    current = pd.DataFrame({"V1": range(1000), "Amount": range(1000)})
    result = compare_feature_distributions(ref, current, ["V1", "Amount"])
    assert set(result["feature"]) == {"V1", "Amount"}
