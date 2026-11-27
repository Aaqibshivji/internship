"""Unit tests for the missingness injectors and the study pipeline.  Run: python test_missingness.py  (or pytest)"""
import numpy as np, pandas as pd
from datalens.make_complete_data import make_complete
from datalens.impute import apply_missingness, calibrated_probs, diagnostics, MECHANISMS, TARGET_COLS, DRIVERS
from scripts.run_missing_study import make_imputer, ScaledKNN, STRATEGIES, FEATURES

DF = make_complete(n=4000, seed=1)

def test_complete_dataset_has_no_missing():
    assert DF.isna().sum().sum() == 0

def test_rates_are_calibrated():
    for mech in MECHANISMS:
        for rate in (0.1, 0.3, 0.5):
            _, masks = apply_missingness(DF, mech, rate, seed=0)
            assert abs(masks.to_numpy().mean() - rate) < 0.03, (mech, rate)

def test_calibration_exact_on_probabilities():
    p = calibrated_probs(DF["income"].to_numpy(float), 0.3)
    assert abs(p.mean() - 0.3) < 1e-6

def test_mcar_is_unrelated_to_everything():
    _, masks = apply_missingness(DF, "MCAR", 0.3, seed=0)
    d = diagnostics(DF, masks)
    assert d.own_value_diff.abs().max() < 0.15 and d.driver_diff.abs().max() < 0.15

def test_mar_depends_on_observed_driver():
    _, masks = apply_missingness(DF, "MAR", 0.3, seed=0)
    assert diagnostics(DF, masks).driver_diff.abs().min() > 0.8

def test_mnar_depends_on_own_value():
    _, masks = apply_missingness(DF, "MNAR", 0.3, seed=0)
    assert diagnostics(DF, masks).own_value_diff.min() > 0.8

def test_only_target_columns_get_missing_and_drivers_stay_observed():
    for mech in MECHANISMS:
        out, _ = apply_missingness(DF, mech, 0.5, seed=0)
        assert set(out.columns[out.isna().any()]) <= set(TARGET_COLS)
        assert not out[list(DRIVERS.values())].isna().any().any() and not out["annual_spend"].isna().any()

def test_injection_is_deterministic_and_seed_dependent():
    a, _ = apply_missingness(DF, "MAR", 0.3, seed=3); b, _ = apply_missingness(DF, "MAR", 0.3, seed=3)
    c, _ = apply_missingness(DF, "MAR", 0.3, seed=4)
    assert a.equals(b) and not a.equals(c)

def test_all_imputers_remove_every_nan_and_fit_on_train_only():
    X, _ = apply_missingness(DF[FEATURES], "MAR", 0.3, seed=0); X = X.to_numpy(float)
    for s in STRATEGIES:
        imp = make_imputer(s, 0).fit(X[:3000])
        assert not np.isnan(imp.transform(X[3000:])).any(), s
    train_mean = np.nanmean(X[:3000, 1]); full_mean = np.nanmean(X[:, 1])
    out = make_imputer("mean", 0).fit(X[:3000]).transform(X[3000:])
    nan_rows = np.isnan(X[3000:, 1])
    assert np.allclose(out[nan_rows, 1], train_mean) and not np.isclose(train_mean, full_mean)   # test rows get TRAIN statistics

if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t(); print("PASS", t.__name__)
    print(f"\nAll {len(tests)} tests passed")
