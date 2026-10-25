"""Observation ensembles preserve equal weights, seed identity and native results."""
import numpy as np
import pytest
from mojosteps import Forecast, ForecastConfig
from mojosteps.synthetic import rain_cells


def stub(monkeypatch):
    engine = object.__new__(Forecast)
    engine._config = ForecastConfig(size=64)
    engine.backend = "cpu"
    calls = []
    def forecast(history, velocity, leads, **options):
        calls.append(options)
        return np.full((options["members"], leads, 64, 64), len(calls), dtype=float)
    monkeypatch.setattr(engine, "forecast", forecast)
    return engine, calls


def test_equal_scenario_weights_and_distinct_repeatable_streams(monkeypatch):
    engine, calls = stub(monkeypatch)
    source, motion = np.zeros((2, 3, 64, 64)), np.zeros((2, 64, 64), np.float32)
    actual = engine.forecast_scenarios(source, motion, 2, members=6, seed=123)
    np.testing.assert_array_equal(actual[:, 0, 0, 0], [1, 1, 1, 2, 2, 2])
    assert [c["seed"] for c in calls] == np.random.SeedSequence(123).generate_state(2).tolist()
    assert all(c["members"] == 3 for c in calls)


@pytest.mark.parametrize("change", ["empty", "nondivisible", "nan", "complex", "velocity", "shape"])
def test_invalid_scenarios_fail_before_any_native_call(monkeypatch, change):
    engine, calls = stub(monkeypatch)
    source, motion, members = np.zeros((2, 3, 64, 64)), np.zeros((2, 64, 64), np.float32), 4
    if change == "empty": source = source[:0]
    elif change == "nondivisible": members = 3
    elif change == "nan": source[-1, -1, -1, -1] = np.nan
    elif change == "complex": source = source.astype(complex)
    elif change == "velocity": motion = motion.astype(int)
    else: source = source[:, :, :, :10]
    with pytest.raises(ValueError):
        engine.forecast_scenarios(source, motion, 2, members=members)
    assert not calls


def test_scenario_failure_is_not_dropped_or_reweighted(monkeypatch):
    engine, calls = stub(monkeypatch)
    def failure(*args, **kwargs): raise RuntimeError("native degenerate model")
    monkeypatch.setattr(engine, "forecast", failure)
    with pytest.raises(RuntimeError, match="input scenario 1/2"):
        engine.forecast_scenarios(np.zeros((2, 3, 64, 64)), np.zeros((2, 64, 64), np.float32), 1, members=4)


def test_native_scenario_arrays_match_explicit_calls(engine):
    config = ForecastConfig(size=64)
    history, velocity = rain_cells(size=64)
    other = np.where(history >= 10, history * .9, -10)
    scenarios = np.array([history, other])
    seeds = np.random.SeedSequence(123).generate_state(2)
    actual = engine.forecast_scenarios(scenarios, velocity, 2, members=4, seed=123, config=config)
    expected = np.concatenate([engine.forecast(h, velocity, 2, members=2, seed=int(s), config=config)
                               for h, s in zip(scenarios, seeds)])
    np.testing.assert_array_equal(actual, expected)
    single = engine.forecast_scenarios(scenarios[:1], velocity, 2, members=4, seed=123, config=config)
    direct = engine.forecast(history, velocity, 2, members=4, seed=123, config=config)
    np.testing.assert_array_equal(single, direct)
