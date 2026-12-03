"""GPR.predict reuses one cached GPflow posterior across calls (issue #276)."""

import pickle

import numpy as np
import pandas as pd
import pytest

gpflow = pytest.importorskip("gpflow")

from historymatching.emulators.gpr import GPR


def _trained_emulator():
    rng = np.random.default_rng(0)
    x = rng.uniform(0.0, 1.0, size=(60, 2))
    y = np.sin(x @ np.array([1.0, 2.0])) + 0.1 * rng.normal(size=60)
    emulator = GPR(pd.DataFrame(x, columns=["a", "b"]), pd.DataFrame({"f": y}), test_fraction=0.1)
    emulator.train()
    x_new = pd.DataFrame(rng.uniform(0.0, 1.0, size=(50, 2)), columns=["a", "b"])
    return emulator, x_new


def _uncached_reference(emulator, x_new):
    """Latent and observation moments from GPflow's uncached predict_f / predict_y, un-standardized."""
    x_gpf = emulator._normalize_x(x_new)
    f_mean, f_var = emulator.model.predict_f(x_gpf, full_cov=False)
    y_mean, y_var = emulator.model.predict_y(x_gpf)
    ys, ym = emulator._y_std, emulator._y_mean
    return (
        f_mean.numpy().ravel() * ys + ym,
        f_var.numpy().ravel() * ys ** 2,
        y_mean.numpy().ravel() * ys + ym,
        y_var.numpy().ravel() * ys ** 2,
    )


def test_predict_does_not_refactorize_the_training_covariance(monkeypatch):
    emulator, x_new = _trained_emulator()
    emulator.predict(x_new)  # first call may build the posterior

    def fail(*args, **kwargs):
        raise AssertionError("predict refactorized the training covariance")

    monkeypatch.setattr(emulator.model, "predict_f", fail)
    monkeypatch.setattr(emulator.model, "predict_y", fail)
    emulator.predict(x_new)


def test_cached_predict_matches_gpflow_predict_y():
    emulator, x_new = _trained_emulator()
    f_mean, f_var, y_mean, y_var = _uncached_reference(emulator, x_new)
    for _ in range(2):  # first call builds the posterior, second reuses it
        result = emulator.predict(x_new)
        np.testing.assert_allclose(np.asarray(result.get_mean()).ravel(), y_mean, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(result.get_additional_data()["f_var"].to_numpy(), f_var, rtol=1e-6, atol=1e-12)
        y_std = (result.get_additional_data()["ci_obs_high"] - result.get_additional_data()["ci_obs_low"]).to_numpy() / (2 * 1.96)
        np.testing.assert_allclose(y_std ** 2, y_var, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(
            (result.get_additional_data()["ci_pred_high"] + result.get_additional_data()["ci_pred_low"]).to_numpy() / 2,
            f_mean, rtol=1e-8, atol=1e-10,
        )


def test_posterior_is_rebuilt_when_parameters_change():
    emulator, x_new = _trained_emulator()
    before = emulator.predict(x_new).get_mean().to_numpy()
    emulator.model.kernel.lengthscales.assign(emulator.model.kernel.lengthscales.numpy() * 3.0)
    after = emulator.predict(x_new).get_mean().to_numpy()
    assert not np.allclose(before, after)


def test_cached_posterior_is_not_pickled():
    emulator, x_new = _trained_emulator()
    expected = emulator.predict(x_new).get_mean().to_numpy()
    state = emulator.__getstate__()
    assert "_posterior" not in state
    restored = pickle.loads(pickle.dumps(emulator))
    np.testing.assert_allclose(restored.predict(x_new).get_mean().to_numpy(), expected, rtol=1e-10)
