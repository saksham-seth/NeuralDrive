"""Split conformal range intervals (evaluation/conformal.py)."""

import math

import numpy as np
import pytest

from evaluation import conformal


def _synthetic(n, z0=15.0, scale=0.05, seed=0):
    """Log-range errors whose spread, given the estimate, follows the interval
    shape exactly (the method conditions on the estimated range)."""
    rng = np.random.default_rng(seed)
    z_hat = rng.uniform(4, 70, n)
    z_true = z_hat * np.exp(rng.normal(0, 1, n) * scale * conformal.shape(z_hat, z0))
    return z_hat, z_true


def test_conformal_quantile_is_the_finite_sample_rank():
    s = np.arange(1, 10, dtype=float)                      # n = 9
    assert conformal.conformal_quantile(s, 0.9) == 9.0     # ceil(10 * 0.9) = 9th
    assert conformal.conformal_quantile(s, 0.5) == 5.0     # ceil(10 * 0.5) = 5th
    assert conformal.conformal_quantile(s[:3], 0.9) == math.inf   # too few to certify 90%


@pytest.mark.parametrize('level', [0.68, 0.9])
def test_exchangeable_coverage_is_at_least_nominal_on_average(level):
    covered = []
    for seed in range(40):
        z_hat, z_true = _synthetic(400, seed=seed)
        fit = conformal.calibrate(z_hat[:200], z_true[:200], levels=(level,), z0=15.0)
        q = fit['q'][f'{level:g}']
        covered.append(conformal.coverage(z_hat[200:], z_true[200:], 15.0, q)['all']['coverage'])
    assert np.mean(covered) >= level - 0.01
    assert np.mean(covered) <= level + 0.05                # not vacuously wide


def test_shape_fit_recovers_the_growth_with_range():
    z_hat, z_true = _synthetic(20000, z0=15.0, seed=1)
    z0 = conformal.fit_shape(z_hat, z_true)
    assert 10.0 < z0 < 23.0
    # With the right shape, coverage is even across range bins
    fit = conformal.calibrate(z_hat, z_true, levels=(0.9,), z0=z0)
    per = conformal.coverage(*_synthetic(20000, seed=2), z0, fit['q']['0.9'])
    cov = [v['coverage'] for k, v in per.items() if k != 'all' and v['n'] > 500]
    assert max(cov) - min(cov) < 0.04


def test_constant_relative_error_gives_a_large_z0():
    rng = np.random.default_rng(3)
    z_true = rng.uniform(4, 70, 20000)
    z_hat = z_true * np.exp(rng.normal(0, 0.08, z_true.size))
    assert conformal.fit_shape(z_hat, z_true) > 150.0


def test_interval_is_symmetric_in_log_range_and_grows_with_range():
    lo, hi = conformal.interval(np.array([10.0, 40.0]), z0=15.0, q=0.1)
    assert np.allclose(np.log(hi / 10.0)[0], -np.log(lo / 10.0)[0])
    assert (hi[1] - lo[1]) / 40.0 > (hi[0] - lo[0]) / 10.0


def test_worst_group_keeps_each_cameras_coverage():
    """Two cameras, one with twice the error: a pooled quantile under-covers
    the harder one; the worst-group rule covers both at nominal."""
    rng = np.random.default_rng(1)

    def camera(n, s):
        z = rng.uniform(3.0, 60.0, n)
        return z * np.exp(rng.normal(0.0, s * conformal.shape(z, 15.0))), z

    easy, hard = camera(4000, 0.04), camera(4000, 0.08)
    fit = conformal.calibrate_worst_group({'easy': easy, 'hard': hard}, levels=(0.9,))
    pooled = conformal.calibrate(np.concatenate([easy[0], hard[0]]), np.concatenate([easy[1], hard[1]]),
                                 levels=(0.9,), z0=fit['z0_m'])
    assert fit['q']['0.9'] == max(q['0.9'] for q in fit['q_by_group'].values())
    test_hard = camera(4000, 0.08)
    cov = lambda q: conformal.coverage(*test_hard, fit['z0_m'], q)['all']['coverage']
    assert cov(pooled['q']['0.9']) < 0.86
    assert cov(fit['q']['0.9']) == pytest.approx(0.9, abs=0.015)
