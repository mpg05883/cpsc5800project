"""Randomized property tests for the pure stats helpers."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

PATH = (
    Path(__file__).resolve().parents[2]
    / "experiments/2026-12-15_multi-seed-rerun/analyze_significance.py"
)


@pytest.fixture(scope="module")
def mod():
    pytest.importorskip("wandb")
    pytest.importorskip("dotenv")
    spec = importlib.util.spec_from_file_location("analyze_sig", PATH)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _holm_ref(p):
    m = len(p)
    out = [0.0] * m
    running = 0.0
    for rank, i in enumerate(sorted(range(m), key=lambda i: p[i])):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def test_holm_matches_reference_and_invariants(mod):
    rng = np.random.default_rng(0)
    for _ in range(500):
        m = int(rng.integers(1, 15))
        p = rng.random(m)
        if rng.random() < 0.3:
            p = np.round(p, 1)  # ties
        adj = mod.holm(p)
        assert np.allclose(adj, _holm_ref(list(p)))
        assert np.all(adj >= p - 1e-12) and np.all(adj <= 1)
        order = np.argsort(p, kind="stable")
        assert np.all(np.diff(adj[order]) >= -1e-12)
        perm = rng.permutation(m)
        assert np.allclose(mod.holm(p[perm]), adj[perm])


def test_paired_gain_matches_scipy(mod):
    rng = np.random.default_rng(1)
    for _ in range(300):
        n = int(rng.integers(2, 9))
        g = rng.normal(rng.normal(0, 2), rng.uniform(0.1, 3), n)
        r = mod.paired_gain(g)
        assert r["gain_ci_low"] <= r["gain_mean"] <= r["gain_ci_high"]
        assert np.isclose(r["p_ttest"], stats.ttest_1samp(g, 0).pvalue)
        assert r["positive_seeds"] == int((g > 0).sum())
        excl = r["gain_ci_low"] > 0 or r["gain_ci_high"] < 0
        assert excl == (r["p_ttest"] < 0.05)
        f = mod.paired_gain(-g)
        assert np.isclose(f["gain_ci_low"], -r["gain_ci_high"])
        assert np.isclose(f["p_ttest"], r["p_ttest"])


def test_sign_flip_p_properties(mod):
    rng = np.random.default_rng(2)
    for _ in range(200):
        n = int(rng.integers(2, 9))
        g = rng.normal(rng.normal(0, 2), rng.uniform(0.1, 3), n)
        p = mod.sign_flip_p(g)
        assert 2 / 2**n - 1e-12 <= p <= 1
        assert np.isclose(p, mod.sign_flip_p(-g))
        assert np.isclose(p, mod.sign_flip_p(rng.permutation(g)))
    assert np.isclose(mod.sign_flip_p(np.ones(5)), 0.0625)
