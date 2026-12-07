# -*- coding: utf-8 -*-
#
# test_delay_distributions.py
#
# This file is part of https://github.com/INM-6/microcircuit-PD14-model
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Tests of the delay distributions used for the recurrent connections.

The first part checks the mapping of mean and coefficient of variation (CV) to the native
parameters of the NEST distributions. The second part checks the statistics of the delays
that NEST actually creates when the distributions are truncated at half the resolution with
`nest.math.redraw()` and rounded to the simulation grid.

Expected statistics are those of the truncated, discretized distribution: a delay d >= h/2
is rounded to k*h, i.e., the probability of delay k*h is
P((k - 1/2) h <= d < (k + 1/2) h) / P(d >= h/2).
"""

import nest
import numpy as np
import pytest
import scipy.stats

from microcircuit.model import _delay_distribution, _delay_distribution_params

DISTRIBUTIONS = ["truncated_normal", "lognormal", "exponential"]

RESOLUTION = 0.1  # simulation resolution h (ms)
NUM_NEURONS = 100  # neurons per population
NUM_SYNAPSES = 20000  # number of connections (sample size)
RNG_SEED = 1234
NUM_SE = 4  # tolerance in standard errors


###############################################################################
## helpers


def scipy_distribution(distribution, mean, cv):
    """Untruncated scipy distribution corresponding to the NEST distribution."""

    params = _delay_distribution_params(distribution, mean, cv)
    if distribution == "truncated_normal":
        return scipy.stats.norm(loc=params["mean"], scale=params["std"])
    if distribution == "lognormal":
        return scipy.stats.lognorm(s=params["std"], scale=np.exp(params["mean"]))
    return scipy.stats.expon(scale=params["beta"])


def expected_pmf(distribution, mean, cv, h=RESOLUTION):
    """
    Delays k*h (k = 1, 2, ...) and their probabilities for the distribution truncated
    at h/2 (by redrawing) and rounded to the grid.
    """

    dist = scipy_distribution(distribution, mean, cv)
    k_max = int(np.ceil(dist.ppf(1.0 - 1e-12) / h)) + 1
    edges = (np.arange(1, k_max + 2) - 0.5) * h
    cdf = dist.cdf(edges)
    pmf = np.diff(cdf) / (1.0 - cdf[0])
    delays = np.arange(1, k_max + 1) * h
    return delays, pmf


def expected_moments(delays, pmf):
    """Mean, standard deviation and fourth central moment of a discrete distribution."""

    m = np.sum(delays * pmf)
    var = np.sum((delays - m) ** 2 * pmf)
    m4 = np.sum((delays - m) ** 4 * pmf)
    return m, np.sqrt(var), m4


def create_delays(distribution, mean, cv, h=RESOLUTION, seed=RNG_SEED):
    """
    Connects two populations of parrot neurons with delays drawn from the given distribution,
    truncated at h/2 as in `Model._connect_neuronal_populations()`, and returns the delays.
    """

    nest.ResetKernel()
    nest.set(resolution=h, rng_seed=seed, print_time=False)

    source = nest.Create("parrot_neuron", NUM_NEURONS)
    target = nest.Create("parrot_neuron", NUM_NEURONS)

    nest.Connect(
        source,
        target,
        conn_spec={"rule": "fixed_total_number", "N": NUM_SYNAPSES},
        syn_spec={
            "synapse_model": "static_synapse",
            "delay": nest.math.redraw(
                _delay_distribution(distribution, mean=mean, cv=cv),
                min=nest.resolution - 0.5 * nest.resolution,
                max=np.inf,
            ),
        },
    )

    return np.array(nest.GetConnections(source, target).get("delay"))


def chisquare_pvalue(sample, delays, pmf, h=RESOLUTION, min_count=5):
    """
    p-value of a chi-square goodness-of-fit test of the sample against the discrete
    distribution (delays, pmf). Bins with small expected counts are pooled into the tail bin.
    """

    expected = pmf * len(sample)
    observed = np.bincount(np.rint(sample / h).astype(int) - 1, minlength=len(delays))
    # sample values beyond the last delay (should not occur) go into the last bin
    observed = np.concatenate([observed[: len(delays) - 1], [observed[len(delays) - 1 :].sum()]])

    # pool bins with small expected counts with their neighbors (from the right)
    obs_pooled, exp_pooled = [], []
    obs_acc, exp_acc = 0.0, 0.0
    for o, e in zip(observed[::-1], expected[::-1]):
        obs_acc += o
        exp_acc += e
        if exp_acc >= min_count:
            obs_pooled.append(obs_acc)
            exp_pooled.append(exp_acc)
            obs_acc, exp_acc = 0.0, 0.0
    obs_pooled[-1] += obs_acc
    exp_pooled[-1] += exp_acc

    obs_pooled = np.array(obs_pooled)
    exp_pooled = np.array(exp_pooled) * obs_pooled.sum() / np.sum(exp_pooled)
    return scipy.stats.chisquare(obs_pooled, exp_pooled).pvalue


###############################################################################
## mapping of mean and CV to the native parameters


@pytest.mark.parametrize("mean", [0.75, 1.5, 3.0])
@pytest.mark.parametrize("cv", [0.1, 0.5, 1.0])
def test_lognormal_mapping_is_exact(mean, cv):
    """The log-normal parameters reproduce the given mean and CV of the delay exactly."""

    params = _delay_distribution_params("lognormal", mean, cv)
    mu, sigma = params["mean"], params["std"]

    assert np.exp(mu + sigma**2 / 2) == pytest.approx(mean, rel=1e-12)
    assert np.sqrt(np.expm1(sigma**2)) == pytest.approx(cv, rel=1e-12)


@pytest.mark.parametrize("mean", [0.75, 1.5, 3.0])
@pytest.mark.parametrize("cv", [0.1, 0.5, 1.0])
def test_lognormal_mapping_by_sampling(mean, cv):
    """Samples drawn with the log-normal parameters have the given mean and CV."""

    params = _delay_distribution_params("lognormal", mean, cv)
    sample = np.random.default_rng(0).lognormal(params["mean"], params["std"], 10**6)

    assert sample.mean() == pytest.approx(mean, rel=0.01)
    assert sample.std() / sample.mean() == pytest.approx(cv, rel=0.01)


@pytest.mark.parametrize("mean", [0.75, 1.5, 3.0])
@pytest.mark.parametrize("cv", [0.0, 0.5, 1.0])
def test_normal_and_exponential_mapping(mean, cv):
    """The normal takes mean and SD directly; the exponential takes the mean as scale."""

    assert _delay_distribution_params("truncated_normal", mean, cv) == {
        "mean": mean,
        "std": mean * cv,
    }
    assert _delay_distribution_params("exponential", mean, cv) == {"beta": mean}


def test_unknown_distribution_is_rejected():
    with pytest.raises(ValueError, match="gamma"):
        _delay_distribution_params("gamma", 1.5, 0.5)
    with pytest.raises(ValueError, match="gamma"):
        _delay_distribution("gamma", 1.5, 0.5)


###############################################################################
## statistics of the delays created by NEST


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
@pytest.mark.parametrize("mean", [0.3, 0.75, 1.5])
def test_delays_are_on_grid_and_at_least_resolution(distribution, mean):
    """All delays are multiples of the resolution and not smaller than the resolution."""

    h = RESOLUTION
    d = create_delays(distribution, mean=mean, cv=1.0)

    assert d.min() >= h - 1e-12
    assert np.allclose(d / h, np.rint(d / h))


@pytest.mark.parametrize(
    "distribution, mean, cv",
    [
        ("truncated_normal", 0.3, 0.5),
        ("lognormal", 0.3, 1.0),
        ("exponential", 0.3, 1.0),
    ],
)
def test_truncation_redraws_rather_than_clamps(distribution, mean, cv):
    """
    The fraction of delays equal to the resolution matches the redrawn truncated distribution,
    not a distribution clamped at h/2 (which would pile up probability mass at h).
    """

    h = RESOLUTION
    dist = scipy_distribution(distribution, mean, cv)
    p_redrawn = (dist.cdf(1.5 * h) - dist.cdf(0.5 * h)) / (1.0 - dist.cdf(0.5 * h))
    p_clamped = dist.cdf(1.5 * h)

    d = create_delays(distribution, mean=mean, cv=cv)
    p_observed = np.mean(np.isclose(d, h))

    se_redrawn = np.sqrt(p_redrawn * (1.0 - p_redrawn) / len(d))
    se_clamped = np.sqrt(p_clamped * (1.0 - p_clamped) / len(d))

    assert abs(p_observed - p_redrawn) < NUM_SE * se_redrawn
    assert abs(p_observed - p_clamped) > NUM_SE * se_clamped


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
@pytest.mark.parametrize("mean", [0.75, 1.5])
def test_delay_moments(distribution, mean):
    """Sample mean and SD match those of the truncated, discretized distribution."""

    cv = 0.5
    delays, pmf = expected_pmf(distribution, mean, cv)
    m, sd, m4 = expected_moments(delays, pmf)

    d = create_delays(distribution, mean=mean, cv=cv)
    n = len(d)

    se_mean = sd / np.sqrt(n)
    # delta method: SE of the sample SD
    se_sd = np.sqrt((m4 - sd**4) / n) / (2.0 * sd)

    assert abs(d.mean() - m) < NUM_SE * se_mean
    assert abs(d.std() - sd) < NUM_SE * se_sd


@pytest.mark.parametrize("distribution", DISTRIBUTIONS)
@pytest.mark.parametrize("mean", [0.75, 1.5])
def test_delay_distribution_shape(distribution, mean):
    """The histogram of the delays fits the truncated, discretized distribution."""

    cv = 0.5
    delays, pmf = expected_pmf(distribution, mean, cv)
    d = create_delays(distribution, mean=mean, cv=cv)

    assert chisquare_pvalue(d, delays, pmf) > 1e-3


def test_shape_test_distinguishes_distributions():
    """Negative control: log-normal delays do not fit the truncated normal distribution."""

    mean, cv = 1.5, 0.5
    delays, pmf = expected_pmf("truncated_normal", mean, cv)
    d = create_delays("lognormal", mean=mean, cv=cv)

    assert chisquare_pvalue(d, delays, pmf) < 1e-3


@pytest.mark.parametrize("distribution", ["truncated_normal", "lognormal"])
@pytest.mark.parametrize("mean", [1.5, 1.23])
def test_zero_cv_gives_constant_delay(distribution, mean):
    """With CV = 0, all delays equal the mean, rounded to the grid."""

    h = RESOLUTION
    d = create_delays(distribution, mean=mean, cv=0.0)

    assert len(np.unique(d)) == 1
    assert d[0] == pytest.approx(np.rint(mean / h) * h)


def test_lognormal_is_more_skewed_than_normal():
    """Switching the distribution type takes effect: the log-normal is right-skewed."""

    mean, cv = 1.5, 0.5
    skew_normal = scipy.stats.skew(create_delays("truncated_normal", mean=mean, cv=cv))
    skew_lognormal = scipy.stats.skew(create_delays("lognormal", mean=mean, cv=cv))

    assert skew_lognormal > skew_normal + 0.5
