"""Priors read from configuration, and the sampler's gate on reporting.

The sampler tests use a synthetic Gaussian likelihood rather than the real
data: what is being checked is the machinery -- that a short chain is refused
and a long one is not -- and a toy posterior with a known answer makes that
fast and unambiguous.
"""

from __future__ import annotations

import math
from typing import ClassVar

import numpy as np
import pytest

from cosmoebl.cosmology import FlatLambdaCDM, PageCosmology
from cosmoebl.inference import (
    SAMPLING_PROFILES,
    PosteriorSampler,
    Prior,
    PriorSet,
    SamplingProfile,
    load_priors,
    page_cosmology,
)
from cosmoebl.likelihood import JointLikelihood, LogLikelihood

pytest.importorskip("yaml")
pytest.importorskip("emcee")


# --------------------------------------------------------------------------
# priors
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def priors() -> PriorSet:
    return load_priors()


def test_the_shipped_configuration_has_every_sampled_parameter(priors):
    assert len(priors) == 18
    assert priors.names[:3] == ("t0", "H0", "q0")
    assert priors.names[-1] == "delta_comp"
    assert "log10_R" in priors, "sampled, so it belongs in the prior table"


def test_a_prior_rejects_an_initial_value_outside_its_bounds():
    with pytest.raises(ValueError, match="outside"):
        Prior("x", lower=0.0, upper=1.0, initial=2.0, walker_scatter=0.1)


def test_a_prior_rejects_inverted_bounds():
    with pytest.raises(ValueError, match="not below"):
        Prior("x", lower=1.0, upper=0.0, initial=0.5, walker_scatter=0.1)


def test_prior_set_rejects_duplicates():
    prior = Prior("x", 0.0, 1.0, 0.5, 0.1)
    with pytest.raises(ValueError, match="Duplicate"):
        PriorSet([prior, prior])


def test_log_prior_is_normalised_and_bounded(priors):
    inside = priors.log_prior(priors.initial)
    assert math.isfinite(inside)
    expected = -sum(math.log(prior.width) for prior in priors)
    assert inside == pytest.approx(expected, rel=1e-12)

    outside = priors.initial.copy()
    outside[0] = priors.upper[0] + 1.0
    assert priors.log_prior(outside) == -math.inf
    nan = priors.initial.copy()
    nan[0] = math.nan
    assert priors.log_prior(nan) == -math.inf


def test_walker_positions_land_inside_the_prior(priors):
    rng = np.random.default_rng(0)
    positions = priors.initial_positions(64, rng)
    assert positions.shape == (64, len(priors))
    assert np.all(positions >= priors.lower[None, :])
    assert np.all(positions <= priors.upper[None, :])


def test_too_few_walkers_for_the_dimension_is_an_error(priors):
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="too few"):
        priors.initial_positions(10, rng)


def test_the_scatter_really_is_the_scatter(priors):
    """The width walkers start spread across, which is not a posterior width.

    Asserted because a chain that never moved reports the one as the other.
    """
    rng = np.random.default_rng(1)
    positions = priors.initial_positions(4000, rng)
    measured = positions.std(axis=0)
    # Redraws for out-of-prior points widen it slightly; an order of magnitude
    # is the claim, not exactness.
    assert np.all(measured < 10.0 * priors.walker_scatter)


def test_the_prior_table_is_generated_not_maintained(priors):
    table = priors.to_markdown()
    assert table.count("\n") == len(priors) + 1  # header plus separator
    assert "`log10_R`" in table
    assert "Walker scatter" in table, "the scatter belongs beside the prior, visibly"


def test_subset_selects_and_orders(priors):
    cosmological = priors.subset(["q0", "t0", "H0"])
    assert cosmological.names == ("q0", "t0", "H0")
    assert len(cosmological) == 3


def test_vector_and_mapping_round_trip(priors):
    mapping = priors.to_dict(priors.initial)
    np.testing.assert_array_equal(priors.to_vector(mapping), priors.initial)
    with pytest.raises(KeyError, match="Missing"):
        priors.to_vector({"t0": 13.7})


# --------------------------------------------------------------------------
# a synthetic likelihood to exercise the sampler
# --------------------------------------------------------------------------


class GaussianLikelihood:
    """A well-behaved unimodal target with known centres and widths.

    It constrains every parameter it declares. A toy that leaves parameters
    unconstrained makes them wander their whole prior, which decorrelates
    slowly and turns a machinery test into an endurance test -- the machinery
    is what is under test here, not emcee's mixing on a flat direction.
    """

    name = "toy"
    parameter_names = ("MB", "delta")
    n_points = 10

    CENTRES: ClassVar[dict[str, float]] = {"MB": -19.4, "delta": 0.22}
    WIDTHS: ClassVar[dict[str, float]] = {"MB": 0.05, "delta": 0.01}

    def __call__(self, cosmology, parameters) -> LogLikelihood:
        chi_square = sum(
            ((float(parameters[name]) - self.CENTRES[name]) / self.WIDTHS[name]) ** 2
            for name in self.parameter_names
        )
        return LogLikelihood(self.name, -0.5 * chi_square, chi_square, self.n_points)


class _NullCosmology:
    """A stand-in for the toy tests, which never look at the background.

    Building a real PageCosmology costs about a millisecond, and a chain long
    enough to test the convergence gate makes hundreds of thousands of calls;
    that is minutes of suite time spent tabulating a cosmology nobody reads.
    """

    def hubble_parameter(self, z):  # pragma: no cover - never called
        raise AssertionError("the toy likelihood does not use the cosmology")


@pytest.fixture
def toy_sampler(priors) -> PosteriorSampler:
    return PosteriorSampler(
        JointLikelihood([GaussianLikelihood()]),
        priors.subset(["MB", "delta"]),
        cosmology_factory=lambda parameters: _NullCosmology(),
    )


# --------------------------------------------------------------------------
# the sampler
# --------------------------------------------------------------------------


def test_a_likelihood_needing_undeclared_parameters_is_refused(priors):
    with pytest.raises(ValueError, match="priors do not define"):
        PosteriorSampler(JointLikelihood([GaussianLikelihood()]), priors.subset(["MB"]))


def test_log_probability_is_minus_infinity_outside_the_prior(toy_sampler):
    outside = toy_sampler.priors.initial.copy()
    outside[0] = 1000.0
    assert toy_sampler.log_probability(outside) == -math.inf


def test_log_probability_adds_prior_and_likelihood(toy_sampler):
    theta = toy_sampler.priors.initial
    parameters = toy_sampler.priors.to_dict(theta)
    expected = toy_sampler.priors.log_prior(theta) + toy_sampler.likelihood(
        _NullCosmology(), parameters
    )
    assert toy_sampler.log_probability(theta) == pytest.approx(expected, rel=1e-12)


def test_an_unbuildable_cosmology_is_rejected_not_raised(priors):
    """Parameter combinations that are not an expansion history at all.

    A sampler must see -inf, not an exception, or a single bad proposal ends
    the run.
    """
    sampler = PosteriorSampler(
        JointLikelihood([GaussianLikelihood()]),
        priors.subset(["t0", "H0", "q0", "MB", "delta"]),
    )
    theta = sampler.priors.initial.copy()
    theta[sampler.priors.names.index("q0")] = -1.19
    theta[sampler.priors.names.index("H0")] = 89.9
    theta[sampler.priors.names.index("t0")] = 15.4
    value = sampler.log_probability(theta)
    assert value == -math.inf or math.isfinite(value), "must never raise"


def test_no_profile_is_publication_safe_by_accident():
    assert SAMPLING_PROFILES["smoke"].publication_safe is False
    assert all(SAMPLING_PROFILES[name].publication_safe for name in ("standard", "science"))
    assert SAMPLING_PROFILES["smoke"].n_burn + SAMPLING_PROFILES["smoke"].n_steps < 10


def test_the_smoke_profile_refuses_to_produce_a_table(toy_sampler):
    """The legacy default was 2 burn-in and 4 production steps.

    That chain still yields percentiles and a corner plot, so nothing about
    the output would have said the intervals were the starting ball.
    """
    samples = toy_sampler.run("smoke", seed=0)
    assert not samples.publication_safe
    with pytest.raises(RuntimeError, match="wiring check"):
        samples.parameter_table()


def test_a_short_chain_is_refused_even_on_a_publication_profile(toy_sampler):
    """The profile's own label is not enough; the diagnostics decide."""
    profile = SamplingProfile("short", 8, 2, 20, publication_safe=True)
    samples = toy_sampler.run(profile, seed=0)
    assert not samples.convergence.is_converged
    assert not samples.publication_safe
    with pytest.raises(Exception, match="not fit to produce"):
        samples.parameter_table()


@pytest.mark.slow
def test_a_long_chain_passes_and_recovers_the_known_answer(toy_sampler):
    """The gate must let a good chain through, and the answer must be right."""
    profile = SamplingProfile("long", 16, 2000, 20000, publication_safe=True)
    samples = toy_sampler.run(profile, seed=3)
    assert samples.convergence.is_converged, samples.report()
    assert samples.publication_safe

    table = samples.parameter_table()
    # The toy target is a Gaussian at -19.4 with width 0.05.
    assert table["MB"]["median"] == pytest.approx(-19.4, abs=0.01)
    assert table["MB"]["half_width"] == pytest.approx(0.05, rel=0.15)

    # And the posterior is far wider than the ball walkers started in, which
    # is what a chain that actually explored looks like.
    scatter = dict(zip(samples.names, toy_sampler.priors.walker_scatter, strict=True))
    assert table["MB"]["half_width"] / scatter["MB"] > 5.0


def test_starting_from_an_impossible_point_fails_loudly(priors):
    class Impossible:
        name = "impossible"
        parameter_names: tuple[str, ...] = ()
        n_points = 1

        def __call__(self, cosmology, parameters):
            return LogLikelihood.rejected(self.name, "always")

    sampler = PosteriorSampler(JointLikelihood([Impossible()]), priors.subset(["t0", "H0", "q0"]))
    with pytest.raises(RuntimeError, match="zero posterior probability"):
        sampler.run("smoke", seed=0)


def test_samples_round_trip_through_a_file(toy_sampler, tmp_path):
    import json

    samples = toy_sampler.run("smoke", seed=0)
    path = samples.save(tmp_path / "chain.npz")
    with np.load(path, allow_pickle=False) as payload:
        np.testing.assert_array_equal(payload["chain"], samples.chain)
        assert list(payload["names"]) == list(samples.names)
        metadata = json.loads(str(payload["metadata"]))
    assert metadata["profile"] == "smoke"
    assert metadata["publication_safe"] is False
    assert metadata["failures"], "a refused chain must record why"


def test_the_cosmology_factory_is_swappable(priors):
    """Nothing in the sampler names PAge."""
    sampler = PosteriorSampler(
        JointLikelihood([GaussianLikelihood()]),
        priors.subset(["H0", "MB", "delta"]),
        cosmology_factory=lambda p: FlatLambdaCDM(p["H0"], 0.3),
    )
    assert math.isfinite(sampler.log_probability(sampler.priors.initial))


def test_page_cosmology_factory_builds_what_it_says(priors):
    cosmology = page_cosmology({"t0": 13.72, "H0": 69.1, "q0": -0.471})
    assert isinstance(cosmology, PageCosmology)
    assert cosmology.h0 == 69.1
