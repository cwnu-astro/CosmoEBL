"""The derived quantities in FlatCosmology must follow from H(z) and D_C alone.

A de Sitter background (constant H) is used because every quantity then has a
closed form, so the test checks the base class rather than an integrator.
"""

from __future__ import annotations

import numpy as np
import pytest

from cosmoebl.cosmology import Cosmology, FlatCosmology

H0 = 70.0  # km s^-1 Mpc^-1


class ConstantHubble(FlatCosmology):
    """H(z) = H0 for all z, so D_C = c z / H0 exactly.

    Also the worked example of how to subclass: declare __slots__ so instances
    keep no __dict__, and call _freeze() once construction is finished.
    """

    __slots__ = ()

    def __init__(self):
        self._freeze()

    def hubble_parameter(self, z):
        z = np.asarray(z, dtype=float)
        return np.full(z.shape, H0, dtype=float)

    def comoving_distance(self, z):
        z = np.asarray(z, dtype=float)
        return self.C_KM_S * z / H0


@pytest.fixture
def cosmo() -> ConstantHubble:
    return ConstantHubble()


def test_satisfies_protocol(cosmo):
    assert isinstance(cosmo, Cosmology)


def test_subclass_is_frozen(cosmo):
    assert not hasattr(cosmo, "__dict__")
    with pytest.raises(AttributeError, match="immutable"):
        cosmo.anything = 1


def test_luminosity_distance(cosmo):
    z = np.array([0.0, 0.5, 1.6772, 3.5])
    expected = (1.0 + z) * FlatCosmology.C_KM_S * z / H0
    np.testing.assert_allclose(cosmo.luminosity_distance(z), expected, rtol=1e-12)


def test_abs_dt_dz_is_in_seconds(cosmo):
    z = np.array([0.0, 1.0, 3.0])
    hubble_per_second = H0 / FlatCosmology.MPC_KM
    expected = 1.0 / ((1.0 + z) * hubble_per_second)
    np.testing.assert_allclose(cosmo.abs_dt_dz(z), expected, rtol=1e-12)

    # A Hubble time is ~4.4e17 s for H0 = 70; anything far from that means the
    # Mpc-to-km conversion was dropped somewhere.
    assert 1e17 < cosmo.abs_dt_dz(0.0) < 1e18


def test_shell_volume_is_additive(cosmo):
    """Adjacent shells must sum to the shell spanning both."""
    inner = cosmo.comoving_shell_volume(0.5, 1.0)
    outer = cosmo.comoving_shell_volume(1.0, 2.0)
    whole = cosmo.comoving_shell_volume(0.5, 2.0)
    np.testing.assert_allclose(inner + outer, whole, rtol=1e-12)


def test_shell_volume_of_zero_width_is_zero(cosmo):
    assert cosmo.comoving_shell_volume(1.4, 1.4) == pytest.approx(0.0)
