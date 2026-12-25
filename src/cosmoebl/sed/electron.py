"""The log-parabolic power-law electron distribution.

Below a break Lorentz factor the distribution is a power law; above it the
index grows logarithmically, which is what a spectrum shaped by acceleration
plus cooling or energy diffusion looks like:

    n(gamma) = k (gamma/gamma_0)^-s                               gamma <= gamma_0
    n(gamma) = k (gamma/gamma_0)^-[s + r log10(gamma/gamma_0)]    gamma >  gamma_0

between ``gamma_min`` and ``gamma_max``, and zero outside.

The curvature ``r`` is the physical parameter and the one that gets sampled.
agnpy's ``BrokenPowerLaw`` signature nevertheless demands a slot called
``p2``, so this class carries ``p2 = 1 + r`` purely to satisfy that plumbing.
It is never an independent degree of freedom, and `r` is the attribute
to read.

Why the SSA integrand is overridden
-----------------------------------
Synchrotron self-absorption needs ``gamma^2 d[n(gamma)/gamma^2]/dgamma``, and
agnpy's ``BrokenPowerLaw`` supplies one derived from a broken *power law*.
Inheriting it would silently treat the curved branch as a power law of index
``p2``, giving a wrong absorption coefficient with no error anywhere. The
analytic form for this distribution follows from

    d ln n / d ln gamma = -s - 2 r log10(gamma/gamma_0)

-- note the factor of two, which comes from differentiating an exponent that
is itself logarithmic in gamma, and is the easiest thing here to get wrong.
"""

from __future__ import annotations

import numpy as np
from agnpy.spectra import BrokenPowerLaw

__all__ = ["LogParabolicPowerLaw"]

# Guards a division and a logarithm at gamma -> 0; far below any physical
# Lorentz factor, so it never touches a real value.
_TINY = 1.0e-300


def _plain(value):
    """Strip astropy units if there are any, otherwise pass through."""
    for accessor in ("to_value", "value"):
        try:
            attribute = getattr(value, accessor)
            return attribute("") if accessor == "to_value" else attribute
        except (AttributeError, TypeError, ValueError):
            continue
    return value


class LogParabolicPowerLaw(BrokenPowerLaw):
    """Power law below ``gamma_0``, log-parabola above it.

    Constructed exactly like agnpy's ``BrokenPowerLaw``, with ``p2`` carrying
    ``1 + r``. Prefer `from_curvature`, which takes ``r`` directly and
    makes that convention explicit at the call site.
    """

    @classmethod
    def from_curvature(cls, *, k, s, r, gamma_0, gamma_min, gamma_max, **kwargs):
        """Build from the physical curvature ``r`` rather than agnpy's ``p2``."""
        return cls(
            k=k,
            p1=s,  # agnpy's constructor uses this name for the low-energy index.
            p2=1.0 + float(r),
            gamma_b=gamma_0,  # agnpy constructor keyword (external API).
            gamma_min=gamma_min,
            gamma_max=gamma_max,
            **kwargs,
        )

    @property
    def gamma_0(self):
        """LPPL transition Lorentz factor in the paper's notation."""
        return self.gamma_b  # agnpy stores the transition in this slot.

    @gamma_0.setter
    def gamma_0(self, value):
        self.gamma_b = value

    @property
    def s(self) -> float:
        """Low-energy electron index, stored in agnpy's compatibility slot."""
        return float(_plain(self.p1))

    @s.setter
    def s(self, value):
        self.p1 = value

    @property
    def r(self) -> float:
        """The high-energy curvature. ``p2`` is storage; this is the physics."""
        return float(_plain(self.p2)) - 1.0

    # -- the distribution ----------------------------------------------------

    @staticmethod
    def evaluate(gamma, k, s, p2, gamma_0, gamma_min, gamma_max):
        gamma_values = np.asarray(_plain(gamma), dtype=float)
        gamma_0_value = float(_plain(gamma_0))
        curvature = float(_plain(p2)) - 1.0
        index_low = float(_plain(s))

        y = np.maximum(gamma_values / gamma_0_value, _TINY)
        exponent = np.where(
            gamma_values <= gamma_0_value,
            -index_low,
            -(index_low + curvature * np.log10(y)),
        )
        shape = np.where(
            (gamma_values >= float(_plain(gamma_min))) & (gamma_values <= float(_plain(gamma_max))),
            y**exponent,
            0.0,
        )
        return k * shape

    # -- synchrotron self-absorption ----------------------------------------

    @staticmethod
    def evaluate_SSA_integrand(gamma, k, s, p2, gamma_0, gamma_min, gamma_max):
        """``gamma^2 d[n/gamma^2]/dgamma``, which equals ``-(s + 2) n / gamma``.

        The local index ``-d ln n / d ln gamma`` is ``s`` below the break and
        ``s + 2 r log10(gamma/gamma_0)`` above it.
        """
        gamma_values = np.asarray(_plain(gamma), dtype=float)
        gamma_0_value = float(_plain(gamma_0))
        curvature = float(_plain(p2)) - 1.0
        index_low = float(_plain(s))

        safe_gamma = np.maximum(gamma_values, _TINY)
        y = np.maximum(safe_gamma / gamma_0_value, _TINY)
        log_y = np.log10(y)

        below_break = gamma_values <= gamma_0_value
        exponent = np.where(below_break, -index_low, -(index_low + curvature * log_y))
        density_shape = np.power(y, exponent)
        local_index = np.where(below_break, index_low, index_low + 2.0 * curvature * log_y)

        inside = (gamma_values >= float(_plain(gamma_min))) & (
            gamma_values <= float(_plain(gamma_max))
        )
        integrand = np.where(inside, -(local_index + 2.0) * density_shape / safe_gamma, 0.0)
        return k * integrand

    def SSA_integrand(self, gamma):
        """Instance wrapper, called by agnpy's Synchrotron when ``ssa=True``."""
        return self.evaluate_SSA_integrand(
            gamma, self.k, self.s, self.p2, self.gamma_0, self.gamma_min, self.gamma_max
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"LogParabolicPowerLaw(k={self.k}, s={float(_plain(self.s)):g}, "
            f"r={self.r:g}, gamma_0={float(_plain(self.gamma_0)):.4g}, "
            f"gamma_min={float(_plain(self.gamma_min)):.4g}, "
            f"gamma_max={float(_plain(self.gamma_max)):.4g})"
        )
