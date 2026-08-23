"""
TITLE: Breeden-Litzenberger implied density for a normal-SABR fit

AIM: A calibration that matches every quoted vol can still be
*inadmissible*: if the call price curve C(K) is not convex in strike,
the implied probability density q(K) = d2C/dK2 goes negative, which is
a static arbitrage. This module turns a fitted (alpha, rho, nu) into
that density so the fit can be checked, not just scored on RMSE.

Extracted from the parent project's sabr_density.py so
the density check is importable on its own, without the single-smile
plotting script's data-loading and figure code attached.

NOISE FLOOR: a density dip only counts as real arbitrage if it is
deeper than NOISE_FRACTION (1%) of that smile's own peak density.
Shallower dips are finite-difference noise - dividing two nearly-equal
option prices by dK^2 amplifies rounding error, and an unfiltered check
flags smiles whose "negative" density is ~1e-11 of the peak. This is
the same convention every arbitrage check in the parent project uses;
both the raw and floored counts are reported so the filtering is
visible rather than hidden.
"""
import numpy as np
from scipy.stats import norm

from sabr import sabr_normal_vol

NOISE_FRACTION = 0.01


def bachelier_call_price(F, K, T, sigma_n):
    """Bachelier (normal) call price: C = (F-K)Phi(d) + sigma*sqrt(T)*phi(d),
    d = (F-K)/(sigma*sqrt(T)). The normal-vol counterpart of Black-Scholes,
    consistent with sabr_normal_vol's beta=0 (normal-quoted) convention."""
    if sigma_n <= 0 or T <= 0:
        return max(F - K, 0.0)
    s = sigma_n * np.sqrt(T)
    d = (F - K) / s
    return (F - K) * norm.cdf(d) + s * norm.pdf(d)


def sabr_density(F, T, alpha, rho, nu, strikes):
    """Breeden-Litzenberger density via central finite differences on the
    SABR-implied call price curve. Returns (interior_strikes, density)."""
    strikes = np.asarray(strikes, dtype=float)
    dK = strikes[1] - strikes[0]
    prices = np.array([
        bachelier_call_price(F, K, T, sabr_normal_vol(F, K, T, alpha, rho, nu))
        for K in strikes
    ])
    # second derivative, central difference: interior points only
    d2C = (prices[2:] - 2 * prices[1:-1] + prices[:-2]) / dK ** 2
    return strikes[1:-1], d2C


def check_density(F, T, alpha, rho, nu, strikes, noise_fraction=NOISE_FRACTION):
    """Run the density check on one fitted smile.

    Returns a dict with the floored verdict (what an "N smiles
    arbitraged" count should be taken from) alongside the raw,
    unfiltered count kept for provenance.
    """
    mid_strikes, density = sabr_density(F, T, alpha, rho, nu, strikes)
    peak = float(density.max())

    threshold = -noise_fraction * peak
    mask = density < threshold
    n_negative = int(mask.sum())
    n_negative_raw = int((density < 0).sum())

    if n_negative:
        offsets = (mid_strikes[mask] - F) * 10000
        verdict = (f"ARBITRAGE: {n_negative} pts below noise floor, "
                   f"offsets [{offsets.min():.0f}, {offsets.max():.0f}] bp")
    else:
        verdict = "arbitrage-free on this grid"

    return {
        "n_negative": n_negative,
        "n_negative_raw": n_negative_raw,
        "min_density": float(density.min()),
        "max_density": peak,
        "verdict": verdict,
        "mid_strikes": mid_strikes,
        "density": density,
    }
