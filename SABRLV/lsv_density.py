"""
TITLE: PDF of the full LSV model (normal-SABR + local vol + drift) fit
to a smile, vs. Hagan-only

AIM: Same Breeden-Litzenberger arbitrage check as sabr_density.py's
classical one, but one layer up: on the full LSV model from Bang, D.
(2018), "Local stochastic volatility: shaken, not stirred", fit to a
smile by calibrate_full_lsv.py.

fit_smile() below is the tier gate the whole package hangs off: it
tries the cheap closed-form Hagan fit first and only pays for the
expensive LSV optimizer when Hagan's own error is too large. See the
comment on HAGAN_GOOD_ENOUGH_RMSE_BP for why that is exact rather than
an approximation.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # write figures to file without needing a display
import matplotlib.pyplot as plt

from calibrate import calibrate_sabr_normal
from smile_data import load_smile, strikes_and_vols
from lsv_reduced_form_pricing import call_price_reduced_form
from normal_sabr_proposition1 import cdf_M
from lamperti_grid import build_lamperti_grid
from calibrate_full_lsv import make_local_vol, solve_mu, calibrate_full_lsv
from sabr_density import sabr_density
from sabr import sabr_normal_vol

WIDTH_BP = 3800  # how far past the quoted +/-200bp range to plot

# A dip smaller than this (relative to the peak density) counts as
# quadrature noise, not real arbitrage - see "Noise vs. real arbitrage" below.
NOISE_FRACTION = 0.01


# ============================================================
# SECTION 1 - LSV price -> PDF (Breeden-Litzenberger)
# ============================================================
# q(K) = d^2 C/dK^2. Same recipe as sabr_density in
# sabr_density.py, but C(K) now comes from the LSV
# reduced-form bridge (call_price_reduced_form, Bang eq. 5) instead of
# a closed-form Bachelier(SABR-vol) price.
#
# Fixed bug #1: call_price_reduced_form's default upper_width=0.30 is a
# fixed offset added to K. For strikes deep below the forward, K+0.30
# stops short of the distribution's mass, silently under-pricing the
# call - and once divided by dK^2 below, that turns into a large FAKE
# negative density. Anchoring the integral to a fixed absolute point
# (UPPER_BOUND past F, not a fixed offset from K) fixes it: confirmed
# by re-pricing a deep strike directly and checking the price stops
# changing once the integral reaches far enough.
UPPER_BOUND = 1.0

# Fixed bug #2: call_price_reduced_form's own outer quadrature (n_steps)
# needs more points than its old fixed default of 100, everywhere - not
# just for short-dated smiles. Two distinct symptoms traced to this:
#   (a) short-dated, high-nu smiles (T ~ 1 month): n_steps=100 gave an ATM
#       price of 0.0026 vs. the n_steps=2000 converged value of 0.0008 - a
#       3x error, which produced the large "arbitrage" seen for the 1m
#       expiry smile before this fix.
#   (b) even long-dated smiles (T=5y): deep-ITM strikes price at ~F-K plus
#       a tiny time-value correction, and n_steps=100's ~1e-6 error in that
#       tiny correction gets divided by dK^2 in Breeden-Litzenberger,
#       blowing up into a visibly oscillating negative-density wing -
#       confirmed by re-pricing one such strike directly and watching the
#       price keep changing (0.36000228 at n_steps=100 vs. 0.36000091,
#       converged, at n_steps>=300).
# A floor of 500 (regardless of T) cleans up (b); scaling further as 1/T
# on top of that still handles (a) for short-dated smiles.
def _n_steps_for(T):
    return int(min(1500, max(500, 100 / T)))


def lsv_density(F, T, alpha0, rho, nu, beta, mu, strikes, cutoff_low=None, cutoff_high=None):
    """Returns (interior_strikes, density) via central finite differences
    on the LSV bridge's call price curve. cutoff_low/cutoff_high override
    make_local_vol's default flat-extrapolation boundaries (F-0.05/F+0.50)
    - useful when that default cutoff sits inside the strike range being
    plotted and its flat-extrapolation kink becomes visible in the density
    (see plot_lsv_density_30y3y_stress_demo.py)."""
    sigma = make_local_vol(F, beta, cutoff_low=cutoff_low, cutoff_high=cutoff_high)
    n_steps = _n_steps_for(T)

    def cdf(x, expiry=T):
        return cdf_M(x, 0.0, alpha0, rho, nu, expiry)

    dK = strikes[1] - strikes[0]
    prices = np.array([
        call_price_reduced_form(K, sigma, F, mu, cdf, T,
                                 upper_width=max(0.30, F + UPPER_BOUND - K), n_steps=n_steps)
        for K in strikes
    ])
    d2C = (prices[2:] - 2 * prices[1:-1] + prices[:-2]) / dK ** 2
    return strikes[1:-1], d2C


# ============================================================
# SECTION 2 - Calibrate: Hagan (reference) + full LSV
# ============================================================

# If Hagan's own (cheap - a few ms) fit already lands at or below this
# RMSE, the full LSV optimizer (the ~80-230s step: a 4-parameter
# least_squares where every residual evaluation prices the whole smile
# through the local-vol/drift reduced-form bridge) is skipped entirely.
# beta=0 in that bridge is mathematically a no-op (make_local_vol(F, 0)
# returns sigma(f)=1 everywhere - see its own scale-by-sigma_raw(F)
# derivation), and F_t is already driftless in plain normal-SABR, so
# (alpha_h, rho_h, nu_h, beta=0, mu=0) is an *exact* LSV-parameterization
# of the Hagan fit, not an approximation - nothing is lost by returning
# it directly instead of paying for an optimizer call that would just
# re-discover the same point.
#
# The threshold (0.5bp) is set from this project's own full-surface
# results (USD_EUR_SABR_Comparison_Report.md Section 8): GBP's
# worst-case whole-grid Hagan RMSE is 0.315bp, the tightest of all four
# currencies, and the typical median across all four sits well under
# 0.2bp - so most real smiles, especially GBP's, are expected to clear
# this bar and skip the LSV step. Only the harder, usually short-expiry
# smiles where Hagan's asymptotic formula is known to strain (the same
# corner flagged throughout this project) should still need it.
# Overridable via the LV_RMSE_THRESHOLD_BP env var (inherited by
# ProcessPoolExecutor workers on spawn) - e.g. set it to something huge
# to force a pure Hagan-only sweep with the LSV optimizer never invoked,
# as a fast baseline/sanity check before paying for any LSV calibration.
HAGAN_GOOD_ENOUGH_RMSE_BP = float(os.environ.get("LV_RMSE_THRESHOLD_BP", 0.5))


def fit_smile(F, T, strikes, market_vols, lv_threshold_bp=HAGAN_GOOD_ENOUGH_RMSE_BP):
    """Hagan fit (for comparison) and full LSV fit (alpha0, rho, nu, beta, mu).

    Runs the expensive full-LSV optimizer only when Hagan's own fit isn't
    already tight enough (see HAGAN_GOOD_ENOUGH_RMSE_BP above) - in the
    many cases where it is, the LSV "fit" is just Hagan's own parameters
    read as the (beta=0, mu=0) special case of the same model.
    """
    alpha_h, rho_h, nu_h = calibrate_sabr_normal(F, T, strikes, market_vols)

    hagan_vols = np.array([sabr_normal_vol(F, K, T, alpha_h, rho_h, nu_h) for K in strikes])
    hagan_rmse_bp = np.sqrt(np.mean((hagan_vols - np.asarray(market_vols)) ** 2)) * 10000

    if hagan_rmse_bp <= lv_threshold_bp:
        return (alpha_h, rho_h, nu_h), (alpha_h, rho_h, nu_h, 0.0, 0.0)

    # calibrate_full_lsv's nu upper bound is 2.0 - short-dated smiles can
    # fit a Hagan nu above that (nu matters less when T is tiny), so clip
    # the starting guess into bounds or least_squares rejects it outright.
    x0 = [alpha_h, min(max(rho_h, -0.99), 0.99), min(nu_h, 1.99), 0.5]
    alpha0, rho, nu, beta = calibrate_full_lsv(F, T, strikes, market_vols, x0)

    sigma = make_local_vol(F, beta)
    f_grid, g_grid = build_lamperti_grid(sigma, F, f_min=F - 0.40, f_max=F + 2.0)

    def cdf(x):
        return cdf_M(x, 0.0, alpha0, rho, nu, T)

    mu = solve_mu(cdf, f_grid, g_grid, F)
    return (alpha_h, rho_h, nu_h), (alpha0, rho, nu, beta, mu)


# ============================================================
# SECTION 3 - Plot one expiry's Hagan vs. LSV density
# ============================================================

def plot_one_smile(F, T, offsets_bp, hagan_params, lsv_params, title, output_path,
                    width_bp=WIDTH_BP, n_points=400, save_plot=True, show_plot=False):
    alpha_h, rho_h, nu_h = hagan_params
    alpha0, rho, nu, beta, mu = lsv_params

    lo, hi = min(offsets_bp) - width_bp, max(offsets_bp) + width_bp
    dense_offsets = np.linspace(lo, hi, n_points)
    dense_strikes = F + dense_offsets / 10000

    mid_strikes_lsv, density_lsv = lsv_density(F, T, alpha0, rho, nu, beta, mu, dense_strikes)
    mid_offsets_lsv = (mid_strikes_lsv - F) * 10000

    mid_strikes_hagan, density_hagan = sabr_density(F, T, alpha_h, rho_h, nu_h, dense_strikes)
    mid_offsets_hagan = (mid_strikes_hagan - F) * 10000

    # Noise vs. real arbitrage: only flag dips deeper than NOISE_FRACTION
    # of the peak density - see the UPPER_BOUND note above for why small
    # negative blips can appear even after the truncation fix.
    threshold = -NOISE_FRACTION * density_lsv.max()
    negative_mask = density_lsv < threshold
    n_negative = int(negative_mask.sum())
    if n_negative:
        bad_range = (mid_offsets_lsv[negative_mask].min(), mid_offsets_lsv[negative_mask].max())
        lsv_verdict = f"ARBITRAGE: {n_negative} pts negative, offsets [{bad_range[0]:.0f}, {bad_range[1]:.0f}] bp"
    else:
        lsv_verdict = "arbitrage-free on this grid"
    print(f"  {title}: {lsv_verdict}  (min density={density_lsv.min():.4f})")

    # Fallback: Section 6.2 of the USD/EUR report found this LSV
    # construction has a real, structural weak spot at (high nu, high
    # beta) - a handful of short-expiry smiles where no fit that also
    # matches the quoted vols stays arbitrage-free (confirmed again by
    # the finer-quadrature experiment logged in
    # calibrate_full_lsv.py's _density_check_n_steps - it
    # narrowed the violation but did not remove it). Hagan itself is
    # clean at every one of those points (Section 5), so when the LSV
    # fit is arbitraged on this grid, fall back to serving Hagan's
    # density/verdict for this smile instead of a fit known to be
    # internally inconsistent.
    hagan_threshold = -NOISE_FRACTION * density_hagan.max()
    hagan_negative_mask = density_hagan < hagan_threshold
    n_negative_hagan = int(hagan_negative_mask.sum())

    if n_negative == 0:
        model_used = "LSV"
        n_negative_eff, min_density_eff, verdict = n_negative, float(density_lsv.min()), lsv_verdict
    elif n_negative_hagan == 0:
        model_used = "Hagan (fallback: LSV arbitraged)"
        n_negative_eff, min_density_eff = 0, float(density_hagan.min())
        verdict = f"clean via Hagan fallback (LSV was: {lsv_verdict})"
        print(f"  {title}: falling back to Hagan - {verdict}")
    else:
        model_used = "LSV (fallback unavailable: Hagan also arbitraged)"
        n_negative_eff, min_density_eff, verdict = n_negative, float(density_lsv.min()), lsv_verdict
        print(f"  {title}: WARNING - Hagan fallback also arbitraged, no clean model available")

    if save_plot:
        plt.figure(figsize=(8, 5))
        plt.plot(mid_offsets_hagan, density_hagan, color="C0", linestyle="--",
                  label="Hagan normal-SABR (no LV/drift)")
        plt.plot(mid_offsets_lsv, density_lsv, color="C2", label="Full LSV (LV + drift)")
        plt.axhline(0, color="black", linewidth=1)
        plt.axvline(0, color="gray", linestyle="--", linewidth=1, label="ATM")
        if n_negative:
            plt.fill_between(mid_offsets_lsv, density_lsv, 0, where=negative_mask,
                              color="red", alpha=0.4, label="negative density (arbitrage)")
        plt.xlabel("Strike offset from ATM (bp)")
        plt.ylabel("Probability density (per unit rate)")
        plt.title(
            f"{title}\n"
            f"alpha0={alpha0*10000:.1f}bp, rho={rho:.3f}, nu={nu:.3f}, beta={beta:.3f}, mu={mu*10000:.1f}bp  "
            f"({verdict})"
        )
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        if show_plot:
            plt.show()
        plt.close()

    return {
        # Effective/served surface value - what "n/208 arbitraged" should
        # be counted from, since it reflects the fallback.
        "model_used": model_used,
        "n_negative": n_negative_eff,
        "min_density": min_density_eff,
        "max_density": float(density_lsv.max()),
        "verdict": verdict,
        # Raw LSV-only diagnostics, kept for transparency even when the
        # fallback overrides them above.
        "lsv_n_negative": n_negative,
        "lsv_min_density": float(density_lsv.min()),
        "lsv_verdict": lsv_verdict,
    }


# ============================================================
# SECTION 4 - Run: single 5y5y smile
# ============================================================

def main():
    smile = load_smile()
    T = smile["expiry_years"]
    offsets_bp = smile["offsets_bp"]
    F = smile["forward"]
    strikes, market_vols = strikes_and_vols(smile)

    print("Fitting the full LSV model (this takes a little while)...")
    hagan_params, lsv_params = fit_smile(F, T, strikes, market_vols)
    alpha0, rho, nu, beta, mu = lsv_params
    print(f"Full LSV fit: alpha0={alpha0*10000:.2f}bp  rho={rho:.4f}  nu={nu:.4f}  "
          f"beta={beta:.4f}  mu={mu*10000:.2f}bp")

    title = f"{smile['name']}: full LSV implied density vs. Hagan-only"
    output_path = "density_lsv_example.png"
    plot_one_smile(F, T, offsets_bp, hagan_params, lsv_params, title, output_path)
    print(f"saved {output_path}")


if __name__ == "__main__":
    main()
