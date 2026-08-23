"""
TITLE: SABRLV end-to-end run - fit the full local-stochastic-volatility
model to one smile and compare it against classical SABR

AIM: One command that takes a smile file and fits it twice - once with
the classical Hagan formula, once with the full LSV model - then puts
both implied probability densities on the SAME grid so the two can be
compared directly. The shipped example is a smile the classical model
cannot price admissibly: it matches every quoted vol and still implies
a negative probability density in the wing.

The comparison this run prints has two axes, and both matter:

    1. Does the model match the quoted vols?   (RMSE, in bp)
    2. Is the density it implies admissible?   (negative density?)

A model can win on either one by sacrificing the other, so neither
number means anything on its own. See README.md, which is explicit
about the trade-off the LSV fit makes on the shipped example.

THE MODEL (Bang, D. (2018), "Local stochastic volatility: shaken, not
stirred"): the forward is built as F_t = G^{-1}(M_t - mu), where M_t is
a pure normal-SABR process priced by Bang's closed-form Proposition 1,
G is the Lamperti transform of a local-vol function sigma(f), and mu is
solved (not fitted) so the model's mean forward returns to F. Free
parameters: alpha0, rho, nu, beta.

Usage:
    python run_calibration.py                          # the shipped example
    python run_calibration.py --smile my_smile.csv     # your own data
    python run_calibration.py --no-density-penalty     # fit vols only
    python run_calibration.py --outdir results_run2

The LSV fit takes a couple of minutes: every residual evaluation of the
4-parameter least-squares re-prices the whole smile through the
reduced-form quadrature bridge and re-solves mu by bisection inside it.

Outputs (into --outdir, default "results/"):
    sabr_lv_summary.csv    both models' parameters, fit errors and verdicts
    <name>_comparison.png  both fits and both implied densities
"""
import argparse
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibrate import calibrate_sabr_normal
from calibrate_full_lsv import calibrate_full_lsv, price_smile
from lsv_density import NOISE_FRACTION, lsv_density
from normal_sabr_proposition1 import implied_normal_vol_from_price
from sabr import sabr_normal_vol
from sabr_density import sabr_density
from smile_data import DEFAULT_SMILE_PATH, load_smile, strikes_and_vols

# Both densities are evaluated on this one grid, well past the quoted
# strikes: the classical model's failure mode lives in the wing, so a
# check confined to the quoted range would call an arbitraged fit clean.
DENSITY_WIDTH_BP = 900
DENSITY_N_POINTS = 220


def _verdict(density, mid_strikes, F, label):
    """Apply the project's noise floor and describe what the density does.

    A dip counts as real arbitrage only if it is deeper than
    NOISE_FRACTION (1%) of this density's own peak - shallower dips are
    finite-difference and quadrature noise, since the second difference
    divides two nearly equal option prices by dK^2.
    """
    peak = float(density.max())
    mask = density < -NOISE_FRACTION * peak
    n_negative = int(mask.sum())
    offsets = (mid_strikes - F) * 10000

    if n_negative:
        region = f"[{offsets[mask].min():.0f}, {offsets[mask].max():.0f}] bp"
        verdict = f"ARBITRAGE: {n_negative} pts below the noise floor, offsets {region}"
    else:
        region = "-"
        verdict = "arbitrage-free on this grid"

    return {
        f"{label}_n_negative": n_negative,
        f"{label}_n_negative_raw": int((density < 0).sum()),
        f"{label}_min_density": float(density.min()),
        f"{label}_max_density": peak,
        f"{label}_min_over_peak": float(density.min()) / peak,
        f"{label}_region": region,
        f"{label}_verdict": verdict,
    }


def fit_both(smile, density_penalty=True):
    """Fit classical Hagan and full LSV to the same smile, check both."""
    F = smile["forward"]
    T = smile["expiry_years"]
    strikes, market_vols = strikes_and_vols(smile)
    strikes = np.asarray(strikes)
    market_vols = np.asarray(market_vols)
    offsets_bp = np.asarray(smile["offsets_bp"])

    # --- Tier 1: classical Hagan, closed form, milliseconds ------------
    alpha_h, rho_h, nu_h = calibrate_sabr_normal(F, T, strikes, market_vols)
    hagan_vols = np.array([sabr_normal_vol(F, K, T, alpha_h, rho_h, nu_h) for K in strikes])
    hagan_rmse_bp = float(np.sqrt(np.mean((hagan_vols - market_vols) ** 2)) * 10000)

    # --- Tier 2: full LSV ----------------------------------------------
    # Start from Hagan's answer. calibrate_full_lsv bounds nu at 2.0, so
    # clip the starting guess into bounds or least_squares rejects it.
    started = time.time()
    x0 = [alpha_h, min(max(rho_h, -0.99), 0.99), min(nu_h, 1.99), 0.5]
    alpha0, rho, nu, beta = calibrate_full_lsv(F, T, strikes, market_vols, x0,
                                               density_penalty=density_penalty)
    lsv_prices, mu, mean_forward = price_smile(alpha0, rho, nu, beta, F, T, strikes)
    lsv_vols = np.array([implied_normal_vol_from_price(p, F, K, T)
                         for p, K in zip(lsv_prices, strikes)])
    lsv_rmse_bp = float(np.sqrt(np.mean((lsv_vols - market_vols) ** 2)) * 10000)
    seconds = time.time() - started

    # --- Both densities, one shared grid -------------------------------
    lo = offsets_bp.min() - DENSITY_WIDTH_BP
    hi = offsets_bp.max() + DENSITY_WIDTH_BP
    dense_strikes = F + np.linspace(lo, hi, DENSITY_N_POINTS) / 10000

    mid_h, density_h = sabr_density(F, T, alpha_h, rho_h, nu_h, dense_strikes)
    mid_l, density_l = lsv_density(F, T, alpha0, rho, nu, beta, mu, dense_strikes)

    row = {
        "name": smile["name"],
        "source": smile["source"],
        "forward_pct": F * 100,
        "expiry_years": T,
        "n_strikes": len(offsets_bp),
        "density_penalty": density_penalty,
        "hagan_alpha_bp": alpha_h * 10000,
        "hagan_rho": rho_h,
        "hagan_nu": nu_h,
        "hagan_rmse_bp": hagan_rmse_bp,
        "lsv_alpha0_bp": alpha0 * 10000,
        "lsv_rho": rho,
        "lsv_nu": nu,
        "lsv_beta": beta,
        "lsv_mu_bp": mu * 10000,
        "lsv_rmse_bp": lsv_rmse_bp,
        "lsv_mean_forward_error": mean_forward - F,
        "lsv_fit_seconds": seconds,
    }
    row.update(_verdict(density_h, mid_h, F, "hagan"))
    row.update(_verdict(density_l, mid_l, F, "lsv"))
    row.update({
        "_F": F, "_offsets_bp": offsets_bp, "_market_vols": market_vols,
        "_hagan_vols": hagan_vols, "_lsv_vols": lsv_vols,
        "_mid_h": mid_h, "_density_h": density_h,
        "_mid_l": mid_l, "_density_l": density_l,
    })
    return row


def plot_comparison(row, outdir):
    F, T = row["_F"], row["expiry_years"]
    offsets_bp = row["_offsets_bp"]

    fig, (ax_smile, ax_density) = plt.subplots(1, 2, figsize=(13, 4.8))

    ax_smile.scatter(offsets_bp, row["_market_vols"] * 10000, color="C1", zorder=5,
                     label="quoted smile")
    fine = np.linspace(offsets_bp.min(), offsets_bp.max(), 200)
    ax_smile.plot(fine, [sabr_normal_vol(F, F + o / 10000, T,
                                         row["hagan_alpha_bp"] / 10000,
                                         row["hagan_rho"], row["hagan_nu"]) * 10000
                         for o in fine],
                  color="C0", label=f"Hagan  (RMSE {row['hagan_rmse_bp']:.3f}bp)")
    ax_smile.plot(offsets_bp, row["_lsv_vols"] * 10000, color="C2", linestyle="--",
                  marker="o", markersize=3,
                  label=f"full LSV  (RMSE {row['lsv_rmse_bp']:.3f}bp)")
    ax_smile.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax_smile.set_xlabel("Strike offset from forward (bp)")
    ax_smile.set_ylabel("Normal implied vol (bp)")
    ax_smile.set_title("Fit to the quoted vols")
    ax_smile.legend(fontsize=8)

    off_h = (row["_mid_h"] - F) * 10000
    off_l = (row["_mid_l"] - F) * 10000
    ax_density.plot(off_h, row["_density_h"], color="C0", linestyle="--",
                    label="Hagan implied density")
    ax_density.plot(off_l, row["_density_l"], color="C2", label="full LSV implied density")
    ax_density.axhline(0, color="black", linewidth=1)
    ax_density.axvspan(offsets_bp.min(), offsets_bp.max(), color="C1", alpha=0.10,
                       label="quoted strike range")
    if row["hagan_n_negative"]:
        mask = row["_density_h"] < -NOISE_FRACTION * row["hagan_max_density"]
        ax_density.fill_between(off_h, row["_density_h"], 0, where=mask,
                                color="red", alpha=0.45, label="negative density (arbitrage)")
    if row["lsv_n_negative"]:
        mask = row["_density_l"] < -NOISE_FRACTION * row["lsv_max_density"]
        ax_density.fill_between(off_l, row["_density_l"], 0, where=mask,
                                color="darkred", alpha=0.45)
    ax_density.set_xlabel("Strike offset from forward (bp)")
    ax_density.set_ylabel("Probability density (per unit rate)")
    ax_density.set_title("Implied density (Breeden-Litzenberger)")
    ax_density.legend(fontsize=8)

    fig.suptitle(f"{row['name']}   F={row['forward_pct']:.3f}%  T={T:g}y   "
                 f"Hagan: {row['hagan_verdict'].split(':')[0]}   |   "
                 f"LSV: {row['lsv_verdict'].split(':')[0]}")
    fig.tight_layout()
    path = os.path.join(outdir, f"{_slug(row['name'])}_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _slug(name):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()


CSV_FIELDS = ["name", "source", "forward_pct", "expiry_years", "n_strikes",
              "density_penalty",
              "hagan_alpha_bp", "hagan_rho", "hagan_nu", "hagan_rmse_bp",
              "hagan_n_negative", "hagan_n_negative_raw", "hagan_min_density",
              "hagan_max_density", "hagan_min_over_peak", "hagan_region", "hagan_verdict",
              "lsv_alpha0_bp", "lsv_rho", "lsv_nu", "lsv_beta", "lsv_mu_bp",
              "lsv_rmse_bp", "lsv_mean_forward_error", "lsv_fit_seconds",
              "lsv_n_negative", "lsv_n_negative_raw", "lsv_min_density",
              "lsv_max_density", "lsv_min_over_peak", "lsv_region", "lsv_verdict"]


def report(row):
    print(f"{row['name']}")
    print(f"  source        {row['source']}")
    print(f"  forward       {row['forward_pct']:.4f}%")
    print(f"  expiry        {row['expiry_years']:g}y")
    print(f"  LSV objective {'vols + density penalty' if row['density_penalty'] else 'vols only'}")
    print()
    print(f"Hagan:    alpha={row['hagan_alpha_bp']:.2f}bp  rho={row['hagan_rho']:.4f}  "
          f"nu={row['hagan_nu']:.4f}")
    print(f"full LSV: alpha0={row['lsv_alpha0_bp']:.2f}bp  rho={row['lsv_rho']:.4f}  "
          f"nu={row['lsv_nu']:.4f}  beta={row['lsv_beta']:.4f}  mu={row['lsv_mu_bp']:.2f}bp")
    print(f"          (fitted in {row['lsv_fit_seconds']:.0f}s; mean-forward error "
          f"{row['lsv_mean_forward_error']:.2e})")
    print()
    print("offset_bp   quoted_bp     hagan_bp   hagan_err       lsv_bp     lsv_err")
    for offset, market, hv, lv in zip(row["_offsets_bp"], row["_market_vols"],
                                      row["_hagan_vols"], row["_lsv_vols"]):
        print(f"{offset:9.0f}   {market * 10000:9.2f}   {hv * 10000:10.2f}  "
              f"{(hv - market) * 10000:10.3f}   {lv * 10000:10.2f}  "
              f"{(lv - market) * 10000:10.3f}")
    print()
    print("                       Hagan          full LSV")
    print(f"  vol fit RMSE   {row['hagan_rmse_bp']:12.4f}bp {row['lsv_rmse_bp']:14.4f}bp")
    print(f"  min/peak       {row['hagan_min_over_peak']:12.2%} "
          f"{row['lsv_min_over_peak']:15.2%}   (1% noise floor)")
    print(f"  neg. pts       {row['hagan_n_negative']:12d} {row['lsv_n_negative']:15d}")
    print()
    print(f"  Hagan:    {row['hagan_verdict']}")
    print(f"  full LSV: {row['lsv_verdict']}")


def main():
    parser = argparse.ArgumentParser(
        description="Fit classical Hagan and full LSV to one smile and compare "
                    "both fits and both implied densities.")
    parser.add_argument("--smile", default=DEFAULT_SMILE_PATH,
                        help="smile CSV to fit (default: the shipped example)")
    parser.add_argument("--no-density-penalty", action="store_true",
                        help="fit the LSV model to the vols only, with no negative-density "
                             "penalty in the objective")
    parser.add_argument("--outdir", default="results",
                        help="output directory (default: results)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    smile = load_smile(args.smile)
    print(f"Fitting {smile['name']} ({len(smile['offsets_bp'])} quoted strikes).")
    print("The LSV optimizer takes a couple of minutes...\n")

    row = fit_both(smile, density_penalty=not args.no_density_penalty)
    report(row)
    print()
    print(f"saved {plot_comparison(row, args.outdir)}")

    path = os.path.join(args.outdir, "sabr_lv_summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(row)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
