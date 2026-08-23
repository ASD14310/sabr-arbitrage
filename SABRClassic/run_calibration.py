"""
TITLE: SABRClassic end-to-end run - calibrate classical Hagan normal-SABR
to one smile and check the fit for arbitrage

AIM: One command that takes a smile file, fits the classical model to
it, scores the fit, reconstructs the implied probability density the
fit produces, and reports whether that density goes negative - i.e.
whether a fit that matches every quoted vol is nevertheless
inadmissible.

The model is Hagan, Kumar, Lesniewski & Woodward (2002), "Managing
Smile Risk", Appendix B.5 eq. B.70a - the normal (Bachelier) special
case, beta = 0, which is the convention for normal-quoted rates
products. It is a closed-form asymptotic approximation: a fit costs
milliseconds.

Usage:
    python run_calibration.py                        # the shipped example smile
    python run_calibration.py --smile my_smile.csv   # your own data
    python run_calibration.py --outdir results_run2

Outputs (into --outdir, default "results/"):
    sabr_classic_summary.csv   fitted parameters, fit error, arbitrage verdict
    <name>_fit.png             market vs. fitted smile, and the implied density
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")  # write files without needing a display
import matplotlib.pyplot as plt
import numpy as np

from calibrate import calibrate_sabr_normal
from sabr import sabr_normal_vol
from sabr_density import check_density
from smile_data import DEFAULT_SMILE_PATH, load_smile, strikes_and_vols

# Density-check grid. Deliberately much wider than the quoted range:
# classical SABR's failure mode is a negative density in the WINGS,
# outside where the market quotes, so a check confined to the quoted
# points would report an arbitraged fit as clean.
DENSITY_WIDTH_BP = 900
DENSITY_N_POINTS = 1200


def fit_smile(smile):
    """Calibrate (alpha, rho, nu) to one smile and run the density check."""
    F = smile["forward"]
    T = smile["expiry_years"]
    strikes, market_vols = strikes_and_vols(smile)
    strikes = np.asarray(strikes)
    market_vols = np.asarray(market_vols)
    offsets_bp = np.asarray(smile["offsets_bp"])

    alpha, rho, nu = calibrate_sabr_normal(F, T, strikes, market_vols)

    model_vols = np.array([sabr_normal_vol(F, K, T, alpha, rho, nu) for K in strikes])
    errors_bp = (model_vols - market_vols) * 10000
    rmse_bp = float(np.sqrt(np.mean(errors_bp ** 2)))

    lo = offsets_bp.min() - DENSITY_WIDTH_BP
    hi = offsets_bp.max() + DENSITY_WIDTH_BP
    dense_strikes = F + np.linspace(lo, hi, DENSITY_N_POINTS) / 10000
    density = check_density(F, T, alpha, rho, nu, dense_strikes)

    return {
        "name": smile["name"],
        "source": smile["source"],
        "forward_pct": F * 100,
        "expiry_years": T,
        "n_strikes": len(offsets_bp),
        "alpha_bp": alpha * 10000,
        "rho": rho,
        "nu": nu,
        "nu2T": nu ** 2 * T,
        "rmse_bp": rmse_bp,
        "max_abs_error_bp": float(np.max(np.abs(errors_bp))),
        "n_negative": density["n_negative"],
        "n_negative_raw": density["n_negative_raw"],
        "min_density": density["min_density"],
        "max_density": density["max_density"],
        "min_over_peak": density["min_density"] / density["max_density"],
        "verdict": density["verdict"],
        "_F": F,
        "_offsets_bp": offsets_bp,
        "_market_vols": market_vols,
        "_model_vols": model_vols,
        "_density": density,
    }


def plot_fit(row, outdir):
    """Market points vs. the fitted smile, and the density that fit implies."""
    F, T = row["_F"], row["expiry_years"]
    offsets_bp = row["_offsets_bp"]
    density = row["_density"]

    fig, (ax_smile, ax_density) = plt.subplots(1, 2, figsize=(12, 4.6))

    ax_smile.scatter(offsets_bp, row["_market_vols"] * 10000, color="C1",
                     zorder=5, label="quoted smile")
    fine_offsets = np.linspace(offsets_bp.min(), offsets_bp.max(), 200)
    fine_vols = [sabr_normal_vol(F, F + o / 10000, T, row["alpha_bp"] / 10000,
                                 row["rho"], row["nu"]) * 10000
                 for o in fine_offsets]
    ax_smile.plot(fine_offsets, fine_vols, color="C0", label="Hagan normal-SABR fit")
    ax_smile.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax_smile.set_xlabel("Strike offset from forward (bp)")
    ax_smile.set_ylabel("Normal implied vol (bp)")
    ax_smile.set_title(f"Fit to the quoted points: RMSE {row['rmse_bp']:.3f}bp")
    ax_smile.legend(fontsize=8)

    mid_offsets = (density["mid_strikes"] - F) * 10000
    ax_density.plot(mid_offsets, density["density"], color="C0",
                    label="implied density (Breeden-Litzenberger)")
    ax_density.axhline(0, color="black", linewidth=1)
    ax_density.axvspan(offsets_bp.min(), offsets_bp.max(), color="C1", alpha=0.10,
                       label="quoted strike range")
    if row["n_negative"]:
        mask = density["density"] < -0.01 * density["max_density"]
        ax_density.fill_between(mid_offsets, density["density"], 0, where=mask,
                                color="red", alpha=0.45,
                                label="negative density (arbitrage)")
    ax_density.set_xlabel("Strike offset from forward (bp)")
    ax_density.set_ylabel("Probability density (per unit rate)")
    ax_density.set_title(row["verdict"])
    ax_density.legend(fontsize=8)

    fig.suptitle(f"{row['name']}   "
                 f"F={row['forward_pct']:.3f}%  T={row['expiry_years']:g}y  "
                 f"alpha={row['alpha_bp']:.1f}bp  rho={row['rho']:.3f}  nu={row['nu']:.3f}")
    fig.tight_layout()
    path = os.path.join(outdir, f"{_slug(row['name'])}_fit.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _slug(name):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()


CSV_FIELDS = ["name", "source", "forward_pct", "expiry_years", "n_strikes",
              "alpha_bp", "rho", "nu", "nu2T", "rmse_bp", "max_abs_error_bp",
              "n_negative", "n_negative_raw", "min_density", "max_density",
              "min_over_peak", "verdict"]


def report(row):
    print(f"{row['name']}")
    print(f"  source        {row['source']}")
    print(f"  forward       {row['forward_pct']:.4f}%")
    print(f"  expiry        {row['expiry_years']:g}y")
    print()
    print(f"Hagan normal-SABR fit:  alpha={row['alpha_bp']:.2f}bp  "
          f"rho={row['rho']:.4f}  nu={row['nu']:.4f}   (nu^2*T = {row['nu2T']:.2f})")
    print()
    print("offset_bp   quoted_bp    model_bp    error_bp")
    for offset, market, model in zip(row["_offsets_bp"], row["_market_vols"],
                                     row["_model_vols"]):
        print(f"{offset:9.0f}   {market * 10000:9.2f}   {model * 10000:9.2f}   "
              f"{(model - market) * 10000:9.3f}")
    print()
    print(f"Fit quality:   RMSE = {row['rmse_bp']:.4f}bp, "
          f"max |error| = {row['max_abs_error_bp']:.4f}bp")
    print(f"Density check: {row['verdict']}")
    print(f"               min = {row['min_density']:.4f}, "
          f"peak = {row['max_density']:.1f}, "
          f"min/peak = {row['min_over_peak']:+.2%} "
          f"(the 1% noise floor is what separates real arbitrage from "
          f"finite-difference noise)")
    print(f"               {row['n_negative_raw']} grid points negative before the "
          f"floor, {row['n_negative']} after")


def main():
    parser = argparse.ArgumentParser(
        description="Calibrate classical Hagan normal-SABR to one smile and check "
                    "the fit for arbitrage.")
    parser.add_argument("--smile", default=DEFAULT_SMILE_PATH,
                        help="smile CSV to fit (default: the shipped example)")
    parser.add_argument("--outdir", default="results",
                        help="output directory (default: results)")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    row = fit_smile(load_smile(args.smile))
    report(row)
    print()
    print(f"saved {plot_fit(row, args.outdir)}")

    path = os.path.join(args.outdir, "sabr_classic_summary.csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(row)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
