"""
TITLE: Calibrate the FULL LSV model (normal-SABR + local vol + drift) to
a real market smile

AIM: Every earlier script fit only *part* of the LSV model to real data
(the parent project's calibrate_proposition1_real_smile.py fit plain
normal-SABR, with no local-vol layer at all). This module fits the
whole pipeline together against a real smile:

    1. normal-SABR core:      alpha0, rho, nu
    2. local-vol shape:       beta (see "Simplifications" below)
    3. drift mu:              solved (not fit) so the model's forward
                               stays equal to the real market forward

Beginner-friendly summary:
Think of this as calibrate_proposition1_real_smile.py plus one more
moving part. Before, prices came straight from the normal-SABR formula.
Now, prices go through the local-vol "dressing" from
lsv_reduced_form_pricing.py first: for every candidate (alpha0, rho, nu,
beta), we (a) solve for the mu that keeps the model's mean forward equal
to the real market forward (same idea as the parent project's calibrate_lsv_mu_paper_lv.py),
then (b) price every strike through the LSV bridge, then (c) see how
well those prices match the market smile. The optimizer repeats this
for many candidate parameter sets until the match is as good as it can
get.

Simplifications versus paper_local_volatility.py's full eq. (21):
- Only ONE local-vol shape parameter, `beta`, a constant CEV power
  (sigma(f) ~ f^beta near the money). The paper's beta_low/beta_high
  tanh blend is dropped: within a real swaption smile's quoted range
  (+/-200bp) that blend barely moves anyway (see SABR_LV_Report.md
  Section 5.6), so a single beta captures most of the same effect with
  one parameter instead of two, avoiding a badly-identified fit.
- The high-strike wing term (eq. 21's psi part) is dropped too - it
  only matters far outside the quoted strike range.
- The regularisation eta(epsilon, f) is reused as-is from
  paper_local_volatility.py, so negative rates still work.

This keeps the number of free parameters (4) sensible for 13 market
points, and keeps every step of the pipeline short enough to actually
read.
"""
import numpy as np
from scipy.optimize import least_squares

from paper_local_volatility import eta
from lsv_reduced_form_pricing import call_price_reduced_form
from lamperti_grid import build_lamperti_grid, inverse_from_grid
from normal_sabr_proposition1 import cdf_M, implied_normal_vol_from_price
from calibrate import calibrate_sabr_normal
from sabr import sabr_normal_vol
from smile_data import load_smile, strikes_and_vols

PLOT_OUTPUT_PATH = "full_lsv_smile_fit.png"


# ============================================================
# SECTION 1 - The (simplified) local-vol shape
# ============================================================
# sigma_raw(f) = eta(epsilon, f) ** beta, then flat below/above two
# cutoffs (so the shape never blows up or hits zero far from the
# forward - the same idea as paper_local_volatility.py's f_min/f_max
# clamp), then rescaled so sigma(F) = 1.

def make_local_vol(F, beta, epsilon=0.0032, cutoff_low=None, cutoff_high=None):
    """Build a sigma(f) function for one candidate beta, anchored at F."""
    if cutoff_low is None:
        cutoff_low = F - 0.05   # floor: a mild negative-rate level
    if cutoff_high is None:
        cutoff_high = F + 0.50  # cap: far above any quoted strike

    def sigma_raw(f):
        f_clamped = min(max(f, cutoff_low), cutoff_high)
        return eta(epsilon, f_clamped) ** beta

    scale = sigma_raw(F)  # so that sigma(F) = 1

    def sigma(f):
        return sigma_raw(f) / scale

    return sigma


# ============================================================
# SECTION 2 - Solve for mu (eq. 3): keep the model's mean at F
# ============================================================
# Same idea as the parent project's calibrate_lsv_mu_paper_lv.py, just written to take
# alpha0/rho/nu/beta as arguments instead of fixed module constants, and
# with smaller grids/iteration counts - this needs to run many times
# inside the optimizer below, so it trades a little precision for speed.

def _quantile(cdf, probability, low=-0.05, high=0.05, tol=1e-9, max_iter=60, max_expand=200):
    """Bisection: find x with cdf(x) ~= probability.

    The bracket-expansion loops below used to have no iteration cap: for
    a pathological (alpha0, rho, nu, beta) candidate the optimizer tries
    mid-search, cdf(low)/cdf(high) can fail to cross `probability` no
    matter how far low/high are pushed (a near-degenerate density), and
    low/high double forever without ever reaching a genuine infinity in
    floating point terms that would stop it. That hung the GBP 208-smile
    sweep indefinitely (2026-07-23) with zero jobs completing across every
    worker. Capping at max_expand and raising turns that into a normal,
    per-smile calibration failure the batch scripts already catch."""
    for _ in range(max_expand):
        if cdf(low) <= probability:
            break
        low *= 2.0
    else:
        raise ValueError(f"_quantile: could not bracket low side for probability={probability} "
                          f"after {max_expand} expansions (stuck at low={low})")
    for _ in range(max_expand):
        if cdf(high) >= probability:
            break
        high *= 2.0
    else:
        raise ValueError(f"_quantile: could not bracket high side for probability={probability} "
                          f"after {max_expand} expansions (stuck at high={high})")
    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        if cdf(mid) < probability:
            low = mid
        else:
            high = mid
        if abs(high - low) < tol:
            break
    return 0.5 * (low + high)


def _safe_inverse_from_grid(g_value, f_grid, g_grid):
    """Same as inverse_from_grid, but clamps instead of raising if a
    quantile lands a hair outside the grid (can happen transiently while
    the optimizer is trying out extreme parameter combinations)."""
    g_value = min(max(g_value, g_grid[0]), g_grid[-1])
    return inverse_from_grid(g_value, f_grid, g_grid)


def _expected_forward(mu, cdf, f_grid, g_grid, m_low, m_high, n_bins=150):
    """Approximate E[G^{-1}(M_T - mu)], the model's mean forward."""
    step = (m_high - m_low) / n_bins
    total, total_probability = 0.0, 0.0
    for i in range(n_bins):
        left = m_low + i * step
        right = left + step
        midpoint = 0.5 * (left + right)
        probability = cdf(right) - cdf(left)
        f_value = _safe_inverse_from_grid(midpoint - mu, f_grid, g_grid)
        total += f_value * probability
        total_probability += probability
    return total / total_probability


def solve_mu(cdf, f_grid, g_grid, F, tolerance=1e-7, max_iter=50, max_expand=200):
    """Bisection: find mu such that expected_forward(mu) == F."""
    m_low = _quantile(cdf, 1e-5)
    m_high = _quantile(cdf, 1.0 - 1e-5)

    def objective(mu):
        return _expected_forward(mu, cdf, f_grid, g_grid, m_low, m_high) - F

    low, high = -0.05, 0.05
    low_value, high_value = objective(low), objective(high)
    # Same unbounded-expansion hazard as _quantile above - see that
    # function's comment. Capped here for the same reason.
    for _ in range(max_expand):
        if low_value * high_value <= 0:
            break
        low *= 2.0
        high *= 2.0
        low_value, high_value = objective(low), objective(high)
    else:
        raise ValueError(f"solve_mu: could not bracket a sign change after {max_expand} "
                          f"expansions (stuck at low={low}, high={high})")

    for _ in range(max_iter):
        mid = 0.5 * (low + high)
        mid_value = objective(mid)
        if abs(mid_value) < tolerance:
            return mid
        if low_value * mid_value <= 0:
            high, high_value = mid, mid_value
        else:
            low, low_value = mid, mid_value
    return 0.5 * (low + high)


# ============================================================
# SECTION 3 - Price one smile for a given parameter set
# ============================================================

def price_smile(alpha0, rho, nu, beta, F, T, strikes):
    """Return (model prices, mu used, mean forward achieved) for every
    strike, via the LSV bridge. The third value is only for diagnostics:
    it should equal F if solve_mu actually converged."""
    sigma = make_local_vol(F, beta)
    f_grid, g_grid = build_lamperti_grid(sigma, F, f_min=F - 0.40, f_max=F + 2.0)

    # M_T (the pure SV process) must start at 0, not F: the Lamperti
    # transform is anchored so G(F) = 0, and the two only line up if
    # M_0 = 0 too (see lsv_reduced_form_pricing.py's own worked example,
    # and the parent project's calibrate_lsv_mu_paper_lv.py, for the same convention).
    def cdf(x, expiry=T):
        return cdf_M(x, 0.0, alpha0, rho, nu, expiry)

    mu = solve_mu(lambda x: cdf(x), f_grid, g_grid, F)

    m_low = _quantile(lambda x: cdf(x), 1e-5)
    m_high = _quantile(lambda x: cdf(x), 1.0 - 1e-5)
    mean_forward_achieved = _expected_forward(mu, lambda x: cdf(x), f_grid, g_grid, m_low, m_high)

    prices = [
        call_price_reduced_form(K, sigma, F, mu, cdf, T, upper_width=0.30, n_steps=100)
        for K in strikes
    ]
    return prices, mu, mean_forward_achieved


# ============================================================
# SECTION 4 - Calibration: fit (alpha0, rho, nu, beta) to the smile
# ============================================================
# Section 6.2 of the USD/EUR comparison report found that a pure
# vol-fit least-squares here can converge to a real, unstressed
# arbitrage: at short expiries the optimizer is free to push nu and
# beta together towards their upper bounds (nu approx 1.1-2.0, beta
# approx 0.28-0.53) because that combination fits the quoted vols
# marginally better, with nothing in the objective aware that it also
# pushes the Lamperti/drift bridge outside the region where price stays
# monotonic in strike (i.e. negative Breeden-Litzenberger density).
#
# A static bound on (nu, beta) can't fix this: checking the actual
# fitted params from the 208-smile sweep (lsv_density_summary.csv /
# _eur.csv) shows arbitraged and clean smiles overlap in nu*beta - e.g.
# EUR 3m x 3m is arbitraged at nu*beta=0.306, while EUR 1m x 30y is
# clean at nu*beta=0.740. Whether a given (alpha0, rho, nu, beta, T)
# produces a negative density is a nonlinear function of the full
# parameter set, not a cut in (nu, beta) space - so this instead adds
# the real quantity (a coarse Breeden-Litzenberger density check) to
# the calibration objective directly.

DENSITY_CHECK_WIDTH_BP = 300  # matches the wing width batch_lsv_density_all_smiles.py sweeps
DENSITY_CHECK_N_POINTS = 15   # coarse vs. the 150-pt verification grid - only needs to steer the optimizer
DENSITY_PENALTY_WEIGHT = 6e-2


def _density_check_strikes(strikes):
    """Wider than the quoted strike range, so wing violations (like the
    ones the 208-smile sweep found just past the quoted range) are
    caught during calibration too, not just inside the quoted grid."""
    lo = strikes.min() - DENSITY_CHECK_WIDTH_BP / 10000
    hi = strikes.max() + DENSITY_CHECK_WIDTH_BP / 10000
    return np.linspace(lo, hi, DENSITY_CHECK_N_POINTS)


DENSITY_CHECK_N_STEPS = 150  # cheaper than the 500-1500 used for a final, precise check


def _density_check_n_steps(T):
    """Tried matching lsv_density.py's _n_steps_for(T)
    (500-1500 steps, scaled as 1/T) here too, on the theory that the
    calibration-time penalty was steering against an under-resolved
    density estimate exactly where bug #2 (see that module) says 150
    steps isn't enough. Empirically it helped but did not fix the real
    problem: re-fitting USD 3m x 3m and 3m x 6m with the T-scaled grid
    made the worst density less negative (-8.75bp -> -5.75bp, -7.33bp ->
    -6.58bp) but both smiles were still arbitraged, and the cost was
    enormous - 127s and 573s for those two smiles alone, vs. ~80-90s for
    an *entire* smile fit before, because every one of the 15 check
    points now needs up to 1500 reduced-form quadrature evaluations, per
    residual call, in a numerically-differentiated least_squares. Across
    the full 208-smile x 2-currency sweep that is not a viable calibration
    cost for a partial improvement. This confirms the report's own
    conclusion (Section 6.2): the arbitrage at these 8 points is a real
    structural limit of the LSV construction at (high nu, high beta), not
    a quadrature artifact - so the actual fix is the Hagan fallback in
    lsv_density.py's plot_one_smile, not a finer grid
    here. Kept at the cheap flat value; see DENSITY_CHECK_N_STEPS."""
    return DENSITY_CHECK_N_STEPS


def _density_shortfall(F, mu, alpha0, rho, nu, beta, T, check_strikes):
    """Central-difference Breeden-Litzenberger density on check_strikes;
    returns one value per interior point - 0 where density is
    non-negative, and the (negative) density itself where it dips
    below zero, so squaring it in the residual vector penalizes
    violations in proportion to their depth."""
    sigma = make_local_vol(F, beta)

    def cdf(x, expiry=T):
        return cdf_M(x, 0.0, alpha0, rho, nu, expiry)

    n_steps = _density_check_n_steps(T)
    dK = check_strikes[1] - check_strikes[0]
    prices = np.array([
        call_price_reduced_form(K, sigma, F, mu, cdf, T,
                                 upper_width=max(0.30, F + 1.0 - K),
                                 n_steps=n_steps)
        for K in check_strikes
    ])
    density = (prices[2:] - 2 * prices[1:-1] + prices[:-2]) / dK ** 2
    return np.minimum(density, 0.0)


def calibrate_full_lsv(F, T, strikes, market_vols, x0, density_penalty=True):
    """Least-squares fit of the 4 free parameters against market vols,
    plus (by default) a penalty on any negative implied density found
    on a coarse strike grid spanning the quoted range - see the module
    docstring above for why this replaced a static (nu, beta) bound."""
    strikes = np.asarray(strikes, dtype=float)
    market_vols = np.asarray(market_vols, dtype=float)
    check_strikes = _density_check_strikes(strikes) if density_penalty else None

    def residuals(params):
        alpha0, rho, nu, beta = params
        prices, mu, _ = price_smile(alpha0, rho, nu, beta, F, T, strikes)
        model_vols = [
            implied_normal_vol_from_price(p, F, K, T) for p, K in zip(prices, strikes)
        ]
        vol_residuals = np.array(model_vols) - market_vols
        if not density_penalty:
            return vol_residuals

        shortfall = _density_shortfall(F, mu, alpha0, rho, nu, beta, T, check_strikes)
        return np.concatenate([vol_residuals, DENSITY_PENALTY_WEIGHT * shortfall])

    # nu is capped (not left unbounded) so the optimizer can't wander into
    # pathologically fat-tailed territory where the mu-search grid above
    # would need to be implausibly wide just to explore a bad guess.
    lower = [1e-6, -0.999, 1e-6, 0.05]
    upper = [np.inf, 0.999, 2.0, 1.20]

    result = least_squares(residuals, x0, bounds=(lower, upper), diff_step=1e-3)
    return result.x  # alpha0, rho, nu, beta


# ============================================================
# SECTION 5 - Plot helper
# ============================================================

def plot_fit(offsets_bp, market_vols, hagan_vols, lsv_vols, F, alpha0, rho, nu, beta, mu):
    """Save market points against Hagan's fit and the full LSV fit."""
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    plt.scatter(offsets_bp, [v * 10000 for v in market_vols], color="C1", zorder=5, label="market points")
    plt.plot(offsets_bp, [v * 10000 for v in hagan_vols], color="C0", label="Hagan fit")
    plt.plot(offsets_bp, [v * 10000 for v in lsv_vols], color="C2", linestyle="--", label="full LSV fit")
    plt.axvline(0, color="gray", linestyle="--", linewidth=1, label="ATM")
    plt.xlabel("Strike offset from ATM (bp)")
    plt.ylabel("Normal implied vol (bp)")
    plt.title(
        "Full LSV fit\n"
        f"alpha0={alpha0*10000:.1f}bp, rho={rho:.3f}, nu={nu:.3f}, beta={beta:.3f}, mu={mu*10000:.2f}bp"
    )
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOT_OUTPUT_PATH, dpi=150)
    plt.close()
    return PLOT_OUTPUT_PATH


# ============================================================
# SECTION 6 - Run: load, fit, report
# ============================================================

def main():
    smile = load_smile()
    T = smile["expiry_years"]
    offsets_bp = smile["offsets_bp"]
    F = smile["forward"]
    strikes, market_vols = strikes_and_vols(smile)

    print(f"{smile['name']}: F={F:.6f} ({F*100:.4f}%), T={T}")
    print()

    # Hagan's fit, purely as a reference point (same as the parent project's calibrate_real_smile.py).
    alpha_h, rho_h, nu_h = calibrate_sabr_normal(F, T, strikes, market_vols)
    hagan_vols = [sabr_normal_vol(F, K, T, alpha_h, rho_h, nu_h) for K in strikes]
    print(f"Hagan fit:   alpha={alpha_h*10000:.2f}bp  rho={rho_h:.4f}  nu={nu_h:.4f}")

    # Start the LSV search from Hagan's numbers, plus a middling beta guess.
    print("Fitting the full LSV model (this involves solving for mu many")
    print("times inside the optimizer, so it takes a little while)...")
    x0 = [alpha_h, rho_h, nu_h, 0.5]
    alpha0, rho, nu, beta = calibrate_full_lsv(F, T, strikes, market_vols, x0)

    lsv_prices, mu, mean_forward_achieved = price_smile(alpha0, rho, nu, beta, F, T, strikes)
    lsv_vols = [implied_normal_vol_from_price(p, F, K, T) for p, K in zip(lsv_prices, strikes)]

    print()
    print(f"Full LSV fit: alpha0={alpha0*10000:.2f}bp  rho={rho:.4f}  nu={nu:.4f}  beta={beta:.4f}")
    print(f"Drift mu solved for this fit: {mu*10000:.4f}bp")
    print(f"Forward check: mean forward achieved={mean_forward_achieved:.6f}  target F={F:.6f}  "
          f"error={mean_forward_achieved - F:.2e}")
    print()

    print("offset_bp  market_bp  hagan_fit_bp  lsv_fit_bp  hagan_err_bp  lsv_err_bp")
    hagan_sse, lsv_sse = 0.0, 0.0
    for o, mv, hv, lv in zip(offsets_bp, market_vols, hagan_vols, lsv_vols):
        hagan_err = (hv - mv) * 10000
        lsv_err = (lv - mv) * 10000
        hagan_sse += hagan_err ** 2
        lsv_sse += lsv_err ** 2
        print(
            f"{o:9.0f}  {mv*10000:9.2f}  {hv*10000:12.2f}  "
            f"{lv*10000:10.2f}  {hagan_err:12.2f}  {lsv_err:10.2f}"
        )

    n = len(offsets_bp)
    print()
    print(f"RMSE (bp): Hagan={np.sqrt(hagan_sse/n):.3f}  Full LSV={np.sqrt(lsv_sse/n):.3f}")

    print()
    print("Plot:")
    try:
        output_path = plot_fit(offsets_bp, market_vols, hagan_vols, lsv_vols, F, alpha0, rho, nu, beta, mu)
        print(f"Saved fit comparison plot to {output_path}")
    except ImportError as exc:
        print(f"Plot skipped because matplotlib is not installed: {exc}")


if __name__ == "__main__":
    main()
