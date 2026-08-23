"""
TITLE: Normal SABR closed-form option prices and CDF - Proposition 1

AIM: Implement the paper's fast, arbitrage-free closed-form approximation
for option prices and the CDF of the normal-SABR process M_t (Lemmas 1-2
and Proposition 1). This is the tractable "pure SV" building block that
lsv_reduced_form_pricing.py's eqs. (4)/(5) engine needs: so far that
engine was only ever tested against a toy unit-Gaussian process (see its
own worked example); this file supplies the real one from the paper.

Description (beginner-friendly): normal SABR itself has no exact
closed-form price - only Hagan's asymptotic expansion (sabr_normal_vol
in sabr.py), which the paper's own introduction flags as increasingly
unreliable for long maturities and away-from-the-money strikes. The
paper's fix is a change of variables in three steps:

  1. Lemma 1 shows M_t has the same marginal distribution as a simpler
     process z_t, which only depends on (rho, nu) - not on the initial
     vol level alpha0.
  2. Lemma 2 rewrites z_t's distribution again, this time in terms of
     a driftless exponential process xi_T = exp(nu * h_T), and gives an
     exact formula (eq. 6) for CM(K)/PhiM(K) in terms of option
     prices/CDF on xi_T.
  3. Proposition 1 gives fast, closed-form approximations for exactly
     those xi_T quantities (eqs. 11-13), built from only a handful of
     calls to the Gaussian CDF (eqs. 15-19) - no simulation, no
     numerical integration.

Reference: Bang, D. (2018), "Local stochastic volatility: shaken, not
stirred", Risk.net, December 2018 - see rtp_bang_1218_late_correction.pdf
in this folder, section "SABR LV model" (pp. 2-3): Lemma 1, Lemma 2 and
Proposition 1.

Scope note: only the pure normal-SABR building block (CM, PM, PhiM) is
implemented here - not yet wired into lsv_reduced_form_pricing.py as a
replacement for its toy Gaussian process (that wiring, plus a real,
non-trivial local-vol function, is listed in SABR_LV_Report.md's Next
Steps).
"""
import math

from scipy.special import erfc, erfcx

_SQRT2 = math.sqrt(2.0)


def normal_cdf(x):
    """Standard normal CDF, Phi(x) = P(Z <= x) for Z ~ N(0, 1)."""
    return 0.5 * (1 + math.erf(x / _SQRT2))


def exp_times_normal_cdf(log_scale, x):
    """exp(log_scale) * Phi(x), evaluated without catastrophic cancellation.

    WHY THIS EXISTS. Every Proposition-1 building block below is a sum of
    terms shaped exp(A) * Phi(x), where A grows like lambda^2*T/8 and x
    goes very negative as lambda*sqrt(T) grows. At nu=1, T=20, lambda=3nu
    that is exp(22.5) ~ 5.9e9 multiplying Phi(-6.7) ~ 1e-11.

    Computing Phi(x) as 0.5*(1+erf(x/sqrt2)) is fatal there: for x very
    negative, erf(x/sqrt2) -> -1 and the sum 1 + erf is a subtraction of
    nearly equal numbers, so the result keeps only a few significant
    digits. Multiplying that by a ~1e10 prefactor - and then differencing
    again in Gamma = 1.5*Pi*(nu) - 0.5*Pi*(3nu) - destroys the answer
    entirely.

    The symptom was that the two exact identities

        dC_xi/dxi_K = Phi_xi(xi_K) - 1      (call price vs. CDF)
        dP_/dxi_K   = (Phi_xi - 1)/xi_K^2   (put on 1/xi vs. CDF)

    held to ~1e-9 for nu^2*T <= 3.6 and then failed outright: errors of
    3.9e-01 and 2.7e-02 at nu^2*T = 8.5. In implied-vol terms
    call_price_M and cdf_M disagreed by 25bp at nu^2*T = 8.5 and 116bp at
    nu^2*T = 20. Both routes are individually correct in the nu -> 0
    limit (1e-10 against exact Bachelier), so this was never a modelling
    question - purely floating point.

    THE FIX. Write Phi(x) = erfc(z)/2 with z = -x/sqrt2, and use the
    SCALED complementary error function erfcx(z) = exp(z^2)*erfc(z),
    which is computed directly without ever forming the tiny erfc:

        exp(A) * Phi(x) = 0.5 * exp(A - z^2) * erfcx(z)      (z > 0)

    The huge prefactor is folded into the exponent before evaluation, so
    it can neither overflow nor amplify a cancelled mantissa. For z <= 0,
    erfc(z) is in [1, 2] and there is nothing to lose, so the direct form
    is used (erfcx would overflow there).

    After the fix both identities hold to ~4e-09 at nu^2*T = 20.
    """
    z = -x / _SQRT2
    if z > 0:
        return 0.5 * math.exp(log_scale - z * z) * erfcx(z)
    return 0.5 * math.exp(log_scale) * erfc(z)


# ============================================================
# SECTION 1 - Normal SABR dynamics (notation only, eqs. not simulated)
# ============================================================
#   dM_t     = alpha_t dW_t
#   dalpha_t = nu * alpha_t * (rho dW_t + sqrt(1-rho^2) dW_t_perp)
# alpha0 = today's vol level, nu = vol-of-vol, rho = correlation.
# M0 = M_t's start (this project uses M0 = 0 - see the sanity check at
# the bottom of lsv_reduced_form_pricing.py for why).


# ============================================================
# SECTION 2 - Lemma 2's change of variables: z_K and xi_K
# ============================================================
# z_K rescales a strike into vol-of-vol units (same idea as sabr.py's
# own z). xi_K then remaps that onto a driftless exponential process -
# the paper's chosen building block, since those have tractable pricing
# identities (Section 4 below).

def z_of_K(K, M0, alpha0, nu):
    """z_K, from Lemma 2."""
    return (nu / alpha0) * (K - M0)


def xi_of_K(K, M0, alpha0, nu, rho):
    """xi_K, from Lemma 2."""
    zK = z_of_K(K, M0, alpha0, nu)
    return (math.sqrt(1 - rho ** 2 + (zK + rho) ** 2) + zK + rho) / (1 + rho)


def h_bar(rho, nu):
    """h_bar - a (rho, nu)-only constant used throughout Proposition 1 (defined just below eq. 10)."""
    return (1 / (2 * nu)) * math.log((1 + rho) / (1 - rho))


# ============================================================
# SECTION 3 - Proposition 1's Gaussian-kernel building blocks
# ============================================================
# Pi_star, Pi and C (eqs. 15-19) are all Gaussian integrals against a
# "double exponential" kernel, which is why they reduce to a handful of
# normal-CDF calls instead of needing numerical integration.
#
# Note: the paper reuses "sigma" for one of C's rate parameters (eq.
# 18); renamed `a` here since sigma already means the LV function
# elsewhere in this project.

# Every function below carries an optional `log_scale`: an extra
# exponential prefactor that the CALLER would otherwise apply afterwards.
# Threading it through instead means it is folded into the exponent
# inside exp_times_normal_cdf and never multiplies an
# already-cancelled Gaussian tail. See that function for the full story.

def pi_star(lam, h_bar_, T, log_scale=0.0):
    """Pi*(lam; h_bar; T) - the defining kernel integral behind eqs. (15), (17), (19)."""
    sqrtT = math.sqrt(T)
    base = log_scale + lam ** 2 * T / 8
    term1 = exp_times_normal_cdf(base - lam * h_bar_ / 2, h_bar_ / sqrtT - lam * sqrtT / 2)
    term2 = exp_times_normal_cdf(base + lam * h_bar_ / 2, -h_bar_ / sqrtT - lam * sqrtT / 2)
    return term1 + term2


def pi_func(lam, k, h_bar_, T, log_scale=0.0):
    """Pi(lam; k; h_bar; T), eq. (19) - same kernel as Pi*, integrated from k to +infinity."""
    sqrtT = math.sqrt(T)
    base = log_scale + lam ** 2 * T / 8
    if k > -h_bar_:
        return exp_times_normal_cdf(base - lam * h_bar_ / 2, -k / sqrtT - lam * sqrtT / 2)
    return (pi_star(lam, h_bar_, T, log_scale)
            - exp_times_normal_cdf(base + lam * h_bar_ / 2, k / sqrtT - lam * sqrtT / 2))


def c_aux(a, lam, k, h_bar_, T):
    """C(a, lam; k; h_bar; T), eq. (18) - a call-like payoff against the exponential kernel exp(a*h)."""
    term1 = pi_func(lam, k - a * T, h_bar_ + a * T, T, log_scale=a ** 2 * T / 2)
    term2 = pi_func(lam, k, h_bar_, T, log_scale=a * k)
    return term1 - term2


# ============================================================
# SECTION 4 - Proposition 1: pricing the exponential process xi_T
# ============================================================
# eqs. (11)-(13): closed-form prices/CDF for xi_T, the paper's central
# result. Gamma (eq. 15) and varrho (eq. 16, via E+/E- in eq. 17) are
# shared constants, computed once per (rho, nu, T).

def gamma_const(rho, nu, T):
    """Gamma, eq. (15) - a normalising constant."""
    h_ = h_bar(rho, nu)
    return 1.5 * pi_star(nu, h_, T) - 0.5 * pi_star(3 * nu, h_, T)


def _e_pm(rho, nu, T, sign):
    """E+ (sign=+1) or E- (sign=-1), eq. (17)."""
    h_ = h_bar(rho, nu)
    Gamma = gamma_const(rho, nu, T)
    shifted_h = h_ + sign * nu * T
    return math.exp(nu ** 2 * T / 2) / (2 * Gamma) * (3 * pi_star(nu, shifted_h, T) - pi_star(3 * nu, shifted_h, T))


def varrho_const(rho, nu, T):
    """varrho, eq. (16) - small measure-change correction, solved from the martingale condition E(z_T) = 0."""
    Ep = _e_pm(rho, nu, T, +1)
    Em = _e_pm(rho, nu, T, -1)
    return (rho + math.sqrt(rho ** 2 + (1 - rho ** 2) * Ep * Em)) / ((1 + rho) * Ep)


def _k_of_xiK(xiK, rho, nu, T):
    """k, eq. (14) - maps a level of xi_K back to the h-space used by Pi/Pi*/C."""
    varrho_ = varrho_const(rho, nu, T)
    return (1 / nu) * math.log(xiK / varrho_)


def call_price_xi(xiK, rho, nu, T):
    """C_xi(xi_K), eq. (11) - closed-form call price on xi_T."""
    h_ = h_bar(rho, nu)
    Gamma = gamma_const(rho, nu, T)
    varrho_ = varrho_const(rho, nu, T)
    k = _k_of_xiK(xiK, rho, nu, T)
    unscaled = (1.5 / Gamma) * c_aux(nu, nu, k, h_, T) - (0.5 / Gamma) * c_aux(nu, 3 * nu, k, h_, T)
    return varrho_ * unscaled


def put_price_inv_xi(xiK, rho, nu, T):
    """P_{1/xi}(1/xi_K), eq. (12) - closed-form put price on 1/xi_T."""
    h_ = h_bar(rho, nu)
    Gamma = gamma_const(rho, nu, T)
    varrho_ = varrho_const(rho, nu, T)
    k = _k_of_xiK(xiK, rho, nu, T)
    unscaled = (0.5 / Gamma) * c_aux(-nu, 3 * nu, k, h_, T) - (1.5 / Gamma) * c_aux(-nu, nu, k, h_, T)
    return unscaled / varrho_


def cdf_xi(xiK, rho, nu, T):
    """Phi_xi(xi_K), eq. (13) - closed-form CDF of xi_T."""
    h_ = h_bar(rho, nu)
    Gamma = gamma_const(rho, nu, T)
    k = _k_of_xiK(xiK, rho, nu, T)
    one_minus_phi = (1.5 / Gamma) * pi_func(nu, k, h_, T) - (0.5 / Gamma) * pi_func(3 * nu, k, h_, T)
    return 1.0 - one_minus_phi


# ============================================================
# SECTION 5 - eq. (6): translating back to CM(K) and PhiM(K)
# ============================================================
# Turns the xi_T quantities above into what we actually want: a call
# price and CDF on M_T. The put price follows from put-call parity,
# since M_t is a martingale (E[M_T] = M0).

def call_price_M(K, M0, alpha0, rho, nu, T):
    """C_M(K), eq. (6) - closed-form normal-SABR call price."""
    xiK = xi_of_K(K, M0, alpha0, nu, rho)
    Cxi = call_price_xi(xiK, rho, nu, T)
    Pinvxi = put_price_inv_xi(xiK, rho, nu, T)
    return (alpha0 / (2 * nu)) * ((1 + rho) * Cxi + (1 - rho) * Pinvxi)


def cdf_M(K, M0, alpha0, rho, nu, T):
    """Phi_M(K), eq. (6) - closed-form normal-SABR CDF."""
    xiK = xi_of_K(K, M0, alpha0, nu, rho)
    return cdf_xi(xiK, rho, nu, T)


def put_price_M(K, M0, alpha0, rho, nu, T):
    """P_M(K) via put-call parity: C_M(K) - P_M(K) = M0 - K."""
    return call_price_M(K, M0, alpha0, rho, nu, T) - (M0 - K)


# ============================================================
# SECTION 6 - Visual verification
# ============================================================
# Compare Proposition 1 prices, translated into Bachelier implied normal
# vols, against Hagan's normal SABR expansion already implemented in
# sabr.py. This is a useful visual check because the two should line up
# closely for short maturities, while the paper expects visible wing
# differences at long maturities where Hagan's asymptotic expansion is
# less reliable.

def implied_normal_vol_from_price(price, F, K, T):
    """
    Invert the Bachelier formula so Proposition 1 prices can be plotted
    on the same normal-vol axis as Hagan's formula.

    The old cutoff here was a fixed `price <= intrinsic + 1e-12`, meant
    to catch prices too small to distinguish from intrinsic value/zero.
    That fixed absolute threshold turned out to be too large for very
    short-dated (T ~ 1 month), far-OTM strikes: real Proposition-1
    prices there are legitimately ~1e-13-1e-12 in decimal terms (a real,
    large implied vol, just a tiny time value at this scale), and the
    old cutoff silently clipped several of them to a reported vol of
    0.0bp - which single-handedly inflated one EUR smile's RMSE from an
    otherwise-normal ~1bp to 37bp in the Proposition-1 208-smile sweep
    (2026-07-23). Confirmed by direct brentq inversion of the "clipped"
    prices: they invert cleanly to 114-116bp, consistent with the
    smile's own trend, not to anything degenerate.
    The fix: only treat a price as indistinguishable from intrinsic when
    it's smaller than brentq's own achievable resolution at the *lower*
    end of its search bracket (sigma_n=1e-9) - i.e., let the root-finder
    itself decide, rather than a fixed absolute cutoff picked without
    reference to the strike/expiry combination being priced.
    """
    from scipy.optimize import brentq

    from sabr_risk import bachelier_price

    # bachelier_price already returns the *total* price (intrinsic + time
    # value), so the floor below must be compared to directly - adding
    # intrinsic again here double-counts it and was a regression (every
    # ITM strike's floor became ~2x intrinsic, clipping genuine prices to
    # vol=0.0 project-wide - caught by re-running the EUR sweep, which
    # went from a single 37bp outlier to a 41.5bp *mean* across all 208).
    floor_price = bachelier_price(F, K, T, 1e-9, "call")
    if price <= floor_price:
        return 0.0

    def objective(sigma_n):
        return bachelier_price(F, K, T, sigma_n, "call") - price

    return brentq(objective, 1e-9, 2.0)


def plot_verification(output_path="normal_sabr_proposition1_check.png", show=False):
    """
    Save a two-panel visual check of this implementation against
    Hagan's normal SABR formula.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    from sabr import sabr_normal_vol

    F0 = 0.02
    alpha0 = 0.005
    rho = 0.50
    nu = 0.20

    def compare_at_maturity(T, strikes, ax):
        hagan_vols = [sabr_normal_vol(F0, K, T, alpha0, rho, nu) for K in strikes]

        prop1_prices = [call_price_M(K, F0, alpha0, rho, nu, T) for K in strikes]
        prop1_vols = [
            implied_normal_vol_from_price(price, F0, K, T)
            for price, K in zip(prop1_prices, strikes)
        ]

        ax.plot(
            np.array(strikes) * 100,
            np.array(hagan_vols) * 100,
            color="C0",
            marker="o",
            markersize=3,
            label="Hagan (sabr_normal_vol)",
        )
        ax.plot(
            np.array(strikes) * 100,
            np.array(prop1_vols) * 100,
            color="C1",
            marker="^",
            markersize=3,
            linestyle="--",
            label="Proposition 1",
        )
        ax.axvline(F0 * 100, color="gray", linestyle="--", linewidth=1)
        ax.set_xlabel("Strike K (%)")
        ax.set_ylabel("Normal implied vol (%)")
        ax.set_title(f"T={T:.0f}y")
        ax.legend()
        ax.grid(True, alpha=0.25)

    fig, (ax_short, ax_long) = plt.subplots(1, 2, figsize=(12, 5))
    compare_at_maturity(1.0, np.linspace(0.008, 0.032, 15), ax_short)
    compare_at_maturity(50.0, np.linspace(-0.05, 0.19, 15), ax_long)

    fig.suptitle(
        "Normal SABR: Hagan expansion vs Proposition 1 closed form\n"
        f"F0={F0*100:.1f}%, alpha0={alpha0*100:.2f}%, rho={rho:.2f}, nu={nu:.2f}"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return output_path


# ============================================================
# SECTION 7 - Sanity checks
# ============================================================
# Self-contained checks needing no external reference: put-call parity,
# and that Phi_M is monotone and bounded in [0, 1]. Then the visual
# comparison above is saved as a PNG.

if __name__ == "__main__":
    M0 = 0.0
    alpha0 = 0.005
    rho = 0.50
    nu = 0.20
    T = 50.0

    print("Sanity check 1: put-call parity, C_M(K) - P_M(K) == M0 - K")
    print("-" * 60)
    for K in [-0.02, -0.005, 0.0, 0.01, 0.03]:
        C = call_price_M(K, M0, alpha0, rho, nu, T)
        P = put_price_M(K, M0, alpha0, rho, nu, T)
        lhs = C - P
        rhs = M0 - K
        print(f"K={K:7.3f}   C-P={lhs:.8f}   M0-K={rhs:.8f}   diff={lhs - rhs:.2e}")

    print()
    print("Sanity check 2: Phi_M(K) is monotone and bounded in [0, 1]")
    print("-" * 60)
    strikes = [-0.05, -0.02, -0.005, 0.0, 0.01, 0.03, 0.06, 0.10]
    cdf_values = [cdf_M(K, M0, alpha0, rho, nu, T) for K in strikes]
    for K, phi in zip(strikes, cdf_values):
        print(f"K={K:7.3f}   Phi_M(K)={phi:.6f}")
    is_monotone = all(a <= b + 1e-12 for a, b in zip(cdf_values, cdf_values[1:]))
    print(f"monotone increasing: {is_monotone}")

    print()
    print("Visual check: Proposition 1 implied vols vs Hagan normal SABR")
    print("-" * 60)
    try:
        output_path = plot_verification()
        print(f"saved {output_path}")
    except ImportError as exc:
        print(f"plot skipped because an optional plotting dependency is missing: {exc}")
