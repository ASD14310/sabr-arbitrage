"""
TITLE: SABR risk sensitivities (vega, vanna, volga, delta) - Section 3.2

AIM: Section 3.2 of the paper ("Managing smile risk") turns the SABR
smile into option risk: how the price of an option on this smile moves
when each SABR parameter moves. This file computes those sensitivities
for the normal (Bachelier) SABR variant - the one calibrated to the
normal-quoted swaption smiles - via finite differences
on the priced option, exactly as the paper's footnote to eq. 3.6
describes ("In practice risks are calculated by finite differences ...
this saves differentiating complex formulas such as 2.17a-2.17c").

Reference: Hagan, Kumar, Lesniewski, Woodward (2002), eqs. 3.5-3.10.

    vega  = dV/dalpha   (eq. 3.6/3.7a) - risk to the vol level changing
    vanna = dV/drho     (eq. 3.8a)     - risk to the skew changing
    volga = dV/dnu      (eq. 3.8b)     - risk to the smile changing
    delta_sticky_strike = dV/dF, alpha/rho/nu held fixed (eq. 3.9)
    delta_sticky_atm    = dV/dF, sigma_ATM/rho/nu held fixed (eq. 3.10)

Built on sabr_normal_vol (sabr.py) - the beta=0 formula used throughout
this project's real-data work - and a Bachelier pricer, since the
market data (and hence alpha) is quoted in normal-vol terms, not
lognormal.
"""
import math

from sabr import sabr_normal_vol

_SQRT2PI = math.sqrt(2 * math.pi)


def _phi(x):
    """Standard normal pdf."""
    return math.exp(-0.5 * x ** 2) / _SQRT2PI


def _Phi(x):
    """Standard normal cdf."""
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bachelier_price(F, K, T, sigma_n, option_type="call"):
    """
    Undiscounted Bachelier (normal-model) European option price - the
    normal-vol counterpart to Black's formula (eq. 2.4a-2.4c), used
    here since sabr_normal_vol's output is a normal vol, not lognormal.
    """
    if sigma_n <= 0 or T <= 0:
        intrinsic = (F - K) if option_type == "call" else (K - F)
        return max(intrinsic, 0.0)

    d = (F - K) / (sigma_n * math.sqrt(T))
    if option_type == "call":
        return (F - K) * _Phi(d) + sigma_n * math.sqrt(T) * _phi(d)
    else:
        return (K - F) * _Phi(-d) + sigma_n * math.sqrt(T) * _phi(d)


def bachelier_vega(F, K, T, sigma_n):
    """dPrice/dsigma_n - the @BS/@sigma_B factor in eq. 3.6. Same for call and put."""
    d = (F - K) / (sigma_n * math.sqrt(T))
    return math.sqrt(T) * _phi(d)


def _time_term_normal(rho, nu, T):
    """Time-correction factor in sabr_normal_vol's ATM limit (eq. B.70a at K=F)."""
    return 1 + (2 - 3 * rho ** 2) / 24 * nu ** 2 * T


def alpha_from_atm_normal(sigma_atm, rho, nu, T):
    """
    Invert sigma_ATM = alpha * time_term(rho, nu, T) for alpha - needed
    for the sticky-ATM delta (eq. 3.10), which holds sigma_ATM fixed
    rather than alpha itself as F moves.

    Unlike the lognormal case (eq. 2.18), time_term here doesn't depend
    on alpha or F at all (beta=0 removes the F^(1-beta) local-vol
    factor), so the inversion is exact, not iterative.
    """
    return sigma_atm / _time_term_normal(rho, nu, T)


def sabr_normal_risks(F, K, T, alpha, rho, nu, option_type="call", bump=1e-4):
    """
    Vega, vanna, volga, and both delta variants (eqs. 3.6-3.10) for one
    option, computed by central finite differences on the priced option:
    bump each SABR parameter in turn, reprice via
    bachelier_price(F, K, T, sabr_normal_vol(...)), and divide by the
    bump size - exactly the "bump and reprice" approach the paper
    describes in its footnote to eq. 3.6.

    bump: relative bump size for alpha/nu/F (used as alpha*bump etc.);
    absolute for rho (used as-is, since rho is already O(1)).

    Returns a dict: price, vega, vanna, volga, delta_sticky_strike,
    delta_sticky_atm.
    """
    def price_at(F_, alpha_, rho_, nu_):
        sigma = sabr_normal_vol(F_, K, T, alpha_, rho_, nu_)
        return bachelier_price(F_, K, T, sigma, option_type)

    price = price_at(F, alpha, rho, nu)

    # --- vega: dV/dalpha --------------------------------------------------
    d_alpha = alpha * bump
    vega = (price_at(F, alpha + d_alpha, rho, nu) - price_at(F, alpha - d_alpha, rho, nu)) / (2 * d_alpha)

    # --- vanna: dV/drho ----------------------------------------------------
    d_rho = bump
    vanna = (price_at(F, alpha, rho + d_rho, nu) - price_at(F, alpha, rho - d_rho, nu)) / (2 * d_rho)

    # --- volga: dV/dnu -------------------------------------------------
    d_nu = nu * bump
    volga = (price_at(F, alpha, rho, nu + d_nu) - price_at(F, alpha, rho, nu - d_nu)) / (2 * d_nu)

    # --- delta, sticky-strike (eq. 3.9): alpha, rho, nu held fixed --------
    d_F = F * bump if F != 0 else bump
    delta_sticky_strike = (price_at(F + d_F, alpha, rho, nu) - price_at(F - d_F, alpha, rho, nu)) / (2 * d_F)

    # --- delta, sticky-ATM (eq. 3.10): sigma_ATM, rho, nu held fixed -------
    # Re-derive alpha at each bumped F so the ATM vol stays fixed. Since
    # _time_term_normal doesn't depend on F, alpha_from_atm_normal returns
    # the *same* alpha at F+dF and F-dF (equal to the original alpha) -
    # i.e. under beta=0 the two deltas below are identical. This is the
    # eq. 3.10 counterpart to the flat, beta=1 backbone the paper notes
    # makes this correction term vanish, and it matches this project's
    # Section 11 finding that beta=0 normal-SABR doesn't depend on F.
    sigma_atm = sabr_normal_vol(F, F, T, alpha, rho, nu)
    alpha_atm_fixed = alpha_from_atm_normal(sigma_atm, rho, nu, T)
    delta_sticky_atm = (
        price_at(F + d_F, alpha_atm_fixed, rho, nu) - price_at(F - d_F, alpha_atm_fixed, rho, nu)
    ) / (2 * d_F)

    return {
        "price": price,
        "vega": vega,
        "vanna": vanna,
        "volga": volga,
        "delta_sticky_strike": delta_sticky_strike,
        "delta_sticky_atm": delta_sticky_atm,
    }
