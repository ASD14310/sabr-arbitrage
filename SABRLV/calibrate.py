"""
TITLE: SABR calibration - fitting (alpha, rho, nu) to a market smile

AIM: sabr.py can only compute a model smile from parameters you already
know. This file does the opposite: given a real market smile (strikes
and their vols), it searches for the (alpha, rho, nu) that make the
SABR formula match the market as closely as possible. beta is not
searched over - it's fixed by market convention beforehand (see
SABR_Model_Report.md section 5).

Two versions, one per formula in sabr.py: calibrate_sabr for the
lognormal formula, calibrate_sabr_normal for the normal/Bachelier one.
"""
import numpy as np
from scipy.optimize import least_squares

from sabr import sabr_implied_vol, sabr_normal_vol


# --- Lognormal SABR calibration ----------------------------------------

def calibrate_sabr(F, T, beta, strikes, market_vols):
    """
    F, T: forward and time to expiry for this smile
    beta: fixed (not calibrated)
    strikes, market_vols: parallel lists/arrays for this expiry

    Returns (alpha, rho, nu).
    """
    strikes = np.asarray(strikes, dtype=float)
    market_vols = np.asarray(market_vols, dtype=float)

    # "residuals" = how wrong the model is at each strike, for a given
    # guess of (alpha, rho, nu). least_squares below adjusts the guess
    # until these are all as close to zero as possible.
    def residuals(params):
        alpha, rho, nu = params
        model_vols = [
            sabr_implied_vol(F, K, T, alpha, beta, rho, nu) for K in strikes
        ]
        return np.array(model_vols) - market_vols

    # rough starting guess: alpha from ATM vol (eq. 2.18 with nu=rho=0),
    # rho=0 (no skew), nu=0.5 (moderate vol-of-vol)
    atm_vol_guess = np.interp(F, strikes, market_vols)
    alpha0 = atm_vol_guess * F ** (1 - beta)
    x0 = [alpha0, 0.0, 0.5]

    # bounds keep the optimizer inside the domain the formula is valid for:
    # alpha, nu > 0 and |rho| < 1 strictly
    lower = [1e-6, -0.999, 1e-6]
    upper = [np.inf, 0.999, np.inf]

    result = least_squares(residuals, x0, bounds=(lower, upper))
    alpha, rho, nu = result.x
    return alpha, rho, nu


# --- Normal (Bachelier) SABR calibration --------------------------------

def calibrate_sabr_normal(F, T, strikes, market_vols):
    """
    Fit normal-SABR (alpha, rho, nu) to a market smile, beta fixed at 0.

    F, T: forward and time to expiry for this smile
    strikes, market_vols: parallel lists/arrays of strike and normal
        (basis-point) vol for this expiry

    Returns (alpha, rho, nu).

    Same least_squares skeleton as calibrate_sabr above, but fits
    sabr_normal_vol instead (beta isn't a free parameter here - it's
    fixed at 0, so it's not part of the residuals/bounds/x0 below).
    """
    strikes = np.asarray(strikes, dtype=float)
    market_vols = np.asarray(market_vols, dtype=float)
    # Defensive filter, matching calibrate_proposition1_normal's: drop any
    # (strike, vol) pair with vol<=0 before fitting. smile_data.py
    # already excludes 0.0-quoted ("not quoted here") cells at load time,
    # so this is a second line of defense for callers that bypass it.
    keep = market_vols > 0
    if not keep.all():
        strikes, market_vols = strikes[keep], market_vols[keep]

    def residuals(params):
        alpha, rho, nu = params
        model_vols = [
            sabr_normal_vol(F, K, T, alpha, rho, nu) for K in strikes
        ]
        return np.array(model_vols) - market_vols

    # rough starting guess: alpha from ATM vol (beta=0 collapses eq. B.70a's
    # time-correction term to 1 at leading order), rho=0, nu=0.5
    alpha0 = np.interp(F, strikes, market_vols)
    x0 = [alpha0, 0.0, 0.5]

    lower = [1e-6, -0.999, 1e-6]
    upper = [np.inf, 0.999, np.inf]

    result = least_squares(residuals, x0, bounds=(lower, upper))
    alpha, rho, nu = result.x
    return alpha, rho, nu
