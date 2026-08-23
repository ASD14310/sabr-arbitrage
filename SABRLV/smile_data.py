"""
TITLE: Load one volatility smile from a CSV file

AIM: Give the calibration a small, explicit data format with no vendor
dependency. A smile file carries everything a fit needs - the forward,
the expiry, and the quoted strike offsets and normal vols - in plain
text you can read and edit.

This package ships exactly one smile, `data/example_smile.csv`, which
is SYNTHETIC: generated from a documented SABR parameter set, not taken
from any market data provider. See that file's own header and
README.md for what it is and why those parameters were chosen.

FILE FORMAT
-----------
Header lines start with `#` and carry `key: value` pairs. Two keys are
required, the rest are free-form description:

    # name: long-dated stressed example
    # forward: 0.035
    # expiry_years: 20
    offset_bp,vol_bp
    -200,118.5
    -150,106.1
    ...

`forward` is a decimal rate (0.035 = 3.5%). `offset_bp` is the strike's
distance from the forward in basis points, so strike = forward +
offset_bp/10000. `vol_bp` is the NORMAL (Bachelier) implied vol in
basis points - the convention for normal-quoted rates products, which
is what beta=0 SABR is written for.

USING YOUR OWN DATA
-------------------
Any CSV in this format works:

    python run_calibration.py --smile path/to/your_smile.csv

Keep licensed market data outside the repository and point at it by
path - nothing in this package needs it committed alongside the code.
"""
import csv
import os

DEFAULT_SMILE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "data", "example_smile.csv",
)

REQUIRED_KEYS = ("forward", "expiry_years")


def load_smile(path=DEFAULT_SMILE_PATH):
    """Read one smile file into a dict.

    Returns {name, forward, expiry_years, offsets_bp, vols_bp, source},
    with offsets_bp/vols_bp parallel lists of floats. Rows quoting a
    non-positive vol are dropped: a zero in a vol column means "not
    quoted here", never a real vol of zero, and a fit must not see it.
    """
    meta, offsets_bp, vols_bp = {}, [], []

    with open(path, newline="", encoding="utf-8") as handle:
        rows = []
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                key, _, value = stripped.lstrip("#").strip().partition(":")
                if value:
                    meta[key.strip().lower()] = value.strip()
                continue
            rows.append(line)

        for row in csv.DictReader(rows):
            vol = float(row["vol_bp"])
            if vol <= 0:
                continue
            offsets_bp.append(float(row["offset_bp"]))
            vols_bp.append(vol)

    missing = [key for key in REQUIRED_KEYS if key not in meta]
    if missing:
        raise ValueError(f"{path}: smile file is missing required header key(s): "
                         f"{', '.join(missing)}")
    if len(offsets_bp) < 5:
        raise ValueError(f"{path}: only {len(offsets_bp)} quoted strikes - too few to "
                         f"identify the model's parameters")

    return {
        "name": meta.get("name", os.path.splitext(os.path.basename(path))[0]),
        "forward": float(meta["forward"]),
        "expiry_years": float(meta["expiry_years"]),
        "offsets_bp": offsets_bp,
        "vols_bp": vols_bp,
        "source": path,
    }


def strikes_and_vols(smile):
    """Convert one smile into the (strikes, vols) units the model works in:
    absolute strikes as decimal rates, and vols as decimals rather than bp."""
    forward = smile["forward"]
    strikes = [forward + offset / 10000 for offset in smile["offsets_bp"]]
    vols = [vol / 10000 for vol in smile["vols_bp"]]
    return strikes, vols


# --- Quick manual check: print the shipped smile when run directly -----

if __name__ == "__main__":
    smile = load_smile()
    print(f"{smile['name']}")
    print(f"  forward = {smile['forward'] * 100:.4f}%   expiry = {smile['expiry_years']}y   "
          f"{len(smile['offsets_bp'])} quoted strikes")
    print("  offset_bp   vol_bp")
    for offset, vol in zip(smile["offsets_bp"], smile["vols_bp"]):
        print(f"  {offset:9.0f}   {vol:6.1f}")
