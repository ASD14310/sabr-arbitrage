"""
TITLE: Provenance check - the shipped smiles are what the generator says

AIM: `data/*.csv` are synthetic, and `data/make_example_smiles.py`
documents exactly which SABR parameters produced them. That claim is
only worth anything if it is checked, so this regenerates every shipped
smile from its documented parameters and asserts the file on disk
matches, quote for quote.

It also asserts the two properties the packages' examples rely on:
the well-posed smile has a low nu^2*T, and the stressed one has the
high nu^2*T that produces the classical model's negative density.
"""
import importlib.util
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(HERE)
sys.path.insert(0, PACKAGE_ROOT)

from smile_data import load_smile  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "make_example_smiles", os.path.join(PACKAGE_ROOT, "data", "make_example_smiles.py"))
make_example_smiles = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_example_smiles)

print("Checking every shipped smile against its documented generator\n")

for smile_spec in make_example_smiles.SMILES:
    path = os.path.join(PACKAGE_ROOT, "data", smile_spec["filename"])
    on_disk = load_smile(path)
    regenerated = make_example_smiles.build(smile_spec)

    nu2T = smile_spec["nu"] ** 2 * smile_spec["expiry_years"]
    print(f"{smile_spec['filename']}")
    print(f"  generator: alpha={smile_spec['alpha'] * 1e4:.0f}bp  rho={smile_spec['rho']}  "
          f"nu={smile_spec['nu']}  T={smile_spec['expiry_years']:g}y   nu^2*T={nu2T:.2f}")

    assert on_disk["forward"] == smile_spec["forward"], "forward in file != generator"
    assert on_disk["expiry_years"] == smile_spec["expiry_years"], "expiry in file != generator"
    assert len(on_disk["offsets_bp"]) == len(regenerated), (
        f"{path}: file has {len(on_disk['offsets_bp'])} quotes, generator produces "
        f"{len(regenerated)}")

    for (offset, vol), file_offset, file_vol in zip(regenerated, on_disk["offsets_bp"],
                                                    on_disk["vols_bp"]):
        assert offset == file_offset, f"{path}: offset {file_offset} != generated {offset}"
        assert abs(vol - file_vol) < 1e-9, (
            f"{path}: at {offset}bp the file quotes {file_vol}bp but the generator "
            f"produces {vol}bp - regenerate with make_example_smiles.py")

    print(f"  {len(regenerated)} quotes match the generator exactly")

# --- The two regimes the examples exist to demonstrate ------------------
by_name = {s["filename"]: s for s in make_example_smiles.SMILES}

well_posed = by_name["example_smile.csv"]
nu2T_well_posed = well_posed["nu"] ** 2 * well_posed["expiry_years"]
assert nu2T_well_posed < 1.3, (
    f"the default example should sit inside the well-posed regime "
    f"(nu^2*T={nu2T_well_posed:.2f}, expected < 1.3)")

stressed = by_name["example_smile_stressed.csv"]
nu2T_stressed = stressed["nu"] ** 2 * stressed["expiry_years"]
assert nu2T_stressed > 9.0, (
    f"the stressed example needs nu^2*T above ~9 for the classical density to go "
    f"genuinely negative (got {nu2T_stressed:.2f}) - see ARBITRAGE.md")

print(f"\nregimes: well-posed nu^2*T={nu2T_well_posed:.2f}, "
      f"stressed nu^2*T={nu2T_stressed:.2f}")
print("all checks passed")
