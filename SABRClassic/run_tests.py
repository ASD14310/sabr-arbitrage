"""
TITLE: Run this package's self-checks

AIM: The scripts in tests/ are standalone recovery/sanity checks that
assert and print rather than pytest test functions. They import the
model modules by plain name (`from sabr import ...`), so they only work
with the package root on sys.path. This runner executes each of them
in-process from here, which is what makes those imports resolve.

    python run_tests.py             # all of them
    python run_tests.py calibration # only tests whose name matches

pytest also works (`python -m pytest tests/`) - conftest.py at the
package root puts the same directory on sys.path for it.
"""
import os
import runpy
import sys
import traceback

TESTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tests")


def main():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    pattern = sys.argv[1] if len(sys.argv) > 1 else ""

    scripts = sorted(name for name in os.listdir(TESTS_DIR)
                     if name.startswith("test_") and name.endswith(".py")
                     and pattern in name)
    if not scripts:
        print(f"no test scripts in {TESTS_DIR} matching {pattern!r}")
        return 1

    failures = []
    for name in scripts:
        print("=" * 70)
        print(name)
        print("=" * 70)
        try:
            runpy.run_path(os.path.join(TESTS_DIR, name), run_name="__main__")
        except Exception:
            traceback.print_exc()
            failures.append(name)
        print()

    print("=" * 70)
    if failures:
        print(f"FAILED: {len(failures)}/{len(scripts)} - {', '.join(failures)}")
        return 1
    print(f"all {len(scripts)} test scripts passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
