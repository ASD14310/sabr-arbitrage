import os
import sys

# Put the package root on sys.path so the test scripts in tests/ can
# import the model modules (sabr, calibrate, ...) by their plain names.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
