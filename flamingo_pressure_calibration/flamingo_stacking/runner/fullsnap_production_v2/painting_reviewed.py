"""Receipt-checked public painter entry point for reviewed calibrations.

The radial/finite-sphere implementation is unchanged. The loader also requires
independent conservation and matching product/input hashes. Legacy products
need explicit reanalysis, rather than inheriting an eligibility status string.
"""
from pathlib import Path
import sys

REVIEW = (Path(__file__).resolve().parent.parent /
          'overlap_covariance_L1_m9_0077_20261012/AH_review_fixes_20261020')
sys.path.insert(0, str(REVIEW))
from release import load
from painting import cut_radius, profile, projected
