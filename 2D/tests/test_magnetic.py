"""Coverage, error handling, and independent synthetic collapse checks."""

import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"source"/"packed_hyperbolic_standalone"))
from packed_hyperbolic.magnetic import SIZES, response_table, fit_collapse


class MagneticDataTests(unittest.TestCase):
    def test_all_documented_sizes_have_full_response_tables(self):
        for size in SIZES:
            with self.subTest(size=size):
                rows = response_table(size)
                self.assertTrue(all(int(r["n_sources"]) == 512 for r in rows))
                self.assertTrue(all(int(r["n_masses"]) == 17 for r in rows))

    def test_missing_size_is_an_error_not_a_two_curve_fallback(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(FileNotFoundError, "N=100711"):
                response_table(100711, tmp)

    def synthetic(self, directory):
        # Independent SI calculation: Phi0=h/(2e), pitch=one micrometre.
        flux_factor = 1e-9*1e-12/(6.62607015e-34/(2*1.602176634e-19))
        alpha, gamma = 1.1, .002
        for n in SIZES:
            path = Path(directory)/f"shift_N{n}.csv"
            with path.open("w", newline="") as f:
                out = csv.writer(f)
                out.writerow(("B_nT", "max_abs_R_delta", "paired_source_jackknife_se",
                              "maximizing_m2_over_J", "n_masses", "n_sources"))
                out.writerow((0, 0, 0, "all", 17, 512))
                for b in (.5, 1., 2., 3.):
                    y = gamma*(flux_factor*b)**2*n**(2*alpha)
                    out.writerow((b, y, .02*y, 4, 17, 512))
        return alpha, gamma

    def test_fit_recovers_known_synthetic_exponent_and_prefactor(self):
        with TemporaryDirectory() as tmp:
            alpha, gamma = self.synthetic(tmp)
            fit = fit_collapse(tmp)
            self.assertAlmostEqual(fit["alpha"], alpha, places=7)
            self.assertAlmostEqual(fit["gamma"], gamma, places=8)
            self.assertEqual(fit["points"], 16)
            self.assertTrue(np.isfinite(fit["alpha_standard_error"]))

    def test_nonfinite_input_is_rejected(self):
        with TemporaryDirectory() as tmp:
            self.synthetic(tmp)
            path = Path(tmp)/"shift_N100711.csv"
            with path.open() as stream:
                rows = list(csv.DictReader(stream))
            rows[1]["max_abs_R_delta"] = "nan"
            with path.open("w", newline="") as f:
                out = csv.DictWriter(f, fieldnames=list(rows[0]))
                out.writeheader()
                out.writerows(rows)
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                response_table(100711, tmp)


if __name__ == "__main__":
    unittest.main()
