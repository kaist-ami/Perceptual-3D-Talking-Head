"""Check the MTM evaluator on an aligned sequence with a single lip opening."""
import csv
from pathlib import Path
import tempfile
import unittest

import matplotlib
import numpy as np

matplotlib.use("Agg")
from evaluate_MTM import ddtw, process_sequences


class MTMTests(unittest.TestCase):
    def test_matching_lip_motion(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            gt, pred, out = base / "gt", base / "pred", base / "output"
            gt.mkdir()
            pred.mkdir()
            frames = np.zeros((25, 5023, 3), dtype=np.float32)
            frames[12, 3531, 1] = 1.0
            # Ground truth is downsampled by two in the evaluator.
            np.save(gt / "seq.npy", np.repeat(frames, 2, axis=0))
            np.save(pred / "seq_condition_A.npy", frames)
            process_sequences(gt, pred, out, out / "results.csv")
            with (out / "results.csv").open(newline="") as stream:
                rows = list(csv.reader(stream))
            self.assertEqual(rows[1][1:], ["0.00", "1", "0"])
            self.assertEqual(rows[-1][1], "0.00")
            self.assertTrue((out / "dtw_seq_condition_A.png").is_file())

    def test_scalar_derivative_cost(self):
        distance, _ = ddtw(np.array([0., 1.]), np.array([0., 3.]))
        self.assertEqual(distance, 2.0)
