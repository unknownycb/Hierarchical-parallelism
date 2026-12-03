import json
import unittest
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401
import numpy as np

from leap.config import get_spec


class StartFileTests(unittest.TestCase):
    def test_offset100_heldout_filtered_starts(self):
        path = Path("/zr/YCB/LEAP/long_eval/starts/cube_n100_val5_max100_mindist08.json")
        data = json.loads(path.read_text())
        rows = np.asarray(data["rows"], dtype=np.int64)
        self.assertEqual(len(rows), 100)
        spec = get_spec("cube")
        high = json.loads(
            Path("/zr/YCB/LEAP/high_pre/runs/high_mlp_mse/split.json").read_text()
        )
        allowed = set(int(x) for x in high["val_episodes"])
        with h5py.File(spec.h5_path, "r") as f:
            ep = f["ep_idx"][:]
            step = f["step_idx"][:]
            block = f["privileged_block_0_pos"][:]
        goal = rows + 100
        self.assertTrue(np.all(ep[goal] == ep[rows]))
        self.assertTrue(np.all(step[goal] == step[rows] + 100))
        self.assertTrue(set(int(x) for x in ep[rows]) <= allowed)
        dist = np.linalg.norm(block[rows] - block[goal], axis=1)
        self.assertGreaterEqual(float(dist.min()), 0.08)


if __name__ == "__main__":
    unittest.main()
