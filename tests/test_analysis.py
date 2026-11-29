"""编码端分析器测试：制码、调度约束、端点补零与往返。"""

import json
import unittest
from pathlib import Path

import numpy as np

from segmdct import AnalysisEncoder, SeamLibrary, WindowError, analyze_signal, split_bands

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


class AnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(SAMPLE.read_text(encoding="utf-8"))
        cls.lib = SeamLibrary.from_mapping(cls.data["hop"], cls.data["seams"])
        cls.signal = np.asarray(cls.data["signal"], dtype=np.float64)
        cls.schedule = [tuple(row) for row in cls.data["schedule"]]

    def test_full_roundtrip_within_tolerance(self):
        frames, err = analyze_signal(
            self.signal, self.schedule, self.lib, atol=self.data["limits"]["atol"]
        )
        self.assertEqual([f.index for f in frames], [0, 1, 2, 3, 4])
        self.assertLessEqual(err, self.data["limits"]["atol"])
        # 帧绝对起点 = index*N - N。
        for f in frames:
            self.assertEqual(f.start, f.index * self.data["hop"] - self.data["hop"])

    def test_endpoint_zero_extension(self):
        # 帧 0 的流外左半与帧 4 的流外右半必须按补零参与变换；
        # 用全零信号分析时所有系数为零（零帧在有效契约下是正常数据）。
        zeros = np.zeros_like(self.signal)
        frames, err = analyze_signal(zeros, self.schedule, self.lib)
        self.assertEqual(err, 0.0)
        for f in frames:
            np.testing.assert_allclose(f.coeffs, 0.0, atol=1e-12)

    def test_incompatible_schedule_rejected(self):
        bad = [(0, "sine4", "sine4"), (1, "alternate4", "alternate4")]
        with self.assertRaises(WindowError):
            AnalysisEncoder(self.lib).encode_schedule(self.signal, bad)

    def test_non_contiguous_schedule_rejected(self):
        with self.assertRaises(WindowError):
            AnalysisEncoder(self.lib).encode_schedule(
                self.signal, [(0, "sine4", "sine4"), (2, "sine4", "sine4")]
            )

    def test_record_shape_matches_exchange(self):
        frames, _ = analyze_signal(self.signal, self.schedule, self.lib)
        rec = frames[2].as_record()
        self.assertEqual(rec[0], 2)
        self.assertEqual(rec[1], "alternate4")
        self.assertEqual(rec[2], "alternate4")
        self.assertEqual(len(rec[3]), self.data["hop"])

    def test_split_bands_partitions_coefficients(self):
        frames, _ = analyze_signal(self.signal, self.schedule, self.lib)
        bands = split_bands(frames[2], [(0, 2), (2, 4)])
        self.assertEqual([b["k"] for b in bands], [[0, 2], [2, 4]])
        merged = [c for b in bands for c in b["values"]]
        np.testing.assert_allclose(merged, frames[2].coeffs)
        with self.assertRaises(ValueError):
            split_bands(frames[2], [(0, 1), (2, 4)])  # 非无缝覆盖


if __name__ == "__main__":
    unittest.main()
