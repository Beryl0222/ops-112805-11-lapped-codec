"""保存在交换资料中的输入关系。"""

import json
from pathlib import Path
import unittest

import numpy as np


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


class ExchangeTest(unittest.TestCase):
    def test_sample_contract(self):
        d = json.loads(SAMPLE.read_text(encoding="utf-8"))
        for v in d["seams"].values():
            self.assertEqual(len(v), d["hop"])
            np.testing.assert_allclose(np.asarray(v)**2 + np.asarray(v[::-1])**2, 1)
        self.assertEqual(d["frames"][2][0], d["frames"][3][0])
        self.assertNotEqual(d["frames"][2][1], d["frames"][3][1])
        self.assertEqual(d["stream_length"], len(d["signal"]))
        first, gap, zero, late = d["bands"]
        self.assertEqual(gap["k"], late["k"])
        self.assertEqual(first["k"][1], gap["k"][0])
        self.assertTrue(zero["zero"])
        self.assertLessEqual(max(map(abs,late["values"])),gap["abs_bound"])
        mixed = d["deliveries"]["mixed"]
        header = mixed[0][1]
        self.assertEqual(header[0], d["bands"][0]["frame"])
        self.assertEqual(header[2], d["frames"][3][1])
        self.assertNotEqual(header[2], d["frames"][2][1])
        self.assertEqual(d["deliveries"]["lost"][1], ["permanent_missing", 1])
        self.assertEqual(d["schedule"][-1][0] * d["hop"], d["stream_length"])
