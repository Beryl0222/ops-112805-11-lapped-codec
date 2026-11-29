"""窗族约束与 MDCT/IMDCT 原语测试。"""

import unittest

import numpy as np

from segmdct import (
    SeamLibrary,
    WindowError,
    analysis_kernel,
    build_window,
    check_seam_pair,
    imdct,
    mdct,
)


class WindowTest(unittest.TestCase):
    def setUp(self):
        self.hop = 4
        self.lib = SeamLibrary.from_mapping(
            self.hop,
            {
                "sine": [0.19509032201612825, 0.5555702330196022,
                         0.8314696123025452, 0.9807852804032304],
                "alt": [0.3090169943749474, 0.5877852522924731,
                        0.8090169943749475, 0.9510565162951535],
            },
        )

    def test_seam_mirror_complement(self):
        for vec in self.lib.seams.values():
            np.testing.assert_allclose(vec**2 + vec[::-1] ** 2, 1.0)

    def test_invalid_seam_rejected(self):
        with self.assertRaises(WindowError):
            SeamLibrary.from_mapping(4, {"bad": [0.1, 0.2, 0.3, 0.4]})
        with self.assertRaises(WindowError):
            SeamLibrary.from_mapping(4, {"neg": [-0.1, 0.5, 0.8, 0.9]})
        with self.assertRaises(WindowError):
            SeamLibrary.from_mapping(3, {"len": [0.1, 0.5, 0.9]})

    def test_window_layout(self):
        w = build_window(self.lib, "sine", "alt")
        np.testing.assert_allclose(w[:4], self.lib.vector("sine"))
        np.testing.assert_allclose(w[4:], self.lib.vector("alt")[::-1])

    def test_seam_pair_identity_rule(self):
        # 同一交界 ID：合法。
        check_seam_pair(self.lib, "sine", "sine")
        # 不同 ID：长度恰好匹配也不相容。
        with self.assertRaises(WindowError):
            check_seam_pair(self.lib, "sine", "alt")
        with self.assertRaises(WindowError):
            check_seam_pair(self.lib, "unknown", "sine")


class TransformTest(unittest.TestCase):
    def test_kernel_orthogonality(self):
        for n in (1, 2, 4, 8, 16):
            k = analysis_kernel(n)
            self.assertEqual(k.shape, (2 * n, n))
            np.testing.assert_allclose(k.T @ k, n * np.eye(n), atol=1e-12)

    def test_roundtrip_single_window_chain(self):
        n = 8
        rng = np.random.default_rng(7)
        # 标准正弦平方根窗 v[n] = sin(pi/(2N)*(n+0.5))
        v = np.sin(np.pi / (2 * n) * (np.arange(n) + 0.5))
        lib = SeamLibrary(n, {"s": v})
        kernel = analysis_kernel(n)
        length = 5 * n
        signal = rng.standard_normal(length)
        rebuilt = np.zeros(length)
        for j in range(length // n + 1):
            start = j * n - n
            seg = np.zeros(2 * n)
            lo, hi = max(start, 0), min(start + 2 * n, length)
            seg[lo - start : hi - start] = signal[lo:hi]
            w = lib.window("s", "s")
            rebuilt[lo:hi] += imdct(mdct(seg, w, kernel), w, kernel)[
                lo - start : hi - start
            ]
        np.testing.assert_allclose(rebuilt, signal, atol=1e-12)

    def test_mixed_window_roundtrip(self):
        # 换窗序列：交界 ID 首尾相接即可完全重建。
        n = 4
        lib = SeamLibrary.from_mapping(
            n,
            {
                "a": [0.19509032201612825, 0.5555702330196022,
                      0.8314696123025452, 0.9807852804032304],
                "b": [0.3090169943749474, 0.5877852522924731,
                      0.8090169943749475, 0.9510565162951535],
            },
        )
        kernel = analysis_kernel(n)
        schedule = [("a", "a"), ("a", "b"), ("b", "b"), ("b", "a"), ("a", "a")]
        length = 16
        rng = np.random.default_rng(11)
        signal = rng.standard_normal(length)
        rebuilt = np.zeros(length)
        for j, (sl, sr) in enumerate(schedule):
            start = j * n - n
            seg = np.zeros(2 * n)
            lo, hi = max(start, 0), min(start + 2 * n, length)
            seg[lo - start : hi - start] = signal[lo:hi]
            w = lib.window(sl, sr)
            rebuilt[lo:hi] += imdct(mdct(seg, w, kernel), w, kernel)[
                lo - start : hi - start
            ]
        np.testing.assert_allclose(rebuilt, signal, atol=1e-12)

    def test_length_match_is_not_compatibility(self):
        # 两个等长但交界不同的窗拼接，重建在接缝处失败。
        n = 4
        lib = SeamLibrary.from_mapping(
            n,
            {
                "a": [0.19509032201612825, 0.5555702330196022,
                      0.8314696123025452, 0.9807852804032304],
                "b": [0.3090169943749474, 0.5877852522924731,
                      0.8090169943749475, 0.9510565162951535],
            },
        )
        kernel = analysis_kernel(n)
        signal = np.ones(2 * n)
        # 帧 0 右交界 a，帧 1 左交界 b（不相容）；两帧在样本 [n,2n) 重叠。
        w0 = lib.window("a", "a")
        w1 = lib.window("b", "b")
        seg0 = np.concatenate([np.zeros(n), signal[:n]])
        seg1 = signal.copy()
        rebuilt = np.zeros(2 * n)
        rebuilt[n:] += imdct(mdct(seg0, w0, kernel), w0, kernel)[n:]
        rebuilt[n:] += imdct(mdct(seg1, w1, kernel), w1, kernel)[:n]
        # 合法窗对误差在 1e-12 量级；不相容窗对误差显著更大。
        self.assertGreater(np.max(np.abs(rebuilt[n:] - signal[n:])), 1e-3)


if __name__ == "__main__":
    unittest.main()
