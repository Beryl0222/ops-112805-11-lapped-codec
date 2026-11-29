"""解码端流式合成测试：状态机、误差上界、更正、缺口语义与工作区。"""

import json
import unittest
from pathlib import Path

import numpy as np

from segmdct import (
    GapReason,
    RejectedReplacement,
    SampleStatus,
    SeamLibrary,
    StreamDecoder,
    WindowError,
    analyze_signal,
    replay_delivery,
)

SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


def make_case(hop=4, length=24, seed=3):
    """构造一个自洽的小型流：分析端制码后，直接喂给解码端。"""
    rng = np.random.default_rng(seed)
    signal = rng.standard_normal(length)
    v_sine = np.sin(np.pi / (2 * hop) * (np.arange(hop) + 0.5))
    v_alt = np.array(
        [0.3090169943749474, 0.5877852522924731, 0.8090169943749475, 0.9510565162951535]
    ) if hop == 4 else v_sine
    seams = {"sine": v_sine, "alt": v_alt}
    lib = SeamLibrary(hop, seams)
    n_frames = length // hop + 1
    schedule = []
    for j in range(n_frames):
        left = "sine" if j % 2 == 0 else "alt"
        right = "sine" if (j + 1) % 2 == 0 else "alt"
        schedule.append((j, left, right))
    frames, err = analyze_signal(signal, schedule, lib)
    return lib, signal, schedule, frames, err


class SynthesisRoundtripTest(unittest.TestCase):
    def test_all_frames_confirmed_equal_signal(self):
        lib, signal, schedule, frames, err = make_case()
        dec = StreamDecoder(lib)
        for f in frames:
            dec.complete_frame(f.as_record())
        dec.end_stream(len(signal))
        result = dec.read(0, len(signal))
        self.assertTrue(all(s is SampleStatus.CONFIRMED for s in result.status))
        np.testing.assert_allclose(result.values, signal, atol=1e-9)
        np.testing.assert_array_equal(result.delivered, np.arange(len(signal)))
        self.assertEqual(result.confirmed_span, (0, len(signal)))

    def test_outside_zero_after_end_marker(self):
        lib, signal, _, frames, _ = make_case()
        dec = StreamDecoder(lib)
        for f in frames:
            dec.complete_frame(f.as_record())
        dec.end_stream(len(signal))
        result = dec.read(len(signal), len(signal) + 4)
        self.assertTrue(all(s is SampleStatus.OUTSIDE for s in result.status))
        np.testing.assert_array_equal(result.values, 0.0)

    def test_reread_keeps_values_but_not_redelivered(self):
        lib, signal, _, frames, _ = make_case()
        dec = StreamDecoder(lib)
        for f in frames:
            dec.complete_frame(f.as_record())
        first = dec.read(4, 12)
        second = dec.read(4, 12)
        np.testing.assert_allclose(first.values, second.values, atol=1e-12)
        self.assertEqual(len(first.delivered), 8)
        self.assertEqual(len(second.delivered), 0)  # 已交割不再当新到
        self.assertEqual(dec.confirmed_range(), (4, 12))

    def test_adjicient_reads_share_boundary(self):
        lib, signal, _, frames, _ = make_case()
        dec = StreamDecoder(lib)
        for f in frames:
            dec.complete_frame(f.as_record())
        r1 = dec.read(0, 12)
        r2 = dec.read(12, len(signal))
        self.assertEqual(r1.confirmed_span, (0, 12))
        np.testing.assert_array_equal(r2.delivered, np.arange(12, len(signal)))
        full = dec.read(0, len(signal))
        np.testing.assert_allclose(full.values, signal, atol=1e-9)


class GapSemanticsTest(unittest.TestCase):
    def setUp(self):
        self.lib, self.signal, self.schedule, self.frames, _ = make_case()
        self.n = self.lib.hop

    def test_need_neighbor_vs_incomplete_bands(self):
        dec = StreamDecoder(self.lib)
        # 只送帧 2、3：读样本 [4,8) 还需要帧 1 的右半 -> 缺邻帧。
        dec.complete_frame(self.frames[2].as_record())
        dec.complete_frame(self.frames[3].as_record())
        result = dec.read(4, 8)
        self.assertTrue(all(s is SampleStatus.UNAVAILABLE for s in result.status))
        self.assertTrue(all(r is GapReason.NEED_NEIGHBOR for r in result.reasons))

        # 帧头先到但带未齐：与 frame 尚未知区分（INCOMPLETE_BANDS 而非
        # NEED_NEIGHBOR）。样本 [4,8) 依赖帧 1 右半与帧 2 左半，两帧帧头都在。
        dec3 = StreamDecoder(self.lib)
        f1, f2 = self.frames[1], self.frames[2]
        dec3.frame_header(1, f1.left_seam, f1.right_seam)
        dec3.frame_header(2, f2.left_seam, f2.right_seam)
        r3 = dec3.read(4, 8)
        self.assertTrue(all(s is SampleStatus.UNAVAILABLE for s in r3.status))
        self.assertTrue(
            all(r is GapReason.INCOMPLETE_BANDS for r in r3.reasons)
        )
        # 帧头已来即可给出补传所需的未知 k 区间，区别于整帧未知。
        self.assertEqual(dec3._frames[2].unknown_bands(), [(0, self.n)])

    def test_incompatible_windows_flagged(self):
        dec = StreamDecoder(self.lib)
        f1, f2 = self.frames[1], self.frames[2]
        dec.complete_frame(f1.as_record())
        # 人为制造不相容：帧 2 的左交界改成与帧 1 右交界不同的 ID。
        bad = [2, "sine" if f2.left_seam == "alt" else "alt", f2.right_seam,
               list(f2.coeffs)]
        dec.complete_frame(bad)
        result = dec.read(4, 8)
        self.assertTrue(all(s is SampleStatus.UNAVAILABLE for s in result.status))
        self.assertTrue(all(r is GapReason.INCOMPATIBLE for r in result.reasons))

    def test_permanent_missing_not_absorbed_by_end(self):
        dec = StreamDecoder(self.lib)
        for f in self.frames:
            if f.index != 1:
                dec.complete_frame(f.as_record())
        dec.mark_permanent_missing(1)
        dec.end_stream(len(self.signal))
        result = dec.read(0, len(self.signal))
        # 帧 1 覆盖样本 0..7（右半）与 4..11（左半），影响样本 0..11。
        affected = [s for s in range(len(self.signal))
                    if (s // self.n) == 1 or (s // self.n + 1) == 1]
        for offset, s in enumerate(range(len(self.signal))):
            if s in affected:
                self.assertIs(result.status[offset], SampleStatus.UNAVAILABLE)
                self.assertIs(result.reasons[offset], GapReason.PERMANENT)

    def test_late_frame_promotes_preview_to_confirmed(self):
        dec = StreamDecoder(self.lib)
        f1, f2 = self.frames[1], self.frames[2]
        dec.complete_frame(f1.as_record())
        dec.frame_header(2, f2.left_seam, f2.right_seam)
        # 高频带先缺，给一个宽松 abs_bound -> 可试听。
        dec.band({"frame": 2, "k": [0, 2], "values": list(f2.coeffs[:2])})
        dec.band({"frame": 2, "k": [2, 4], "abs_bound": 5.0})
        preview = dec.read(4, 8)
        self.assertTrue(all(s is SampleStatus.PREVIEW for s in preview.status))
        # 真实频带后到。
        dec.band({"frame": 2, "k": [2, 4], "values": list(f2.coeffs[2:])})
        confirmed = dec.read(4, 8)
        self.assertTrue(all(s is SampleStatus.CONFIRMED for s in confirmed.status))
        np.testing.assert_allclose(confirmed.values, self.signal[4:8], atol=1e-9)


class ErrorBoundTest(unittest.TestCase):
    def setUp(self):
        self.lib, self.signal, _, self.frames, _ = make_case()

    def test_bound_is_conservative(self):
        dec = StreamDecoder(self.lib)
        f1, f2 = self.frames[1], self.frames[2]
        dec.complete_frame(f1.as_record())
        dec.frame_header(2, f2.left_seam, f2.right_seam)
        true_coeffs = f2.coeffs
        dec.band({"frame": 2, "k": [0, 2], "values": list(true_coeffs[:2])})
        bound = 0.3
        dec.band({"frame": 2, "k": [2, 4], "abs_bound": bound})
        result = dec.read(4, 8)
        # 参照值是"全部系数到齐"的合成结果，而不是原始 PCM：
        # 解码器只对自己缺的那部分系数负责。
        full_dec = StreamDecoder(self.lib)
        full_dec.complete_frame(f1.as_record())
        full_dec.complete_frame(f2.as_record())
        reference = full_dec.read(4, 8).values
        true_error = np.abs(result.values - reference)
        np.testing.assert_array_less(true_error, result.error_bound + 1e-12)
        self.assertTrue(np.all(result.error_bound > 0))

    def test_bound_covers_worst_case_bounded_coeffs(self):
        # 蒙特卡洛：未知带系数在 abs_bound 内任意取值，与试听值（未知带填零）
        # 的偏差都不得越过声明的逐样本包络。
        rng = np.random.default_rng(17)
        f1, f2 = self.frames[1], self.frames[2]
        bound = 0.35

        def preview_decoder():
            dec = StreamDecoder(self.lib)
            dec.complete_frame(f1.as_record())
            dec.frame_header(2, f2.left_seam, f2.right_seam)
            dec.band({"frame": 2, "k": [0, 2], "values": list(f2.coeffs[:2])})
            dec.band({"frame": 2, "k": [2, 4], "abs_bound": bound})
            return dec

        base = preview_decoder().read(4, 8).values
        envelope = preview_decoder().read(4, 8).error_bound
        for _ in range(400):
            dec = StreamDecoder(self.lib)
            dec.complete_frame(f1.as_record())
            dec.frame_header(2, f2.left_seam, f2.right_seam)
            dec.band({"frame": 2, "k": [0, 2], "values": list(f2.coeffs[:2])})
            dec.band({
                "frame": 2, "k": [2, 4],
                "values": list(rng.uniform(-bound, bound, 2)),
            })
            realized = dec.read(4, 8).values
            np.testing.assert_array_less(
                np.abs(realized - base), envelope + 1e-12
            )

    def test_two_local_bounds_sum_not_independent_pass(self):
        # 同一采样点的两帧各带一份误差：合成误差上界是两帧局部包络之和，
        # 即使每份单独很小，也不能把合成结果标成确认。
        dec = StreamDecoder(self.lib)
        f1, f2 = self.frames[1], self.frames[2]
        n = self.lib.hop
        for f in (f1, f2):
            dec.frame_header(f.index, f.left_seam, f.right_seam)
            dec.band({"frame": f.index, "k": [0, 2], "values": list(f.coeffs[:2])})
            dec.band({"frame": f.index, "k": [2, 4], "abs_bound": 0.3})
        result = dec.read(4, 8)
        self.assertTrue(all(s is SampleStatus.PREVIEW for s in result.status))
        # 直接核对求和性质：样本 s 的合成上界 = 帧1右半局部包络 + 帧2左半局部包络。
        _, env1 = dec._frame_contribution(1)
        _, env2 = dec._frame_contribution(2)
        expected = np.array([
            env1[n + (s % n)] + env2[s % n] for s in range(4, 8)
        ])
        np.testing.assert_allclose(result.error_bound, expected, atol=1e-12)
        # 每一份局部包络单独都小于合成上界：不能各自达标就判合成达标。
        self.assertTrue(np.all(env2[:n] < result.error_bound + 1e-12))

    def test_no_bound_means_unavailable(self):
        dec = StreamDecoder(self.lib)
        f1, f2 = self.frames[1], self.frames[2]
        dec.complete_frame(f1.as_record())
        dec.frame_header(2, f2.left_seam, f2.right_seam)  # 无任何带、无上界
        result = dec.read(4, 8)
        self.assertTrue(all(s is SampleStatus.UNAVAILABLE for s in result.status))
        self.assertTrue(np.all(np.isinf(result.error_bound)))

    def test_explicit_zero_band(self):
        dec = StreamDecoder(self.lib)
        f1, f2 = self.frames[1], self.frames[2]
        dec.complete_frame(f1.as_record())
        dec.frame_header(2, f2.left_seam, f2.right_seam)
        dec.band({"frame": 2, "k": [0, 2], "values": list(f2.coeffs[:2])})
        dec.band({"frame": 2, "k": [2, 4], "zero": True})
        # 真实系数若不全为零，合成值会偏离但状态仍是确认（契约声明为零）。
        result = dec.read(4, 8)
        self.assertTrue(all(s is SampleStatus.CONFIRMED for s in result.status))


class ReplacementTest(unittest.TestCase):
    def setUp(self):
        self.lib, self.signal, _, self.frames, _ = make_case()

    def _feed_all(self, dec):
        for f in self.frames:
            dec.complete_frame(f.as_record())
        dec.end_stream(len(self.signal))

    def test_replacement_before_delivery_accepted(self):
        dec = StreamDecoder(self.lib)
        dec.complete_frame(self.frames[2].as_record())
        f2 = self.frames[2]
        new_rec = [2, f2.left_seam, f2.right_seam, list(f2.coeffs + 0.5)]
        outcome = dec.replace_frame(new_rec)
        self.assertNotIsInstance(outcome, RejectedReplacement)

    def test_replacement_after_delivery_rejected_and_preserved(self):
        dec = StreamDecoder(self.lib)
        self._feed_all(dec)
        before = dec.read(4, 12)
        delivered_before = set(dec.delivered_positions())
        f2 = self.frames[2]
        new_rec = [2, f2.left_seam, f2.right_seam, list(f2.coeffs + 0.7)]
        outcome = dec.replace_frame(new_rec)
        self.assertIsInstance(outcome, RejectedReplacement)
        self.assertTrue(set(outcome.affected_delivered) <= delivered_before)
        after = dec.read(4, 12)
        np.testing.assert_allclose(before.values, after.values, atol=1e-12)
        # 内部记录未被替换。
        np.testing.assert_allclose(dec._frames[2].coeffs, f2.coeffs)

    def test_replacement_covering_only_undelivered_half_accepted(self):
        dec = StreamDecoder(self.lib)
        # 只交割帧 2 之前的样本；帧 2 覆盖的样本尚未交割。
        for f in self.frames[:2]:
            dec.complete_frame(f.as_record())
        dec.complete_frame(self.frames[2].as_record())
        dec.read(0, 4)  # 帧 0/1 邻接处，帧 2 不参与样本 0..3
        f2 = self.frames[2]
        new_rec = [2, f2.left_seam, f2.right_seam, list(f2.coeffs * 0.1)]
        outcome = dec.replace_frame(new_rec)
        self.assertNotIsInstance(outcome, RejectedReplacement)

    def test_plain_frame_has_no_replacement_authority(self):
        dec = StreamDecoder(self.lib)
        dec.complete_frame(self.frames[2].as_record())
        f2 = self.frames[2]
        with self.assertRaises(WindowError):
            dec.complete_frame(
                [2, f2.left_seam, f2.right_seam, list(f2.coeffs + 1.0)]
            )


class WorkspaceTest(unittest.TestCase):
    def test_active_frame_limit_slides_without_full_expansion(self):
        lib, signal, _, frames, _ = make_case(length=40)
        # 容量 2：每次读取最多实例化 2 个帧的合成贡献，工作区沿时间轴滑动，
        # 已接收帧元数据保留，整条流仍能分块确认，但单块内不展开全部长度。
        dec = StreamDecoder(lib, active_frames=2)
        for f in frames:
            dec.complete_frame(f.as_record())
        dec.end_stream(len(signal))
        full = dec.read(0, 40)
        self.assertTrue(all(s is SampleStatus.CONFIRMED for s in full.status))
        np.testing.assert_allclose(full.values, signal, atol=1e-9)
        # 小块读取只触及覆盖该块所需的帧：通过内部工作区集合规模验证。
        tiny_blocks = dec._read_blocks(0, 40)
        self.assertGreater(len(tiny_blocks), 1)
        for block_start, block_end in tiny_blocks:
            active = dec._active_frame_set(block_start, block_end)
            self.assertLessEqual(len(active), 2)

    def test_gap_listing_and_confirmed_span(self):
        lib, signal, _, frames, _ = make_case()
        dec = StreamDecoder(lib)
        dec.complete_frame(frames[0].as_record())
        dec.complete_frame(frames[1].as_record())
        dec.complete_frame(frames[3].as_record())  # 缺帧 2 -> 间断
        result = dec.read(0, 16)
        gap_reasons = {r for _, _, r in result.gaps}
        self.assertIn(GapReason.NEED_NEIGHBOR, gap_reasons)
        # 已确认范围只覆盖从 0 起的连续段。
        self.assertIsNotNone(result.confirmed_span)
        self.assertEqual(result.confirmed_span[0], 0)

    def test_exact_workspace_frames_suffice_for_block(self):
        lib, signal, _, frames, _ = make_case(length=24)
        dec = StreamDecoder(lib, active_frames=2)
        for f in frames:
            dec.complete_frame(f.as_record())
        dec.end_stream(len(signal))
        result = dec.read(8, 12)   # 只需帧 2、3，容量恰好为 2
        self.assertTrue(all(s is SampleStatus.CONFIRMED for s in result.status))

    def test_late_arrival_then_reread_overlapping_region(self):
        lib, signal, _, frames, _ = make_case(length=24)
        dec = StreamDecoder(lib)
        for f in frames:
            if f.index != 2:
                dec.complete_frame(f.as_record())
        dec.end_stream(len(signal))
        before = dec.read(4, 12)
        self.assertTrue(
            all(s is SampleStatus.UNAVAILABLE for s in before.status)
        )
        # 缺帧后到：重读相邻/重叠区间取得确认值。
        dec.complete_frame(frames[2].as_record())
        after = dec.read(4, 12)
        self.assertTrue(all(s is SampleStatus.CONFIRMED for s in after.status))
        np.testing.assert_allclose(after.values, signal[4:12], atol=1e-9)
        np.testing.assert_array_equal(after.delivered, np.arange(4, 12))
        # 接续测量不能把已交割样本再当成新到。
        again = dec.read(4, 12)
        self.assertEqual(len(again.delivered), 0)
        self.assertEqual(dec.confirmed_range(), (4, 12))


class EdgeCaseTest(unittest.TestCase):
    def setUp(self):
        self.lib, self.signal, _, self.frames, _ = make_case()

    def test_empty_interval(self):
        dec = StreamDecoder(self.lib)
        for f in self.frames:
            dec.complete_frame(f.as_record())
        result = dec.read(5, 5)
        self.assertEqual(result.values.shape, (0,))
        self.assertEqual(len(result.delivered), 0)
        self.assertIsNone(result.confirmed_span)

    def test_band_without_header_rejected(self):
        dec = StreamDecoder(self.lib)
        with self.assertRaises(WindowError):
            dec.band({"frame": 0, "k": [0, 2], "values": [0.1, 0.2]})

    def test_abs_bound_tightens_to_minimum(self):
        dec = StreamDecoder(self.lib)
        f = self.frames[1]
        dec.frame_header(1, f.left_seam, f.right_seam)
        dec.band({"frame": 1, "k": [0, 4], "abs_bound": 1.0})
        dec.band({"frame": 1, "k": [2, 4], "abs_bound": 0.2})
        np.testing.assert_allclose(dec._frames[1].abs_bound, [1.0, 1.0, 0.2, 0.2])

    def test_end_marker_conflict_rejected(self):
        dec = StreamDecoder(self.lib, stream_length=24)
        with self.assertRaises(WindowError):
            dec.end_stream(20)

    def test_permanent_sticky_but_replace_clears(self):
        dec = StreamDecoder(self.lib)
        dec.mark_permanent_missing(2)
        # 普通 frame 消息不能解除永久缺片。
        dec.complete_frame(self.frames[2].as_record())
        self.assertIn(2, dec._permanent)
        result = dec.read(8, 12)
        self.assertTrue(all(r is GapReason.PERMANENT for r in result.reasons))
        # 带更正授权的替换帧可以解除永久标记。
        dec.replace_frame(self.frames[2].as_record())
        self.assertNotIn(2, dec._permanent)

    def test_zero_frame_is_valid_data(self):
        # 零系数帧在有效契约下是正常数据，不与"缺片"混淆。
        lib = self.lib
        dec = StreamDecoder(lib)
        zero_rec = [1, self.frames[1].left_seam, self.frames[1].right_seam,
                    [0.0] * lib.hop]
        dec.complete_frame(self.frames[0].as_record())
        dec.complete_frame(zero_rec)
        record = dec._frames[1]
        self.assertTrue(record.complete)
        self.assertTrue(record.zero_flags.all())
        self.assertEqual(record.unknown_bands(), [])

    def test_duplicate_identical_frame_is_idempotent(self):
        dec = StreamDecoder(self.lib)
        rec = self.frames[2].as_record()
        dec.complete_frame(rec)
        dec.complete_frame(rec)  # 同内容重复送达不报错
        self.assertTrue(dec._frames[2].complete)


class ExchangeReplayTest(unittest.TestCase):
    """用 examples/cases.json 的两条 delivery 录制做验收级回放。"""

    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(SAMPLE.read_text(encoding="utf-8"))
        cls.lib = SeamLibrary.from_mapping(cls.data["hop"], cls.data["seams"])

    def test_mixed_delivery_narrative(self):
        dec = StreamDecoder(
            self.lib,
            atol=self.data["limits"]["atol"],
            active_frames=self.data["limits"]["active_frames"],
        )
        trace = replay_delivery(
            dec,
            self.data["deliveries"]["mixed"],
            frames=self.data["frames"],
            bands=self.data["bands"],
        )
        r0, r1, r2, r3, r4 = trace.reads
        # 第一次读：帧 2 帧头窗与帧 3 旧窗不相容。
        self.assertTrue(all(s is SampleStatus.UNAVAILABLE for s in r0.status))
        self.assertTrue(all(r is GapReason.INCOMPATIBLE for r in r0.reasons))
        # 第二次读：替换帧后相容，但高频带只有 abs_bound -> 试听。
        self.assertTrue(all(s is SampleStatus.PREVIEW for s in r1.status))
        self.assertTrue(np.all(np.isfinite(r1.error_bound)))
        # 第三次读：真实带后到，[8,12) 全部确认并交割。
        self.assertTrue(all(s is SampleStatus.CONFIRMED for s in r2.status))
        np.testing.assert_array_equal(r2.delivered, np.arange(8, 12))
        # 第四次读扩展到 [8,16)：旧样本重读不重复交割，只交割新到的 12..15。
        np.testing.assert_array_equal(r3.delivered, np.arange(12, 16))
        np.testing.assert_allclose(r2.values, r3.values[:4], atol=1e-12)
        # 第二次更正触及已交割样本 -> 被拒绝，值保持。
        self.assertEqual(len(trace.rejected), 1)
        np.testing.assert_allclose(r3.values, r4.values, atol=1e-12)
        self.assertEqual(dec.confirmed_range(), (8, 16))

    def test_lost_delivery_permanent_gap(self):
        dec = StreamDecoder(self.lib, atol=self.data["limits"]["atol"])
        replay_delivery(
            dec,
            self.data["deliveries"]["lost"],
            frames=self.data["frames"],
            bands=self.data["bands"],
        )
        result = dec.read(0, self.data["stream_length"])
        self.assertTrue(
            all(r is GapReason.PERMANENT for r in result.reasons[:8])
        )
        self.assertTrue(
            all(s is SampleStatus.CONFIRMED for s in result.status[8:])
        )
        # 结束标记没有把永久缺片解释成端点延拓。
        self.assertEqual(result.confirmed_span, (8, 16))

    def test_preview_thresholds_from_exchange(self):
        # 资料给出两档逐样本误差上限；试听使用方按阈值判断哪些样本可用。
        strict, loose = self.data["preview_error_thresholds"]
        dec = StreamDecoder(self.lib, atol=self.data["limits"]["atol"])
        trace = replay_delivery(
            dec,
            self.data["deliveries"]["mixed"],
            frames=self.data["frames"],
            bands=self.data["bands"],
        )
        preview = trace.reads[1]   # 高频带只有 abs_bound 的试听阶段
        self.assertTrue(all(s is SampleStatus.PREVIEW for s in preview.status))
        strict_mask = preview.preview_within(strict)
        loose_mask = preview.preview_within(loose)
        # 宽松阈值放行的样本集包含严格阈值放行集。
        self.assertTrue(np.all(loose_mask >= strict_mask))
        # 掩码完全由逐样本误差上界决定。
        np.testing.assert_array_equal(
            strict_mask, preview.error_bound <= strict
        )


if __name__ == "__main__":
    unittest.main()
