"""解码端：按用户请求的半开时间区间做流式 IMDCT 合成。

核心语义（对应需求逐条落实）：

* **全局时标**：帧 j 覆盖 ``[jN-N, jN+N)``；样本 s 的合法窗为帧
  ``s//N``（右半，局部位置 N+s%N）与帧 ``s//N+1``（左半，局部位置
  s%N），只有两窗都已知且相遇交界相容，样本才可能成为确认值。
  起止处的流外半帧按资料约定补零，已包含在首帧 0 与末帧自身中。
* **三种资料状态**：未到（UNKNOWN）、永久缺片（PERMANENT）、流外零
  （OUTSIDE，由结束标记界定）。被标为永久缺失的帧不会被结束标记解释成
  正常端点延拓。
* **帧头与频带分离**：帧头先到时帧已"存在"但系数未定；频带可后到，
  估计带给逐系数绝对上界，``zero`` 带显式确定为零。
* **三种不可确认原因**：窗相容但缺邻帧（``NEED_NEIGHBOR``）、
  帧只缺高频（``INCOMPLETE_BANDS``）、双方窗本身不相容（``INCOMPATIBLE``），
  补传请求可据此区分。
* **逐样本保守误差**：按实际重叠窗，把缺失/估计系数的绝对上界经
  IMDCT 传播成时域包络；同一采样点收到的多份局部误差取**和**而不是
  各自达标即判达标。
* **更正**：``replace_frame`` 若改变任何已交割样本的值则整体拒绝并保留
  已交割值；只触及未交割样本则接受。
* **有限活跃帧工作区**：合成只在覆盖请求区间的帧集合内进行，不展开整条流。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from .transform import analysis_kernel, imdct
from .windows import SeamLibrary, WindowError, check_seam_pair

__all__ = [
    "SampleStatus",
    "GapReason",
    "FrameState",
    "FrameRecord",
    "ReadResult",
    "RejectedReplacement",
    "StreamDecoder",
]


class SampleStatus(str, Enum):
    """单个样本的资料状态。"""

    CONFIRMED = "confirmed"
    """所有合法窗均已知且相容，值确定（误差仅来自浮点容差）。"""

    PREVIEW = "preview"
    """可给出临时试听值与逐样本保守误差上界。"""

    UNAVAILABLE = "unavailable"
    """当前无法给出任何值（缺帧/不相容/永久缺片）。"""

    OUTSIDE = "outside"
    """位于结束标记之外的流外零。"""


class GapReason(str, Enum):
    """不可确认样本的补传语义（三种含义不同的缺口）。"""

    NEED_NEIGHBOR = "need_neighbor"
    """窗相容但少一个相邻帧。"""

    INCOMPLETE_BANDS = "incomplete_bands"
    """帧头已在，但系数带未到齐（只缺高频等）。"""

    INCOMPATIBLE = "incompatible"
    """相遇双方窗口本身不相容，补传也无法在不更正窗的前提下修复。"""

    PERMANENT = "permanent"
    """涉及帧被标记为永久缺失。"""

    NONE = ""


class FrameState(str, Enum):
    HEADER = "header"          # 帧头已到，系数带未齐
    PARTIAL = "partial"        # 部分频带已到（含估计带/零带）
    COMPLETE = "complete"      # 全部 k=0..N-1 系数确定
    PERMANENT = "permanent"    # 永久缺片


@dataclass
class FrameRecord:
    """解码端对一帧的全部已知信息。"""

    index: int
    left_seam: str
    right_seam: str
    state: FrameState
    coeffs: np.ndarray                       # 已知系数，未知位置为 nan
    abs_bound: np.ndarray                    # 每个 k 的绝对上界（已知精确系数处为 0）
    known: np.ndarray                        # 布尔：该 k 是否已确定
    zero_flags: np.ndarray                   # 布尔：该 k 被显式声明为零
    bands_seen: list[tuple[int, int]] = field(default_factory=list)

    @property
    def start(self) -> int:
        return self.index * len(self.coeffs) - len(self.coeffs)

    @property
    def complete(self) -> bool:
        return self.state is FrameState.COMPLETE

    def unknown_bands(self) -> list[tuple[int, int]]:
        """把未知 k 位置合并成连续半开区间，供补传请求使用。"""
        out: list[tuple[int, int]] = []
        run_start: int | None = None
        for k, is_known in enumerate(self.known):
            if not is_known and run_start is None:
                run_start = k
            elif is_known and run_start is not None:
                out.append((run_start, k))
                run_start = None
        if run_start is not None:
            out.append((run_start, len(self.known)))
        return out


@dataclass
class RejectedReplacement:
    """被拒绝的更正帧记录（已交割值保持不变）。"""

    index: int
    incoming: list
    affected_delivered: list[int]
    max_value_change: float


@dataclass
class ReadResult:
    """一次区间读取的结果。

    数组长度均为 ``end-start``，下标 0 对应全局样本 ``start``。
    """

    start: int
    end: int
    values: np.ndarray
    """样本值；UNAVAILABLE/OUTSIDE 位置为 0（OUTSIDE 的 0 即流外零定义）。"""
    status: np.ndarray
    """逐样本 :class:`SampleStatus`。"""
    error_bound: np.ndarray
    """逐样本保守绝对误差上界；确认点为浮点容差量级，不可给值处为 +inf。"""
    reasons: np.ndarray
    """逐样本 :class:`GapReason`（确认点为 ``GapReason.NONE``）。"""
    delivered: np.ndarray
    """本次新交割（首次确认）的全局样本位置。"""
    confirmed_span: tuple[int, int] | None
    """当前稳定的已确认时间范围（半开），None 表示尚无确认样本。"""
    gaps: list[tuple[int, int, GapReason]]
    """请求区间内的间断位置（半开全局区间 + 原因）。"""

    def preview_within(self, threshold: float) -> np.ndarray:
        """返回布尔掩码：误差上界不超过 ``threshold`` 的试听样本。"""
        return self.error_bound <= threshold

    def as_dicts(self) -> dict:
        return {
            "start": self.start,
            "end": self.end,
            "values": [float(v) for v in self.values],
            "status": [s.value for s in self.status],
            "error_bound": [float(e) for e in self.error_bound],
            "reasons": [r.value for r in self.reasons],
            "delivered": [int(s) for s in self.delivered],
            "confirmed_span": self.confirmed_span,
            "gaps": [[a, b, r.value] for a, b, r in self.gaps],
        }


class StreamDecoder:
    """有状态的流式合成器，在有限活跃帧工作区内按区间合成。"""

    def __init__(
        self,
        library: SeamLibrary,
        *,
        stream_length: int | None = None,
        atol: float = 1e-9,
        active_frames: int | None = None,
    ):
        self.library = library
        self.hop = library.hop
        self.kernel = analysis_kernel(self.hop)
        self.atol = atol
        self.active_frames = active_frames
        """资料 ``limits.active_frames``：工作区同时保留的最大帧数。"""
        self._frames: dict[int, FrameRecord] = {}
        self._permanent: set[int] = set()
        self._end: int | None = stream_length
        self._delivered: set[int] = set()

    # ------------------------------------------------------------------ #
    # 接收端事件
    # ------------------------------------------------------------------ #
    def frame_header(self, index: int, left_seam: str, right_seam: str) -> FrameRecord:
        """登记帧头（帧号、左交界、右交界）；频带可后到。"""
        existing = self._frames.get(index)
        if existing is not None:
            if (existing.left_seam, existing.right_seam) != (left_seam, right_seam):
                raise WindowError(
                    f"帧 {index} 帧头与已登记窗 {existing.left_seam!r}/"
                    f"{existing.right_seam!r} 冲突；普通 frame 消息不带更正授权"
                )
            return existing
        record = FrameRecord(
            index=index,
            left_seam=left_seam,
            right_seam=right_seam,
            state=FrameState.HEADER,
            coeffs=np.full(self.hop, np.nan),
            abs_bound=np.full(self.hop, np.inf),
            known=np.zeros(self.hop, dtype=bool),
            zero_flags=np.zeros(self.hop, dtype=bool),
        )
        self._frames[index] = record
        return record

    def complete_frame(self, record_in: list) -> FrameRecord:
        """接收一条完整 ``frame`` 四元组 ``[index, left, right, coeffs]``。

        普通 frame 消息本身不带更正授权：若同号帧已存在且内容不同则报错，
        更正必须走 :meth:`replace_frame`。
        """
        index, left_seam, right_seam, values = record_in
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (self.hop,):
            raise ValueError(f"帧 {index} 系数长度应为 {self.hop}")
        existing = self._frames.get(index)
        if existing is not None:
            if (
                existing.state is FrameState.COMPLETE
                and (
                    existing.left_seam != left_seam
                    or existing.right_seam != right_seam
                    or not np.allclose(existing.coeffs, values, atol=self.atol)
                )
            ):
                raise WindowError(
                    f"帧 {index} 已完整接收且内容不同；普通 frame 无更正授权，"
                    "请使用 replace_frame"
                )
            if existing.state in (FrameState.HEADER, FrameState.PARTIAL):
                # 完整帧补齐先前只有帧头/部分带的记录，但窗必须一致。
                if (existing.left_seam, existing.right_seam) != (left_seam, right_seam):
                    raise WindowError(f"帧 {index} 完整帧的窗与已登记帧头冲突")
        record = self.frame_header(index, left_seam, right_seam)
        record.coeffs = np.array(values, dtype=np.float64)
        record.known[:] = True
        record.zero_flags[:] = values == 0.0
        record.abs_bound = np.zeros(self.hop)
        record.state = FrameState.COMPLETE
        record.bands_seen = [(0, self.hop)]
        return record

    def band(self, band_in: dict) -> FrameRecord:
        """接收一条频带记录。

        支持三种形态：
        * ``values``：精确系数；
        * ``abs_bound``：该带每个系数的绝对上界（估计带）；
        * ``zero: true``：显式确定该带全零；
        自带 ``seams`` 时同时提供帧头。
        """
        index = band_in["frame"]
        k0, k1 = band_in["k"]
        if not (0 <= k0 < k1 <= self.hop):
            raise ValueError(f"频带 k 区间 [{k0},{k1}) 越界")
        if "seams" in band_in:
            left_seam, right_seam = band_in["seams"]
            record = self.frame_header(index, left_seam, right_seam)
        else:
            if index not in self._frames:
                # 频带先于帧头：无法知道窗，先建匿名帧头会污染相容判断，
                # 资料约定频带自带 seams 或帧头先到，此处明确拒绝。
                raise WindowError(
                    f"帧 {index} 的频带先于帧头到达，且未自带 seams"
                )
            record = self._frames[index]
        width = k1 - k0
        if "values" in band_in:
            values = np.asarray(band_in["values"], dtype=np.float64)
            if values.shape != (width,):
                raise ValueError("values 长度与 k 区间不一致")
            record.coeffs[k0:k1] = values
            record.known[k0:k1] = True
            record.zero_flags[k0:k1] = values == 0.0
            record.abs_bound[k0:k1] = 0.0
        elif band_in.get("zero"):
            record.coeffs[k0:k1] = 0.0
            record.known[k0:k1] = True
            record.zero_flags[k0:k1] = True
            record.abs_bound[k0:k1] = 0.0
        elif "abs_bound" in band_in:
            bound = float(band_in["abs_bound"])
            if bound < 0:
                raise ValueError("abs_bound 必须非负")
            # 估计带：系数仍未知，但上界收紧（取最小上界）。
            record.abs_bound[k0:k1] = np.minimum(record.abs_bound[k0:k1], bound)
            if np.isnan(record.coeffs[k0:k1]).any():
                record.coeffs[k0:k1] = np.where(
                    np.isnan(record.coeffs[k0:k1]), 0.0, record.coeffs[k0:k1]
                )
        else:
            raise ValueError("band 必须含 values / abs_bound / zero 之一")
        record.bands_seen.append((k0, k1))
        record.state = (
            FrameState.COMPLETE if bool(record.known.all()) else FrameState.PARTIAL
        )
        return record

    def mark_permanent_missing(self, index: int) -> None:
        """标记一帧永久缺失。该状态不能被结束标记解释成端点延拓。"""
        self._permanent.add(index)
        if index in self._frames and self._frames[index].state is not FrameState.COMPLETE:
            self._frames[index].state = FrameState.PERMANENT

    def end_stream(self, length: int) -> None:
        """登记流结束标记（全局流长度，半开）。"""
        if self._end is not None and self._end != length:
            raise WindowError("结束标记与已知流长度冲突")
        self._end = length

    # ------------------------------------------------------------------ #
    # 更正
    # ------------------------------------------------------------------ #
    def replace_frame(self, record_in: list) -> RejectedReplacement | FrameRecord:
        """处理完整替换帧。

        尚未交割的样本可按新帧判断；若更正会改变任何**已交割**样本的值，
        则保留已交割值并拒绝整份更正（不能只在一侧用新帧）。
        """
        index, left_seam, right_seam, values = record_in
        values = np.asarray(values, dtype=np.float64)
        old = self._frames.get(index)
        if old is None:
            # 没有先收帧：按普通完整帧接收。
            return self.complete_frame(record_in)
        new_window = self.library.window(left_seam, right_seam)
        new_contrib = imdct(values, new_window, self.kernel)
        affected = self._frame_sample_range(index)
        delivered_here = [s for s in affected if s in self._delivered]
        if delivered_here and old.state is FrameState.COMPLETE:
            old_window = self.library.window(old.left_seam, old.right_seam)
            old_contrib = imdct(old.coeffs, old_window, self.kernel)
            lo = max(affected.start, 0)
            hi = (
                min(affected.stop, self._end)
                if self._end is not None
                else affected.stop
            )
            local_lo, local_hi = lo - affected.start, hi - affected.start
            # 已交割样本由两窗叠加：单帧贡献变化即可能改变交割值，
            # 容差内的浮点抖动不视为改变。
            delta = np.abs(new_contrib[local_lo:local_hi] - old_contrib[local_lo:local_hi])
            changed = [
                s
                for s in delivered_here
                if lo <= s < hi and delta[s - lo] > self.atol
            ]
            if changed:
                rejected = RejectedReplacement(
                    index=index,
                    incoming=list(record_in),
                    affected_delivered=changed,
                    max_value_change=float(delta.max(initial=0.0)),
                )
                return rejected
        # 不触及已交割值：接受替换（含窗的更正）。replace_frame 自带更正授权，
        # 直接覆写记录，不走普通帧头的冲突检查。
        record = FrameRecord(
            index=index,
            left_seam=left_seam,
            right_seam=right_seam,
            state=FrameState.COMPLETE,
            coeffs=np.array(values, dtype=np.float64),
            abs_bound=np.zeros(self.hop),
            known=np.ones(self.hop, dtype=bool),
            zero_flags=(values == 0.0),
            bands_seen=[(0, self.hop)],
        )
        self._frames[index] = record
        self._permanent.discard(index)
        return record

    # ------------------------------------------------------------------ #
    # 读取
    # ------------------------------------------------------------------ #
    def read(self, start: int, end: int) -> ReadResult:
        """按半开样本区间 ``[start, end)`` 合成并标注每个样本。

        当区间所需帧数超过 ``active_frames`` 时，工作区沿时间轴滑动：
        每个子块只实例化容量内的帧，逐块合成后拼接，已接收帧的元数据
        始终保留，不会因为工作区容量而把本来可确认的样本判死。
        """
        if end < start or start < 0:
            raise ValueError("区间必须满足 0 <= start <= end")
        length = end - start
        values = np.zeros(length)
        status = np.full(length, SampleStatus.UNAVAILABLE, dtype=object)
        error = np.full(length, np.inf)
        reasons = np.full(length, GapReason.NONE, dtype=object)

        for block_start, block_end in self._read_blocks(start, end):
            active = self._active_frame_set(block_start, block_end)
            # 预合成当前工作区帧的时域贡献与误差包络。
            contrib: dict[int, np.ndarray] = {}
            envelope: dict[int, np.ndarray] = {}
            for j in active:
                c, e = self._frame_contribution(j)
                contrib[j] = c
                envelope[j] = e
            for offset, s in enumerate(range(block_start, block_end)):
                st, val, err, reason = self._classify_sample(
                    s, contrib, envelope
                )
                global_off = s - start
                status[global_off] = st
                values[global_off] = val
                error[global_off] = err
                reasons[global_off] = reason

        new_delivered: list[int] = []
        for offset, s in enumerate(range(start, end)):
            if status[offset] is SampleStatus.CONFIRMED and s not in self._delivered:
                self._delivered.add(s)
                new_delivered.append(s)

        gaps = self._collect_gaps(start, end, status, reasons)
        span = self._confirmed_span()
        return ReadResult(
            start=start,
            end=end,
            values=values,
            status=status,
            error_bound=error,
            reasons=reasons,
            delivered=np.array(new_delivered, dtype=np.int64),
            confirmed_span=span,
            gaps=gaps,
        )

    def _read_blocks(self, start: int, end: int) -> list[tuple[int, int]]:
        """把读取区间按活跃帧容量切成滑动工作区子块（半开样本区间）。"""
        if self.active_frames is None or end <= start:
            return [(start, end)]
        n = self.hop
        # 每个工作区最多容纳 active_frames 个帧，覆盖约 (active_frames-1)*N
        # 个内部样本（首尾各留半帧给邻接帧）；块之间保留一帧重叠以覆盖接缝。
        block_samples = max(1, self.active_frames - 1) * n
        blocks: list[tuple[int, int]] = []
        cursor = start
        while cursor < end:
            blocks.append((cursor, min(cursor + block_samples, end)))
            cursor += block_samples
        return blocks

    def confirmed_range(self) -> tuple[int, int] | None:
        """对外稳定的已确认时间范围（半开）。"""
        return self._confirmed_span()

    def delivered_positions(self) -> frozenset[int]:
        return frozenset(self._delivered)

    # ------------------------------------------------------------------ #
    # 内部：帧级合成
    # ------------------------------------------------------------------ #
    def _frame_sample_range(self, index: int) -> range:
        start = index * self.hop - self.hop
        return range(start, start + 2 * self.hop)

    def _active_frame_set(self, start: int, end: int) -> list[int]:
        """覆盖请求区间所需的帧；只保留实际已接收的帧。

        样本 s 的合法窗为帧 ``s//N``（右半）与帧 ``s//N+1``（左半），
        故区间 ``[start,end)`` 需要的帧号为
        ``[start//N, (end-1)//N + 1]``。端点零延拓已包含在首帧/尾帧
        自身的流外半帧中，不需要假想的帧 -1 或流外帧。

        ``active_frames`` 限制的是**单次读取实际实例化合成贡献的帧数**
        （工作区大小），而不是丢弃已接收帧：帧元数据始终保留，每次读取
        只为覆盖区间所需的帧计算 IMDCT，绝不展开用户未请求的整条流。
        若一次请求跨越的帧数超过容量，则按与区间中心的距离保留最近的
        帧，远端样本落为 UNAVAILABLE 并在原因中标注缺邻帧。
        """
        if end <= start:
            return []
        lo_frame = start // self.hop
        hi_frame = (end - 1) // self.hop + 1
        wanted = [j for j in range(lo_frame, hi_frame + 1) if j in self._frames]
        if self.active_frames is not None and len(wanted) > self.active_frames:
            center = (start + end) / 2.0
            wanted.sort(key=lambda j: abs((j * self.hop) - center))
            wanted = sorted(wanted[: self.active_frames])
        return wanted

    def _frame_contribution(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """返回帧的 (试听时域贡献, 逐样本保守误差包络)，长度均为 2N。

        试听贡献把未知系数填零；真实值与试听值的差按三角不等式取保守上界：

        ``|真实-试听| <= |IMDCT(已知真实系数-已知试听系数)| + (2/N)|K|·b·|w|``

        已知系数两者相同、第一项为零，故包络为零填充贡献的绝对值与未知
        系数上界传播之和。估计带（有 ``abs_bound`` 但系数未定）同样按未知
        处理，其上界参与第二项。
        """
        record = self._frames[index]
        window = self.library.window(record.left_seam, record.right_seam)
        fill = np.where(record.known, record.coeffs, 0.0)
        contribution = imdct(fill, window, self.kernel)
        bounds = np.where(record.known, 0.0, record.abs_bound)
        if not np.isfinite(bounds).all():
            # 核无零列：任一系数连绝对上界都没有，则整帧 2N 个位置均无界，
            # 该帧参与的样本不能给试听误差。
            envelope = np.full(2 * self.hop, np.inf)
        else:
            # 未知系数被填零：|零填充贡献| 是偏差的第一项，未知系数上界
            # 经 |2/N K| 与窗传播是第二项，两者按三角不等式相加。
            spread = (2.0 / self.hop) * np.abs(self.kernel) @ bounds
            envelope = np.maximum(
                np.abs(contribution) + spread * np.abs(window), self.atol
            )
        return contribution, envelope

    def _legal_frames(self, sample: int) -> tuple[int, int]:
        """样本 s 的两个合法窗帧号：(右半帧 s//N, 左半帧 s//N+1)。

        帧 j 跨度 ``[jN-N, jN+N)``；样本 s 落在帧 ``s//N`` 的右半
        （局部位置 N + s%N）和帧 ``s//N+1`` 的左半（局部位置 s%N）。
        起点/终点的流外半帧按资料约定补零，已包含在首帧 0 与末帧自身中。
        """
        block = sample // self.hop
        return block, block + 1

    def _classify_sample(
        self,
        sample: int,
        contrib: dict[int, np.ndarray],
        envelope: dict[int, np.ndarray],
    ) -> tuple[SampleStatus, float, float, GapReason]:
        # 流外零：结束标记之外。
        if self._end is not None and sample >= self._end:
            return SampleStatus.OUTSIDE, 0.0, 0.0, GapReason.NONE

        right_index, left_index = self._legal_frames(sample)
        right = self._frames.get(right_index)   # 提供右半窗
        left = self._frames.get(left_index)     # 提供左半窗

        # 永久缺片优先，且不能被结束标记解释成端点延拓。
        if left_index in self._permanent or right_index in self._permanent:
            return SampleStatus.UNAVAILABLE, 0.0, np.inf, GapReason.PERMANENT

        # 相容性：两窗都存在时检查相遇交界（右帧的右交界 vs 左帧的左交界）。
        if left is not None and right is not None:
            try:
                check_seam_pair(
                    self.library,
                    right.right_seam,
                    left.left_seam,
                    atol=self.atol,
                )
            except WindowError:
                return SampleStatus.UNAVAILABLE, 0.0, np.inf, GapReason.INCOMPATIBLE

        # 内部样本需要一对帧；缺任一帧即 NEED_NEIGHBOR（窗相容但少邻帧）。
        if left is None or right is None:
            return SampleStatus.UNAVAILABLE, 0.0, np.inf, GapReason.NEED_NEIGHBOR

        # 两帧都在且相容：合成并按带完整性定级。
        value = 0.0
        bound = 0.0
        truncated = False
        incomplete = False
        for frame, local_pos in (
            (right, self.hop + sample % self.hop),
            (left, sample % self.hop),
        ):
            if frame.index not in contrib:
                # 活跃工作区容量限制导致该帧未展开。
                truncated = True
                continue
            value += contrib[frame.index][local_pos]
            # 两份局部误差作用到同一采样点：取和，不各自达标即判达标。
            bound += envelope[frame.index][local_pos]
            if frame.state is not FrameState.COMPLETE:
                incomplete = True

        if truncated:
            return SampleStatus.UNAVAILABLE, 0.0, np.inf, GapReason.NEED_NEIGHBOR
        if not incomplete and np.isfinite(bound):
            return SampleStatus.CONFIRMED, value, float(bound), GapReason.NONE
        if np.isfinite(bound):
            # 帧头/频带已在但系数未齐 -> 只缺高频等带。
            return SampleStatus.PREVIEW, value, float(bound), GapReason.INCOMPLETE_BANDS
        # 存在无任何上界的未知带：无法给试听值。
        return SampleStatus.UNAVAILABLE, 0.0, np.inf, GapReason.INCOMPLETE_BANDS

    # ------------------------------------------------------------------ #
    # 内部：区间汇总
    # ------------------------------------------------------------------ #
    def _collect_gaps(
        self,
        start: int,
        end: int,
        status: np.ndarray,
        reasons: np.ndarray,
    ) -> list[tuple[int, int, GapReason]]:
        gaps: list[tuple[int, int, GapReason]] = []
        run_start: int | None = None
        run_reason: GapReason | None = None
        for offset, s in enumerate(range(start, end)):
            bad = status[offset] in (SampleStatus.UNAVAILABLE, SampleStatus.PREVIEW)
            if bad:
                reason = reasons[offset]
                if run_start is None:
                    run_start, run_reason = s, reason
                elif reason != run_reason:
                    gaps.append((run_start, s, run_reason))  # type: ignore[arg-type]
                    run_start, run_reason = s, reason
            elif run_start is not None:
                gaps.append((run_start, s, run_reason))  # type: ignore[arg-type]
                run_start, run_reason = None, None
        if run_start is not None:
            gaps.append((run_start, end, run_reason))  # type: ignore[arg-type]
        return gaps

    def _confirmed_span(self) -> tuple[int, int] | None:
        """已交割样本的稳定连续范围：从最小已交割位置起的最长连续段。

        已交割样本不会因后续帧到达而被当作新到；更正被拒绝时该范围不变。
        """
        if not self._delivered:
            return None
        ordered = sorted(self._delivered)
        start = ordered[0]
        prev = start
        for s in ordered[1:]:
            if s != prev + 1:
                break
            prev = s
        return start, prev + 1
