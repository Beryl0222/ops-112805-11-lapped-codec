"""编码端：由 PCM 波形按资料约定制备分段 MDCT 系数。

全局时标（``exchange.md``）：

* 帧号 ``frame_index`` 的绝对起点为 ``frame_index*N - N``，帧长 2N；
* 开始和结束按完整帧长内的区间补零（端点延拓），起止处只依赖落在实际流
  范围内、支持已公布交界的部分；
* 合法换窗要求相邻帧在交界处引用同一交界 ID（见 :mod:`segmdct.windows`）。

编码端输出的帧记录与交换资料 ``frames`` 的四元组同构：
``[frame_index, left_seam, right_seam, coeffs]``。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .transform import analysis_kernel, imdct, mdct
from .windows import SeamLibrary, WindowError, check_seam_pair

__all__ = ["EncodedFrame", "AnalysisEncoder", "analyze_signal", "split_bands", "rebuild_stream"]


@dataclass(frozen=True)
class EncodedFrame:
    """一帧的编码结果，字段顺序与交换资料 ``frames`` 一致。"""

    index: int
    left_seam: str
    right_seam: str
    coeffs: np.ndarray
    start: int
    """该帧在全局时标上的绝对样本起点（``index*N - N``）。"""

    def as_record(self) -> list:
        return [
            self.index,
            self.left_seam,
            self.right_seam,
            [float(c) for c in self.coeffs],
        ]


class AnalysisEncoder:
    """持有窗族与核的有状态分析器（纯 CPU，NumPy）。"""

    def __init__(self, library: SeamLibrary, *, atol: float = 1e-9):
        self.library = library
        self.hop = library.hop
        self.kernel = analysis_kernel(self.hop)
        self.atol = atol
        self._frames: dict[int, EncodedFrame] = {}

    # -- 单帧 -------------------------------------------------------------
    def encode_frame(
        self,
        index: int,
        left_seam: str,
        right_seam: str,
        signal: np.ndarray,
        *,
        stream_length: int | None = None,
    ) -> EncodedFrame:
        """对全局帧号 ``index`` 做分析；流外部分按完整帧长补零。"""
        signal = np.asarray(signal, dtype=np.float64)
        if stream_length is None:
            stream_length = signal.shape[0]
        if signal.shape[0] < stream_length:
            raise ValueError("signal 长度不能小于 stream_length")
        n = self.hop
        start = index * n - n
        segment = np.zeros(2 * n, dtype=np.float64)
        lo = max(start, 0)
        hi = min(start + 2 * n, stream_length)
        if hi > lo:
            segment[lo - start : hi - start] = signal[lo:hi]
        window = self.library.window(left_seam, right_seam)
        coeffs = mdct(segment, window, self.kernel)
        encoded = EncodedFrame(index, left_seam, right_seam, coeffs, start)
        self._frames[index] = encoded
        return encoded

    # -- 整段调度 ----------------------------------------------------------
    def encode_schedule(
        self,
        signal: np.ndarray,
        schedule: list[tuple[int, str, str]],
        *,
        stream_length: int | None = None,
        check_roundtrip: bool = True,
    ) -> list[EncodedFrame]:
        """按 ``[frame_index, 左交界, 右交界]`` 调度制备全部帧。

        逐对检查转换边界的完全重建约束；合法换窗的完整序列应在容差内往返。
        """
        signal = np.asarray(signal, dtype=np.float64)
        if stream_length is None:
            stream_length = signal.shape[0]
        if not schedule:
            return []
        ordered = sorted(schedule, key=lambda item: item[0])
        indices = [item[0] for item in ordered]
        if len(set(indices)) != len(indices) or indices != list(
            range(indices[0], indices[-1] + 1)
        ):
            raise WindowError("schedule 帧号必须连续且无重复")
        for (j, _sl, sr), (j1, sl1, _sr1) in zip(ordered, ordered[1:]):
            check_seam_pair(self.library, sr, sl1, atol=self.atol)
        frames = [
            self.encode_frame(index, sl, sr, signal, stream_length=stream_length)
            for index, sl, sr in ordered
        ]
        if check_roundtrip:
            rebuilt = rebuild_stream(frames, self.library, self.kernel, stream_length)
            err = float(np.max(np.abs(rebuilt - signal[:stream_length])))
            if err > self.atol:
                raise WindowError(
                    f"合法窗序列往返误差 {err:.3e} 超过容差 {self.atol:.0e}"
                )
        return frames


def rebuild_stream(
    frames: list[EncodedFrame],
    library: SeamLibrary,
    kernel: np.ndarray,
    stream_length: int,
) -> np.ndarray:
    """对已编码帧逐包 IMDCT 并按全局时标重叠相加（端点按补零约定）。"""
    hop = library.hop
    rebuilt = np.zeros(stream_length, dtype=np.float64)
    for frame in frames:
        window = library.window(frame.left_seam, frame.right_seam)
        contrib = imdct(frame.coeffs, window, kernel)
        lo = max(frame.start, 0)
        hi = min(frame.start + 2 * hop, stream_length)
        rebuilt[lo:hi] += contrib[lo - frame.start : hi - frame.start]
    return rebuilt


def analyze_signal(
    signal: np.ndarray,
    schedule: list[tuple[int, str, str]],
    library: SeamLibrary,
    *,
    atol: float = 1e-9,
) -> tuple[list[EncodedFrame], float]:
    """便捷入口：分析整段 PCM，返回编码帧与实测往返最大绝对误差。"""
    signal = np.asarray(signal, dtype=np.float64)
    stream_length = signal.shape[0]
    encoder = AnalysisEncoder(library, atol=atol)
    frames = encoder.encode_schedule(
        signal, schedule, stream_length=stream_length, check_roundtrip=False
    )
    rebuilt = rebuild_stream(frames, library, encoder.kernel, stream_length)
    error = float(np.max(np.abs(rebuilt - signal))) if stream_length else 0.0
    if error > atol:
        raise WindowError(f"往返误差 {error:.3e} 超过容差 {atol:.0e}")
    return frames, error


def split_bands(frame: EncodedFrame, bands: list[tuple[int, int]]) -> list[dict]:
    """把一帧系数切成交换资料 ``bands`` 风格的半开 k 区间记录。

    每个输出为 ``{"frame": index, "k": [k0, k1), "values": [...]}``；
    调用方可把 ``values`` 替换为 ``abs_bound``（估计带）或 ``zero: true``
    （显式零带），以模拟设备按频带分帧、低频先到的发送方式。
    """
    coeffs = np.asarray(frame.coeffs)
    records: list[dict] = []
    cursor = 0
    for k0, k1 in bands:
        if not (0 <= k0 <= k1 <= coeffs.shape[0]) or k0 != cursor:
            raise ValueError("bands 必须从 0 开始无缝覆盖全部 k 索引")
        records.append(
            {
                "frame": frame.index,
                "k": [int(k0), int(k1)],
                "values": [float(c) for c in coeffs[k0:k1]],
            }
        )
        cursor = k1
    if cursor != coeffs.shape[0]:
        raise ValueError("bands 未覆盖全部系数")
    return records
