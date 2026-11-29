"""资料约定核的 MDCT/IMDCT 原语（纯 NumPy，CPU）。

核定义（``exchange.md``）::

    K[n, k] = cos(pi/N * (n + 0.5 + N/2) * (k + 0.5)),  n=0..2N-1, k=0..N-1

分析端对加窗后的 2N 样本做变换；逆端使用相同核，缩放因子 ``2/N``。
该核满足 ``K.T @ K = N * I``，因此配合平方根窗与 50% 重叠相加，
合法窗序列在数值容差内完全重建（TDAC）。
"""

from __future__ import annotations

import numpy as np

__all__ = ["analysis_kernel", "mdct", "imdct", "roundtrip_error"]


def analysis_kernel(hop: int) -> np.ndarray:
    """返回形状 ``(2N, N)`` 的分析/逆变换共用核。"""
    if hop <= 0:
        raise ValueError("hop 必须为正整数")
    n = np.arange(2 * hop)
    k = np.arange(hop)
    return np.cos(np.pi / hop * np.outer(n + 0.5 + hop / 2.0, k + 0.5))


def mdct(frame: np.ndarray, window: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """单帧正向 MDCT：输入长度 2N 的（已按全局时标零延拓的）波形段。

    Args:
        frame: 长度 ``2N`` 的波形段。
        window: 长度 ``2N`` 的帧窗（分析与逆端同一窗）。
        kernel: :func:`analysis_kernel` 返回的核。

    Returns:
        长度 N 的变换系数。
    """
    frame = np.asarray(frame, dtype=np.float64)
    window = np.asarray(window, dtype=np.float64)
    n = kernel.shape[0]
    if frame.shape != (n,):
        raise ValueError(f"frame 形状 {frame.shape} 与核要求 ({n},) 不一致")
    if window.shape != (n,):
        raise ValueError(f"window 形状 {window.shape} 与核要求 ({n},) 不一致")
    return (frame * window) @ kernel


def imdct(
    coeffs: np.ndarray, window: np.ndarray, kernel: np.ndarray
) -> np.ndarray:
    """单帧逆 MDCT：长度 N 的系数 -> 长度 2N 的时域贡献（已加窗）。

    逆端使用相同核和 ``2/N`` 缩放；调用方负责按全局时标重叠相加。
    """
    coeffs = np.asarray(coeffs, dtype=np.float64)
    window = np.asarray(window, dtype=np.float64)
    n_total, n_coeff = kernel.shape
    if coeffs.shape != (n_coeff,):
        raise ValueError(f"coeffs 形状 {coeffs.shape} 与核要求 ({n_coeff},) 不一致")
    if window.shape != (n_total,):
        raise ValueError(f"window 形状 {window.shape} 与核要求 ({n_total},) 不一致")
    return (2.0 / n_coeff) * (kernel @ coeffs) * window


def roundtrip_error(
    frames: list[tuple[np.ndarray, np.ndarray]],
    hop: int,
    stream_length: int,
    kernel: np.ndarray,
) -> float:
    """对一组（波形段, 窗）做逐包 MDCT->IMDCT 并按全局时标拼接，返回最大绝对误差。

    每个元组的段起点默认为 ``frame_index*N - N``；段内需已按端点延拓补零。
    本函数用于验证"合法换窗的完整序列在容差内往返"，不参与流式读取语义。
    """
    rebuilt = np.zeros(stream_length, dtype=np.float64)
    for index, (segment, window) in enumerate(frames):
        start = index * hop - hop
        coeffs = mdct(segment, window, kernel)
        contrib = imdct(coeffs, window, kernel)
        lo = max(start, 0)
        hi = min(start + 2 * hop, stream_length)
        rebuilt[lo:hi] += contrib[lo - start : hi - start]
    # 参考值由各段拼接回原波形（同一补零约定）。
    reference = np.zeros(stream_length, dtype=np.float64)
    for index, (segment, _window) in enumerate(frames):
        start = index * hop - hop
        lo = max(start, 0)
        hi = min(start + 2 * hop, stream_length)
        reference[lo:hi] = segment[lo - start : hi - start]
    return float(np.max(np.abs(rebuilt - reference))) if stream_length else 0.0
