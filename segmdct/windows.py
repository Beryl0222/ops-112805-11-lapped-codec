"""窗族（交界）与完全重建约束。

资料约定（``exchange.md``）：

* ``hop = N``，分析帧长度为 ``2N``；
* 窗由左右两个"交界"决定，每个交界是长度为 N 的非负平方根窗向量 ``v``，
  满足镜像互补：``v[n]^2 + v[N-1-n]^2 = 1``；
* 帧 j 的窗：左半取左交界向量的正序，右半取右交界向量的反序
  （即 ``w = concat(v_left, reverse(v_right))``）；
* 合法相邻帧要求在重叠位置窗平方和为 1，并满足时域混叠抵消（TDAC）。
  对镜像互补平方根窗，帧 j 右交界与帧 j+1 左交界使用**同一个交界 ID**
  即满足完全重建；ID 不同则即便帧长恰好匹配，接缝也不相容。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["WindowError", "SeamLibrary", "build_window", "check_seam_pair"]


class WindowError(ValueError):
    """窗族资料不合法，或相遇窗对不满足资料定义的完全重建约束。"""


@dataclass(frozen=True)
class SeamLibrary:
    """以交界 ID 索引的窗族；向量长度统一为 ``hop``。"""

    hop: int
    seams: dict[str, np.ndarray]

    def __init__(self, hop: int, seams: dict[str, np.ndarray]):
        if hop <= 0:
            raise WindowError("hop 必须为正整数")
        checked: dict[str, np.ndarray] = {}
        for seam_id, vec in seams.items():
            v = np.asarray(vec, dtype=np.float64)
            if v.shape != (hop,):
                raise WindowError(
                    f"交界 {seam_id!r} 长度 {v.shape} 与 hop={hop} 不一致"
                )
            if np.any(v < 0.0):
                raise WindowError(f"交界 {seam_id!r} 必须为非负平方根窗")
            if not np.allclose(v**2 + v[::-1] ** 2, 1.0, atol=1e-12):
                raise WindowError(
                    f"交界 {seam_id!r} 不满足镜像互补 v[n]^2+v[N-1-n]^2=1"
                )
            checked[seam_id] = v
        object.__setattr__(self, "hop", int(hop))
        object.__setattr__(self, "seams", checked)

    @classmethod
    def from_mapping(cls, hop: int, seams: dict[str, list[float]]) -> "SeamLibrary":
        return cls(hop, {k: np.asarray(v, dtype=np.float64) for k, v in seams.items()})

    def vector(self, seam_id: str) -> np.ndarray:
        try:
            return self.seams[seam_id]
        except KeyError as exc:
            raise WindowError(f"未知交界 ID: {seam_id!r}") from exc

    def window(self, left_seam: str, right_seam: str) -> np.ndarray:
        """帧窗：左半为左交界正序，右半为右交界反序，长度 2N。"""
        return np.concatenate(
            [self.vector(left_seam), self.vector(right_seam)[::-1]]
        )

    def ids(self) -> tuple[str, ...]:
        return tuple(self.seams)


def build_window(library: SeamLibrary, left_seam: str, right_seam: str) -> np.ndarray:
    """构造长度 ``2N`` 的分析/合成窗（分析与逆端使用同一窗）。"""
    return library.window(left_seam, right_seam)


def check_seam_pair(
    library: SeamLibrary,
    left_right_seam: str,
    right_left_seam: str,
    *,
    atol: float = 1e-12,
) -> None:
    """检查相遇窗对是否满足资料定义的完全重建约束。

    帧 j 的右交界与帧 j+1 的左交界必须引用同一个交界 ID；
    长度恰好匹配但 ID 不同的窗对不构成合法接缝。

    Raises:
        WindowError: 窗对不相容或交界未知。
    """
    if left_right_seam not in library.seams:
        raise WindowError(f"未知交界 ID: {left_right_seam!r}")
    if right_left_seam not in library.seams:
        raise WindowError(f"未知交界 ID: {right_left_seam!r}")
    if left_right_seam != right_left_seam:
        raise WindowError(
            "窗对不相容：左帧右交界 "
            f"{left_right_seam!r} 与右帧左交界 {right_left_seam!r} 不是同一交界；"
            "长度匹配不等于完全重建"
        )
    # 同一交界：镜像互补平方根本身即保证重叠位置平方和为 1 与 TDAC。
    v = library.vector(left_right_seam)
    if not np.allclose(v**2 + v[::-1] ** 2, 1.0, atol=atol):
        raise WindowError(f"交界 {left_right_seam!r} 不满足镜像互补约束")
