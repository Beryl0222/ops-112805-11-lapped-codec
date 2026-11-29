"""按交换资料的 delivery 事件序列驱动 :class:`StreamDecoder`。

事件形态（``exchange.md`` / ``examples/cases.json``）：

* ``["frame_header", [frame, left_seam, right_seam]]``
* ``["frame", frames 记录下标]`` / ``["replace_frame", 下标]``
* ``["band", bands 记录下标]``（先前只有帧头的频带可以后到）
* ``["read", [start, end)]``：接收过程中按区间取数
* ``["end", stream_length]``：流结束标记
* ``["permanent_missing", frame]``：只适用于所列接收过程

``frames`` / ``bands`` 是解码端自己的另一份录制，与分析端的
``signal`` / ``schedule`` 相互独立，回放器只通过下标引用它们。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .synthesis import ReadResult, RejectedReplacement, StreamDecoder

__all__ = ["ReplayTrace", "replay_delivery"]


@dataclass
class ReplayTrace:
    """一次回放的完整轨迹，供验收逐项检查。"""

    decoder: StreamDecoder
    reads: list[ReadResult] = field(default_factory=list)
    rejected: list[RejectedReplacement] = field(default_factory=list)
    events: list[list] = field(default_factory=list)

    def last_read(self) -> ReadResult:
        return self.reads[-1]


def replay_delivery(
    decoder: StreamDecoder,
    events: list[list],
    *,
    frames: list[list],
    bands: list[dict],
) -> ReplayTrace:
    """按顺序消费 delivery 事件，返回回放轨迹。

    Args:
        decoder: 已绑定窗族的解码端。
        events: delivery 记录（下标引用 ``frames`` / ``bands``）。
        frames: 解码端录制的完整帧表。
        bands: 解码端录制的频带表。
    """
    trace = ReplayTrace(decoder=decoder)
    for event in events:
        trace.events.append(event)
        kind = event[0]
        if kind == "frame_header":
            decoder.frame_header(*event[1])
        elif kind == "frame":
            decoder.complete_frame(frames[event[1]])
        elif kind == "replace_frame":
            outcome = decoder.replace_frame(frames[event[1]])
            if isinstance(outcome, RejectedReplacement):
                trace.rejected.append(outcome)
        elif kind == "band":
            decoder.band(bands[event[1]])
        elif kind == "read":
            trace.reads.append(decoder.read(*event[1]))
        elif kind == "end":
            decoder.end_stream(event[1])
        elif kind == "permanent_missing":
            decoder.mark_permanent_missing(event[1])
        else:
            raise ValueError(f"未知 delivery 事件: {kind!r}")
    return trace
