"""分段 MDCT/IMDCT 分析与合成部件（Python CPU）。

模块划分：

* :mod:`segmdct.windows`   —— 窗族（交界）定义与完全重建约束检查；
* :mod:`segmdct.transform` —— 资料约定核的 MDCT/IMDCT 原语；
* :mod:`segmdct.analysis`  —— 编码端：由 PCM 波形制备帧系数；
* :mod:`segmdct.synthesis` —— 解码端：按半开时间区间读取、状态标注与误差上界；
* :mod:`segmdct.replay`    —— 按交换资料的 delivery 事件序列驱动解码端。

交换资料（``exchange.md`` / ``examples/cases.json``）规定窗族、转换边界、
全局时标、端点延拓与流结束标记，本包只实现其规定的语义，不自行发明窗类型。
"""

from .windows import SeamLibrary, WindowError, build_window, check_seam_pair
from .transform import mdct, imdct, analysis_kernel
from .analysis import AnalysisEncoder, EncodedFrame, analyze_signal, rebuild_stream, split_bands
from .synthesis import (
    StreamDecoder,
    ReadResult,
    SampleStatus,
    GapReason,
    FrameState,
    FrameRecord,
    RejectedReplacement,
)
from .replay import replay_delivery

__all__ = [
    "SeamLibrary",
    "WindowError",
    "build_window",
    "check_seam_pair",
    "mdct",
    "imdct",
    "analysis_kernel",
    "AnalysisEncoder",
    "EncodedFrame",
    "analyze_signal",
    "rebuild_stream",
    "split_bands",
    "StreamDecoder",
    "ReadResult",
    "SampleStatus",
    "GapReason",
    "FrameState",
    "FrameRecord",
    "RejectedReplacement",
    "replay_delivery",
]
