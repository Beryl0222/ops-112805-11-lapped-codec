# 区间声谱的窗类型与交换帧

本项目保存可独立交换的合成张量和相关资料，并提供 Python CPU 的分段
MDCT/IMDCT 分析与合成部件。输入字段含义见 [交换约定](exchange.md)，
参考输入位于 examples/cases.json。

使用 Python 3.11.2。安装固定依赖后，可查看参考输入并验证资料的完整性。

```sh
python3 -m pip install -r requirements.txt
python3 -m json.tool examples/cases.json
python3 -m unittest discover -s tests -v
# 隔离模式（python -I）下需显式指定顶层目录：
python3 -I -m unittest discover -s tests -t . -v
```

随附测试读取合成资料并检查约定涉及的代表性输入。

## 包结构：`segmdct/`

| 模块 | 角色 | 主要内容 |
| --- | --- | --- |
| `windows.py` | 窗族与接缝约束 | `SeamLibrary`、`build_window`、`check_seam_pair`：镜像互补平方根窗、重叠位置平方和为 1、TDAC 相容规则 |
| `transform.py` | 变换原语 | `analysis_kernel`、`mdct`、`imdct`：资料约定核 `cos(pi/N*(n+0.5+N/2)*(k+0.5))`，逆端同核加 `2/N` |
| `analysis.py` | 编码端 | `AnalysisEncoder`、`analyze_signal`、`split_bands`：按全局时标与端点补零制备帧系数，整序列往返校验 |
| `synthesis.py` | 解码端 | `StreamDecoder`、`ReadResult`、`SampleStatus`、`GapReason`：按半开区间流式合成、逐样本状态与保守误差上界、更正仲裁、有限活跃帧工作区 |
| `replay.py` | 事件回放 | `replay_delivery`：按交换资料的 delivery 事件序列驱动解码端 |

### 编码端：由 PCM 制备系数

```python
from segmdct import SeamLibrary, analyze_signal

library = SeamLibrary.from_mapping(hop, seams_mapping)
frames, max_roundtrip_error = analyze_signal(signal, schedule, library)
record = frames[0].as_record()   # [frame_index, left_seam, right_seam, coeffs]
```

`schedule` 的每项为 `[frame_index, 左交界 ID, 右交界 ID]`；相邻帧在
交界处必须引用同一交界 ID，否则 `WindowError`。合法换窗的完整序列
在 `atol`（默认 1e-9）内往返。

### 解码端：按时间区间读取

```python
from segmdct import StreamDecoder, SampleStatus, replay_delivery

decoder = StreamDecoder(library, active_frames=limits["active_frames"])
trace = replay_delivery(decoder, delivery_events, frames=frames_table, bands=bands_table)
result = decoder.read(start, end)        # 半开样本区间
result.status                            # 逐样本 confirmed/preview/unavailable/outside
result.error_bound                       # 逐样本保守绝对误差上界
result.reasons                           # need_neighbor/incomplete_bands/incompatible/permanent
result.confirmed_span                    # 稳定的已确认时间范围
result.gaps                              # 间断位置（全局半开区间 + 原因）
```

关键语义：

* **三种资料状态**：未到、永久缺片、流外零（结束标记之外）。永久缺片
  不会被结束标记解释成正常端点延拓。
* **帧头与频带分离**：帧头先到即可区分"帧未知"与"带未齐"；估计带用
  逐系数 `abs_bound`，`zero` 带显式确定全零，精确带可后到补全。
* **保守误差**：未知系数填零的试听值，其误差上界按实际重叠窗由
  三角不等式传播；同一采样点收到的两帧局部误差取**和**，不各自达标即
  判达标。无任何上界的未知带对应样本不给试听值。
* **更正仲裁**：`replace_frame` 若改变任何已交割样本的值则整体拒绝并
  保留已交割值；普通 `frame` 消息不带更正授权。
* **有限工作区**：合成只在覆盖请求区间的活跃帧集合内进行，不展开整条
  流；区间跨越的帧数超过 `active_frames` 时工作区沿时间轴滑动分块合成，
  已接收帧元数据始终保留，结果与无容量限制时逐位一致。重读区间值稳定，
  已交割样本不会被重复通知。
