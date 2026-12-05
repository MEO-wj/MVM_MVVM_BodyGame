"""姿态识别服务包：IHandSource 的各种后端实现。

- mp_hand_source.MediaPipeHandSource  默认后端：摄像头 + MediaPipe Hands
  （预训练模型，零训练数据；HandFrame 附带 BGR 预览帧供 View 显示）
- 替换后端见 alt/replay_hand_source.ReplayHandSource（JSON 帧回放）
"""
