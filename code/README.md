# 体感手势匹配游戏（MVP 架构）

摄像头识别手部 21 关键点，与屏幕上的目标手势比对，摆对并保持片刻即通过；
一局七个手势，全过通关。无倒计时、无失败上限。

前后端通过接口契约层解耦，换界面或换识别算法都只改 `main.py` 一行。

## 目录结构

```
code/
├── main.py          # 组装入口（唯一知道具体类的地方）
├── contracts.py     # 接口契约：IGameView / IHandSource / HandFrame / 归一化与相似度
├── model.py         # 游戏规则 + 七种手势模板
├── view.py          # 图形界面（PySide6 被动视图）
├── presenter.py     # 主循环（30fps）与输入协调
├── requirements.txt
├── assets/
│   ├── mlp.pth      # 分类器权重（state_dict，92.4% 验证准确率）
│   ├── gestures.json# 七种手势模板（真实手型）
│   └── sfx/         # 音效（通过 / 通关）
├── backend/         # 手势识别后端
│   ├── mp_hand.py       # MediaPipe 关键点提取（几何匹配用）
│   └── mlp_hand.py      # 识别 + 自训练 MLP 分类（默认后端）
└── alt/             # 替换实现
    ├── cli_view.py      # 终端字符前端
    └── replay.py        # JSON 帧回放后端
```

提交包根目录另有 `report.pdf`（技术报告）与 `demo.mp4`（演示视频）。
开发过程材料（单元测试、训练管线、数据集、报告 LaTeX 源、插图源文件）未包含在内。

## 部署与运行

**环境**：Python 3.9+，macOS / Linux / Windows 均可。依赖见同目录的 `requirements.txt`
（PySide6、MediaPipe、OpenCV、PyTorch、pytest）。

```bash
# 1. 安装依赖（在本目录下执行）
pip3 install -r requirements.txt

# 2. 运行（默认：图形界面 + 摄像头 + 自训练分类器）
python3 main.py

# 其他后端 / 前端（替换演示）
python3 main.py --source mediapipe            # 几何模板匹配，不依赖模型文件
python3 main.py --view cli --source replay    # 终端界面 + 回放数据，零硬件依赖
```

> macOS 与 Linux 上请用 `python3` / `pip3`（系统不自带 `python` 命令）；
> Windows 上一般用 `python` / `pip`。

第一次运行 macOS 会弹窗申请摄像头权限，允许后即可；若画面全黑，到
「系统设置 → 隐私与安全性 → 摄像头」里勾选终端（或 Python）。

**操作**：`R` 重开一局，`C` 标定当前手势模板，关闭窗口退出。

**模型与数据**：已附带训练好的 `assets/mlp.pth`（60 KB）、手势模板
`assets/gestures.json` 与音效，装完依赖即可直接运行，无需训练。

**测试**：单元测试共 94 个（不启动 GUI、不开摄像头），开发期随源码维护，
未包含在提交包内。

## 小组成员

| 成员 | 分工 |
|------|------|
| 陈子俊（2024612033） | 契约层与 Model、识别后端、单元测试、架构验收 |
| 史一飞（2024612031） | View 界面、终端前端、演示视频、报告排版 |
