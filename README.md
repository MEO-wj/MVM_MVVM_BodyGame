# 体感手势匹配游戏（MVP 架构）

ISI3003A Python 开发实训课程项目。

摄像头识别手部 21 关键点，与屏幕上的目标手势比对，摆对并保持片刻即通过；
一局七个手势，全过通关。无倒计时、无失败上限。

前后端通过接口契约层解耦，换界面或换识别算法都只改 `main.py` 一行。

## 目录结构

按课程提交要求组织：

```
[MVM_MVVM_BodyGame]/
├── code/        # 源代码（含 README、requirements.txt）
├── report.pdf   # 技术报告
└── demo.mp4     # 演示视频（录制后放入）
```

开发过程材料（单元测试、训练管线、数据集、报告 LaTeX 源、插图源文件）未包含在提交包内。

## 部署与运行

**环境**：Python 3.9+，macOS / Linux / Windows 均可。依赖见 `code/requirements.txt`
（PySide6、MediaPipe、OpenCV、PyTorch、pytest）。

```bash
# 1. 安装依赖
cd code
pip install -r requirements.txt

# 2. 运行（默认：图形界面 + 摄像头 + 自训练分类器）
python main.py

# 其他后端 / 前端（替换演示）
python main.py --source mediapipe            # 几何模板匹配，不依赖模型文件
python main.py --view cli --source replay    # 终端界面 + 回放数据，零硬件依赖
```

第一次运行 macOS 会弹窗申请摄像头权限，允许后即可；若画面全黑，到
「系统设置 → 隐私与安全性 → 摄像头」里勾选终端（或 Python）。

**操作**：`R` 重开一局，`C` 标定当前手势模板，关闭窗口退出。

**测试**：

```bash
python -m pytest ../dev/tests -q   # 94 用例，不启动 GUI、不开摄像头
```

**模型与数据**：已附带训练好的 `code/assets/mlp.pth`（60 KB）、手势模板
`code/assets/gestures.json` 与音效，装完依赖即可直接运行，无需训练。

## 小组成员

| 成员 | 分工 |
|------|------|
| 陈子俊（2024612033） | 契约层与 Model、识别后端、单元测试、架构验收 |
| 史一飞（2024612031） | View 界面、终端前端、演示视频、报告排版 |
