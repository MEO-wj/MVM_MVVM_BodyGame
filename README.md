# 体感手势匹配游戏（MVP 架构）

ISI3003A Python 开发实训课程项目。

摄像头识别手部 21 关键点，与屏幕上的目标手势比对，摆对并保持片刻即通过；
一局七个手势，全过通关。无倒计时、无失败上限。

前后端通过接口契约层解耦，换界面或换识别算法都只改 `main.py` 一行。

## 目录结构

```
项目根/
├── code/        # 源代码（MVP 分层 + 两个替换实现 + 测试）
├── dataset/     # 训练数据与中间产物（不入库，可由脚本重建）
├── docs/        # 课程项目要求 PDF
├── figures/     # 报告插图（由 code/tools 生成）
└── report/      # 技术报告（main.tex / main.pdf）
```

## 快速开始

```bash
cd code
pip install -r requirements.txt
python main.py                              # 图形界面 + 摄像头识别（默认）
python main.py --source mediapipe            # 改用几何模板匹配（无需模型）
python main.py --view cli --source replay    # 终端 + 回放数据（零依赖演示）
```

操作：`R` 重开，`C` 标定当前手势，关闭窗口退出。

## 环境

Python 3.9+；依赖见 `code/requirements.txt`（PySide6、MediaPipe、OpenCV、PyTorch、pytest）。
Apple Silicon 上训练自动使用 MPS 加速。

## 小组成员

| 成员 | 分工 |
|------|------|
| 陈子俊（2024612033） | 契约层与 Model、识别后端、单元测试、架构验收 |
| 史一飞（2024612031） | View 界面、终端前端、演示视频、报告排版 |
