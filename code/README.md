# code/ —— 源代码

MVP 分层：`main.py` 组装 → 前端/后端实现契约 → `presenter` 只依赖契约 → `model` 纯逻辑。
换前端或后端只需改 `main.py` 一行。

## 目录结构

```
code/
├── main.py              # 组装入口（唯一知道具体类的地方）
├── contracts.py         # 接口契约：IGameView / IHandSource / HandFrame / 归一化与相似度
├── model.py             # 游戏规则 + 七种手势模板（真实手型，缺失时程序化兜底）
├── view.py              # 图形界面（PySide6 被动视图）
├── presenter.py         # 主循环（30fps）与输入协调
├── requirements.txt
├── assets/
│   ├── mlp.pth          # 分类器权重（state_dict，92.4% 验证准确率）
│   ├── gestures.json    # 手势模板（从训练数据生成）
│   └── sfx/             # 音效（通过 / 通关）
├── backend/             # 手势识别后端
│   ├── mp_hand.py           # MediaPipe 手部识别（几何匹配用）
│   └── mlp_hand.py          # 识别 + 自训练 MLP 分类（默认后端）
├── alt/                 # 替换实现
│   ├── cli_view.py          # 终端字符前端
│   └── replay.py            # JSON 帧回放后端
```


## 运行

```bash
pip install -r requirements.txt
python main.py                              # 默认：摄像头 + MLP 分类
python main.py --source mediapipe            # 几何模板匹配（无需模型）
python main.py --view cli --source replay    # 终端 + 回放（零依赖）
python main.py --threshold 0.9 --hold 15     # 判定阈值（默认 0.85）与保持帧数（默认 10）
```

## 测试

单元测试共 94 个（不启动 GUI、不开摄像头），开发期随源码维护，未包含在提交包中。
