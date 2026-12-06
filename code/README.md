# code/ —— 源代码

MVP 分层：`main.py` 组装 → 前端/后端实现契约 → `presenter` 只依赖契约 → `model` 纯逻辑。
换前端或后端只需改 `main.py` 一行。

## 目录结构

```
code/
├── main.py              # 组装入口（唯一知道具体类的地方）
├── contracts.py         # 接口契约：IGameView / IHandSource / HandFrame / 归一化与相似度
├── model.py             # 游戏规则：出题、判定、计分、通关、标定
├── view.py              # 图形界面（PySide6 被动视图）
├── presenter.py         # 主循环（30fps）与输入协调
├── gestures_data.py     # 七种手势模板（真实手型，缺失时用程序化构造兜底）
├── requirements.txt
├── assets/
│   ├── mlp.pth          # 分类器权重（state_dict，92.4% 验证准确率）
│   ├── gestures.json    # 手势模板（从训练数据生成）
│   └── sfx/             # 音效（通过 / 通关）
├── recognition/         # 后端实现
│   ├── mp_hand_source.py    # MediaPipe 手部识别（几何匹配用）
│   └── mlp_hand_source.py   # 识别 + 自训练 MLP 分类（默认后端）
├── alt/                 # 替换实现
│   ├── cli_view.py          # 终端字符前端
│   └── replay_hand_source.py # JSON 帧回放后端
├── backend_gesture/     # 分类器训练管线（HaGRID 数据集）
│   ├── dataset.py           # 42 维特征 Dataset
│   ├── classifier.py        # MLP 结构（42→128→64→7）
│   ├── extract_features.py  # 图像 → 关键点特征
│   └── train.py             # 训练脚本
├── tools/               # 产物再生脚本（非运行时依赖）
│   ├── build_gesture_templates.py  # 生成 assets/gestures.json
│   ├── gen_sfx.py                  # 生成 assets/sfx/*.wav
│   └── gen_report_figures.py       # 生成报告插图
├── tests/               # 单元测试（94 用例，不启动 GUI、不开摄像头）
└── examples/            # 老师提供的参考代码（不参与运行）
    ├── teacher_backend/ #   CNN 手势流水线示例
    ├── teacher_frontend/#   数据采集示例
    └── prompt.md        #   MVP 架构范本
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

```bash
python -m pytest tests/ -q     # 94 用例，约 3 秒
```

## 训练（可选，重建 assets/mlp.pth）

仓库已附带训练好的模型与模板，正常运行不需要这一步。要从头复现：

```bash
# 1. 下载 HaGRID 采样集（CC BY 4.0）
#    Kaggle: innominate817/hagrid-sample-30k-384p （约 860 MB）
#    解压后把 train_val_{palm,fist,peace,one,like,three,call} 七个目录
#    放到 ../dataset/hagrid_7cls/<类名>/（one 目录对应 point）

# 2. 提取 42 维关键点特征
python backend_gesture/extract_features.py \
    --data_root ../dataset/hagrid_7cls --out ../dataset/processed --per-class 400

# 3. 训练（Apple Silicon 自动用 MPS，约 4 秒）
python backend_gesture/train.py -data_path ../dataset/processed -epoch 30

# 4. 重新生成左栏展示用的手势模板
python tools/build_gesture_templates.py
```

数据集与中间产物放在 `dataset/`（已加入 `.gitignore`，不入库）。
