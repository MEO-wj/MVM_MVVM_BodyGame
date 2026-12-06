"""组装入口：全项目唯一知道具体类的地方（依赖注入）。"""
import argparse
import os
import sys


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="体感手势匹配游戏（MVP 架构）")
    parser.add_argument("--view", choices=["gui", "cli"], default="gui",
                        help="前端实现：gui=PySide6 双栏窗口（默认）/ cli=终端字符界面")
    parser.add_argument("--source", choices=["mediapipe", "replay", "mlp"], default="mlp",
                        help="后端实现：mlp=自训练分类器（默认，准确率 92%%）/ mediapipe=几何模板匹配（无需模型）/ replay=JSON 帧回放")
    parser.add_argument("--replay", default=None,
                        help="回放 JSON 文件路径（--source replay 时使用；缺省自动生成示例帧)")
    parser.add_argument("--replay-fps", type=float, default=30.0,
                        help="回放帧率（默认 30）")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号（默认 0）")
    parser.add_argument("--threshold", type=float, default=0.85,
                        help="判定阈值（默认 0.85；分类置信度或几何相似度达到即算达标帧）")
    parser.add_argument("--threshold-calibrated", type=float, default=0.85,
                        help="已标定（真手目标）判定阈值（默认 0.85）")
    parser.add_argument("--hold", type=int, default=30,
                        help="通过所需连续达标帧数（默认 30，30fps 下约 1 秒）")
    return parser.parse_args(argv)


def build_hand_source(args):
    """组装后端（IHandSource 实现）——换后端只改这里。"""
    if args.source == "replay":
        from alt.replay_hand_source import ReplayHandSource, make_sample_frames, save_json

        path = args.replay
        if not path:
            # 未指定回放文件：生成示例帧供快速演示
            path = os.path.join("output", "sample_hands.json")
            os.makedirs(os.path.dirname(path), exist_ok=True)
            if not os.path.exists(path):
                save_json(make_sample_frames(frame_count=45), path)
                print(f"[main] 已生成示例回放数据: {path}")
        return ReplayHandSource(path, fps=args.replay_fps)
    if args.source == "mlp":
        # 第三后端：MediaPipe 识别 + 自训练 MLP 分类（HaGRID 数据集训练）
        from recognition.mlp_hand_source import MlpGestureSource
        return MlpGestureSource(camera_index=args.camera)
    # 默认后端：摄像头 + MediaPipe Hands（预训练模型，无需训练数据）
    from recognition.mp_hand_source import MediaPipeHandSource
    return MediaPipeHandSource(camera_index=args.camera)


def main(argv=None):
    args = parse_args(argv)
    from contracts import normalize_hand  # noqa: F401  (契约层自检导入)
    from model import GameModel
    from presenter import Presenter

    app = None
    if args.view == "gui":
        from PySide6.QtWidgets import QApplication
        from view import MainView
        app = QApplication(sys.argv)
        view = MainView()                       # ← 换前端：改为 CliView()
    else:
        from alt.cli_view import CliView
        view = CliView()                        # 前端替换示例（--view cli）

    source = build_hand_source(args)            # ← 换后端：替换此函数内一行
    # 分类器后端（mlp）：阈值/保持帧/抖动容忍按分类器特性调整——
    # 分类器准确率 ~92%，连续 30 帧全对仅 8%，故 hold 降到 10 帧、
    # 允许 miss_decay=4 的偶发误判容忍；几何后端保持严格清零。
    if args.source == "mlp":
        model = GameModel(threshold=args.threshold,
                          threshold_calibrated=args.threshold_calibrated,
                          hold_frames=max(5, min(args.hold, 10)),
                          miss_decay=4)
    else:
        model = GameModel(threshold=args.threshold,
                          threshold_calibrated=args.threshold_calibrated,
                          hold_frames=args.hold)
    presenter = Presenter(model, view, source)
    view.on_key(presenter.on_key)

    try:
        if app is not None:
            view.show()
            sys.exit(app.exec())
        else:
            view.run()                          # CLI 自带输入主循环
    finally:
        presenter.stop()


if __name__ == "__main__":
    main()
