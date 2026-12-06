# -*- coding: utf-8 -*-
"""演示：接入新后端跑游戏（不修改 main.py）。

用途：录屏/答辩时展示"扩展后端"的效果——
新增一个实现 IHandSource 的类（见 demo_backend.py，约 30 行），
用现有的 MainView + GameModel + Presenter 直接组装起来即可运行，
游戏会自动逐题通过直到通关（因为演示后端依次给出七个手势）。

运行：
    python dev/examples/demo_run.py
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", "code"))   # 项目代码
sys.path.insert(0, _HERE)                                     # demo_backend

from PySide6.QtWidgets import QApplication                      # noqa: E402

from demo_backend import FixedGestureSource                     # noqa: E402
from model import GameModel                                     # noqa: E402
from presenter import Presenter                                 # noqa: E402
from view import MainView                                       # noqa: E402


def main():
    app = QApplication(sys.argv)

    view = MainView()                       # 现有前端，未改动
    model = GameModel(threshold=0.85, hold_frames=5)   # 现有规则，未改动
    source = FixedGestureSource()           # ← 新后端
    presenter = Presenter(model, view, source)

    view.on_key(presenter.on_key)
    view.show()
    try:
        sys.exit(app.exec())
    finally:
        presenter.stop()


if __name__ == "__main__":
    main()
