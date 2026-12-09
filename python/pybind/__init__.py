# torch has to be imported before importing pybind libtorch modules otherwise a segfault will be thrown
import sys

import torch  # noqa F401

from python.utils import BUILD_DIR

sys.path.append(str(BUILD_DIR / "training/"))
sys.path.append(str(BUILD_DIR / "engine"))

import engine_bind  # pyright: ignore
import self_play_bind  # pyright: ignore

sys.modules[__name__ + ".engine_bind"] = engine_bind
sys.modules[__name__ + ".self_play_bind"] = self_play_bind
sys.modules["pybind.engine_bind"] = engine_bind
sys.modules["pybind.self_play_bind"] = self_play_bind
