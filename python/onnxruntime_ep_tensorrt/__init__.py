from __future__ import annotations

import pathlib

__all__ = ["get_ep_name", "get_ep_names", "get_library_path"]

module_dir = pathlib.Path(__file__).parent


def get_library_path() -> str:
    path = module_dir / "libonnxruntime_ep_tensorrt.so"
    if not path.is_file():
        raise FileNotFoundError(path)
    return str(path)


def get_ep_name() -> str:
    return "TensorRTPluginExecutionProvider"


def get_ep_names() -> list[str]:
    return [get_ep_name()]
