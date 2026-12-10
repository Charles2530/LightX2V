"""Load unchanged existing MUSIQ source without unrelated pyiqa architecture imports."""

import importlib
import sys
import types
from pathlib import Path

SOURCE = Path("/mnt/afs_1/charles/envs/vbench/lib/python3.10/site-packages/pyiqa")


def load_class():
    for name in ["pyiqa", "pyiqa.archs", "pyiqa.data", "pyiqa.utils", "pyiqa.matlab_utils"]:
        module = types.ModuleType(name)
        module.__path__ = [str(SOURCE.joinpath(*name.split(".")[1:]))]
        sys.modules[name] = module
    padding = importlib.import_module("pyiqa.matlab_utils.padding")
    package = sys.modules["pyiqa.matlab_utils"]
    package.ExactPadding2d = padding.ExactPadding2d
    package.exact_padding_2d = padding.exact_padding_2d
    return importlib.import_module("pyiqa.archs.musiq_arch").MUSIQ
