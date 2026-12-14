"""Build the optional CPU extension in place, independently of CUDA/CMake."""

import os
import shlex
import subprocess
import sysconfig
from pathlib import Path
from tempfile import TemporaryDirectory


def build():
    try:
        import pybind11
    except ImportError as exc:
        raise SystemExit(
            "Install the optional build dependency with python -m pip install pybind11"
        ) from exc

    root = Path(__file__).resolve().parent
    output = root / ("_native" + sysconfig.get_config_var("EXT_SUFFIX"))
    with TemporaryDirectory(dir=root) as tmp:
        binary = Path(tmp) / output.name
        subprocess.run(
            [
                *shlex.split(os.environ.get("CXX", "c++")),
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                "-fvisibility=hidden",
                "-fno-fast-math",
                "-ffp-contract=off",
                "-I" + pybind11.get_include(),
                "-I" + sysconfig.get_path("include"),
                str(root / "ring.cpp"),
                "-o",
                str(binary),
            ],
            check=True,
        )
        binary.replace(output)
    print(output)


if __name__ == "__main__":
    build()
