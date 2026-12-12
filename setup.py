"""Build the C ABI library as a stable-ABI extension shipped next to quditstim.py."""
import platform
import sys

from setuptools import Extension, setup

if platform.machine().lower() not in {"amd64", "x86_64"} or sys.maxsize <= 2**32:
    raise RuntimeError("QuditStim requires a 64-bit x86 CPU with AVX2 and BMI1")

windows = sys.platform == "win32"
setup(
    ext_modules=[
        Extension(
            "_quditstim_native",
            sources=["src/python_module.cpp", "src/quditstim_v01.cpp"],
            depends=["include/quditstim_core.hpp"],
            include_dirs=["include"],
            language="c++",
            define_macros=[("Py_LIMITED_API", "0x03090000")],
            py_limited_api=True,
            extra_compile_args=(
                ["/O2", "/std:c++20", "/arch:AVX2", "/EHsc", "/utf-8"]
                if windows else ["-O3", "-std=c++20", "-mavx2", "-mbmi", "-pthread"]
            ),
            extra_link_args=[] if windows else ["-pthread"],
        )
    ],
    options={"bdist_wheel": {"py_limited_api": "cp39"}},
)
