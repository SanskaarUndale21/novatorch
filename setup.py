"""
TitanCore setup.py - builds the CUDA extension via CMake.
Supports both `pip install .` and `python setup.py build_ext --inplace`.
"""
import os
import sys
import subprocess
import shutil
from pathlib import Path

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext


class CMakeBuild(build_ext):
    def run(self):
        try:
            subprocess.check_call(["cmake", "--version"])
        except OSError:
            raise RuntimeError("CMake must be installed to build TitanCore")

        for ext in self.extensions:
            self.build_extension(ext)

    def build_extension(self, ext):
        ext_dir    = Path(self.get_ext_fullpath(ext.name)).parent.absolute()
        source_dir = Path(__file__).parent.absolute()
        build_dir  = source_dir / "build"

        build_dir.mkdir(parents=True, exist_ok=True)

        # Detect CUDA compute capability from nvidia-smi
        arch = detect_cuda_arch()

        cmake_args = [
            f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={ext_dir}",
            f"-DPYTHON_EXECUTABLE={sys.executable}",
            f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
            "-DCMAKE_BUILD_TYPE=Release",
        ]

        if sys.platform == "win32":
            # Windows: use Visual Studio generator
            cmake_args += [
                "-DCMAKE_GENERATOR_PLATFORM=x64",
            ]
            build_args = ["--config", "Release", "--", "/m"]
        else:
            build_args = ["--", f"-j{os.cpu_count() or 4}"]

        build_args = ["--build", str(build_dir)] + build_args

        # Configure
        subprocess.check_call(
            ["cmake", str(source_dir)] + cmake_args,
            cwd=str(build_dir)
        )
        # Build
        subprocess.check_call(
            ["cmake"] + build_args
        )


def detect_cuda_arch():
    """Try to detect GPU compute capability, default to 75 (Turing)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL, text=True
        ).strip()
        cap = out.split("\n")[0].replace(".", "")
        return cap
    except Exception:
        return "75"  # Default: Turing (RTX 2080)


setup(
    name="titancore",
    version="0.1.0",
    author="TitanCore Contributors",
    description="Production-grade CUDA deep learning framework",
    long_description=(Path(__file__).parent / "README.md").read_text(errors="ignore"),
    long_description_content_type="text/markdown",
    packages=[
        "titancore",
        "titancore.nn",
        "titancore.optim",
        "titancore.data",
        "titancore.profiler",
        "titancore.jit",
    ],
    ext_modules=[Extension("titancore._titancore_C", sources=[])],
    cmdclass={"build_ext": CMakeBuild},
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.21",
        "tqdm>=4.60",
    ],
    extras_require={
        "dashboard": [
            "fastapi>=0.100",
            "uvicorn>=0.23",
            "websockets>=11",
            "pynvml>=11",
        ],
        "dev": [
            "pytest>=7",
            "matplotlib>=3.5",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3",
        "Programming Language :: C++",
    ],
)
