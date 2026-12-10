"""Build script for beam (fast estimator of redshift-space bispectrum multipoles).

The C/SIMD core is compiled as a plain shared library loaded via ctypes, linking both
single-precision (libfftw3f) and double-precision (libfftw3) FFTW3 with OpenMP.
"""
import os
import shlex
from pathlib import Path

from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext


class BuildPlainSharedLib(build_ext):
    """Plain ctypes shared library without PyInit symbol export."""

    def get_export_symbols(self, ext):
        return []


inc = shlex.split(os.environ.get("FFTW_INC", ""))
lib = shlex.split(os.environ.get("FFTW_LIB", "-lfftw3f -lfftw3"))
opt = shlex.split(
    os.environ.get("BEAM_CFLAGS", "-O3 -march=native -fno-math-errno -fno-trapping-math")
)

core = Extension(
    "beam._core",
    sources=["beam/src/beam_core.c"],
    depends=["beam/src/beam_simd.inc"],
    include_dirs=["beam/src"],
    extra_compile_args=opt + ["-std=gnu11", "-fopenmp"] + inc,
    extra_link_args=["-fopenmp"] + lib + ["-lm"],
)

setup(
    name="beam",
    version="1.0.0",
    description="Fast estimator of the angular multipoles B_l^m(k1, mu, t) of the redshift-space bispectrum",
    author="Sukhdeep Singh Gill",
    url="https://github.com/sukhdeepsinghgill/beam",
    license="MIT",
    classifiers=[
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: C",
        "Operating System :: POSIX :: Linux",
        "Topic :: Scientific/Engineering :: Astronomy",
        "Topic :: Scientific/Engineering :: Physics",
    ],
    long_description=Path(__file__).with_name("README.md").read_text(),
    long_description_content_type="text/markdown",
    packages=find_packages(include=["beam", "beam.*"]),
    package_data={"beam": ["src/*.c", "src/*.inc"]},
    ext_modules=[core],
    cmdclass={"build_ext": BuildPlainSharedLib},
    python_requires=">=3.9",
    install_requires=["numpy>=1.22", "scipy>=1.15"],
    extras_require={"plot": ["matplotlib"], "nbody": ["h5py", "hdf5plugin"], "quijote": ["h5py", "hdf5plugin"], "abacus": ["abacusutils"], "test": ["pytest", "scipy>=1.15"],
                    "examples": ["matplotlib", "jupyter", "nbformat"]},
)
