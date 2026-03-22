"""Build script for sim_module C++ extension."""
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ext_modules = [
    Pybind11Extension(
        "sim_module",
        ["sim_module.cpp"],
        extra_compile_args=["-O3", "-fopenmp", "-std=c++17"],
        extra_link_args=["-fopenmp"],
    ),
]

setup(
    name="sim_module",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
)
