from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy

setup(
    ext_modules=cythonize([
        Extension(
            "lie_learn.representations.SO3.irrep_bases",
            ["lie_learn/representations/SO3/irrep_bases.pyx"],
            include_dirs=[numpy.get_include()],
        )
    ]),
)