from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='mesh_utils_extensions',
    ext_modules=[
        CppExtension(
            'edge_to_face_tensors',
            ['edge_to_face_tensors.cpp'],
        ),
        CppExtension(
            'edge_to_face_arrays',
            ['edge_to_face_arrays.cpp'],
        ),
    ],
    cmdclass={'build_ext': BuildExtension}
)
