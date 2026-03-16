import platform
from setuptools import setup, find_packages

# build custom rasterizer
# build with `python setup.py install`
# On macOS/Apple Silicon: builds CPU-only (no CUDA needed)
# On Linux/Windows with CUDA: builds with GPU support

if platform.system() == 'Darwin':
    from torch.utils.cpp_extension import BuildExtension, CppExtension
    custom_rasterizer_module = CppExtension(
        'custom_rasterizer_kernel',
        [
            'lib/custom_rasterizer_kernel/rasterizer.cpp',
            'lib/custom_rasterizer_kernel/grid_neighbor.cpp',
        ],
        define_macros=[('CPU_ONLY', '1')],
    )
else:
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    custom_rasterizer_module = CUDAExtension('custom_rasterizer_kernel', [
        'lib/custom_rasterizer_kernel/rasterizer.cpp',
        'lib/custom_rasterizer_kernel/grid_neighbor.cpp',
        'lib/custom_rasterizer_kernel/rasterizer_gpu.cu',
    ])

setup(
    packages=find_packages(),
    version='0.1',
    name='custom_rasterizer',
    include_package_data=True,
    package_dir={'': '.'},
    ext_modules=[
        custom_rasterizer_module,
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)
