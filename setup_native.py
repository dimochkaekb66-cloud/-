import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

if os.name == "nt":
    compile_args = ["/O2", "/std:c++20"]
else:
    compile_args = ["-O3", "-std=c++20"]

setup(
    name="bro-ai-native",
    version="0.5.0",
    ext_modules=[
        CppExtension(
            name="bro_ai._bro_native",
            sources=["native/bro_native.cpp"],
            extra_compile_args=compile_args,
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
