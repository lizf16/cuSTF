import os
import platform
import re
import subprocess
import sys
from pathlib import Path

from setuptools import setup, Extension
from setuptools.command.build_ext import build_ext
import pybind11 # Make sure pybind11 is imported for get_include()

# --- Function to find CUDA path (remains the same) ---
def find_cuda_path():
    """Try to find the CUDA toolkit path."""
    # Check common environment variables
    cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    if cuda_home:
        print(f"Found CUDA via environment variable CUDA_HOME/CUDA_PATH: {cuda_home}")
        return cuda_home

    # Check default installation paths
    if platform.system() == "Windows":
        program_files = os.environ.get('ProgramFiles', 'C:\\Program Files')
        # Check standard versions first
        possible_paths = [os.path.join(program_files, f"NVIDIA GPU Computing Toolkit\\CUDA\\v{v}")
                          for v in ["12.6", "12.5", "12.4", "12.3", "12.2", "12.1", "12.0", "11.8", "11.7", "11.6", "11.5", "11.4", "11.3", "11.2", "11.1", "11.0"]] # Added 12.6
        # Check generic path
        generic_path = os.path.join(program_files, "NVIDIA GPU Computing Toolkit\\CUDA")
        if os.path.exists(os.path.join(generic_path, "include")) and os.path.exists(os.path.join(generic_path, "lib", "x64")):
             print(f"Found CUDA at generic path: {generic_path}")
             return generic_path

        for path in possible_paths:
            if os.path.exists(path):
                 print(f"Found CUDA at: {path}")
                 return path

    elif platform.system() == "Linux":
        # Check common paths, usr/local/cuda is typical
        if os.path.exists("/usr/local/cuda/include") and os.path.exists("/usr/local/cuda/lib64"):
             print("Found CUDA at: /usr/local/cuda")
             return "/usr/local/cuda"
        # Add check for nvcc in PATH
        try:
            nvcc_path = subprocess.check_output(['which', 'nvcc'], stderr=subprocess.DEVNULL).decode().strip()
            # Heuristic: go two levels up from bin/nvcc
            cuda_path_guess = Path(nvcc_path).parent.parent
            if (cuda_path_guess / "include").exists() and (cuda_path_guess / "lib64").exists():
                 print(f"Found CUDA via nvcc location at: {cuda_path_guess}")
                 return str(cuda_path_guess)
        except (FileNotFoundError, subprocess.CalledProcessError):
            pass # nvcc not found or 'which' command failed

    print("WARNING: CUDA path not found automatically. Set CUDA_HOME or CUDA_PATH environment variable.", file=sys.stderr)
    return None
# --- End of find_cuda_path definition ---

CUDA_PATH = find_cuda_path()
cuda_include_dir = os.path.join(CUDA_PATH, 'include') if CUDA_PATH else None
cuda_lib_dir = os.path.join(CUDA_PATH, 'lib64') if CUDA_PATH and platform.system() != "Windows" else None
if platform.system() == "Windows" and CUDA_PATH:
     cuda_lib_dir = os.path.join(CUDA_PATH, 'lib', 'x64')

# --- Define Compiler/Linker Arguments (Platform Specific) ---
# Common include directories
include_dirs=[
    pybind11.get_include(),
    os.path.abspath('.'), # Include current directory for project headers
]
if cuda_include_dir:
    include_dirs.append(cuda_include_dir)

# Common library directories
library_dirs = []
if cuda_lib_dir:
    library_dirs.append(cuda_lib_dir)

# Platform specific arguments
if platform.system() == "Windows":
    # MSVC Compiler Flags (for cl.exe called by setuptools for .cpp files)
    # /MD: Dynamic Runtime Library (required for Python extensions)
    # /std:c++17: Use C++17 standard
    # /EHsc: Exception Handling Model
    # /W3: Warning Level 3
    # /O2: Optimization level
    cpp_compiler_args = ['/MD', '/std:c++17', '/W3', '/EHsc', '/O2']

    # MSVC Linker Flags
    # cudart.lib: Import library for dynamic CUDA runtime
    link_args = ['cudart.lib']

    # NVCC Host Compiler Flags (passed via -Xcompiler)
    # Must also use /MD and /std:c++17
    nvcc_host_compiler_flags = ['/MD', '/std:c++17', '/EHsc', '/W3']
    # Flags to potentially suppress warnings often triggered by CUDA headers with MSVC
    nvcc_host_compiler_flags.extend(['/wd4244', '/wd4267', '/wd4819', '/wd4251', '/wd4275'])


else: # Linux / macOS (assuming GCC/Clang compatible)
    # Unix Compiler Flags
    # -fPIC: Position Independent Code (required for shared libraries)
    cpp_compiler_args = ['-std=c++17', '-O3', '-Wall', '-Wextra', '-fPIC']

    # Unix Linker Flags
    # -lcudart: Link dynamic CUDA runtime
    # -Wl,-rpath,...: Embed path to CUDA libs so they can be found at runtime
    link_args = ['-lcudart']
    if cuda_lib_dir:
        link_args.append(f'-Wl,-rpath,{cuda_lib_dir}')

    # NVCC Host Compiler Flags
    # Must also use -fPIC
    nvcc_host_compiler_flags = ['-fPIC']


# --- Custom build_ext to handle .cu files with nvcc ---
class CudaBuildExt(build_ext):
    def build_extensions(self):
        if not CUDA_PATH:
             raise RuntimeError("CUDA path not found. Cannot build CUDA extension.")

        # Determine compiler type for platform-specific flags
        compiler_type = self.compiler.compiler_type # 'msvc' or 'unix'

        # Process extensions
        for ext in self.extensions:
            # --- Apply general compile/link args defined earlier ---
            # These are applied by setuptools/distutils automatically
            # but we ensure they are set on the extension object
            ext.extra_compile_args = cpp_compiler_args
            ext.extra_link_args = link_args
            ext.include_dirs = include_dirs
            ext.library_dirs = library_dirs
            # --------------------------------------------------------

            cu_sources = [s for s in ext.sources if s.endswith('.cu')]
            other_sources = [s for s in ext.sources if not s.endswith('.cu')]

            if not cu_sources:
                continue

            # Assuming one .cu file per extension for simplicity
            cu_source = cu_sources[0]

            # --- Compile .cu file separately using nvcc ---
            target_dir = Path(self.build_temp) / Path(cu_source).parent
            target_dir.mkdir(parents=True, exist_ok=True)

            obj_extension = '.obj' if compiler_type == 'msvc' else '.o'
            cu_object_file = target_dir / (Path(cu_source).stem + obj_extension)

            # --- Construct NVCC Command ---
            nvcc_path = os.path.join(CUDA_PATH, 'bin', 'nvcc')
            nvcc_command = [
                nvcc_path,
                '-c',           # Compile only
                cu_source,
                '-o', str(cu_object_file),
                # Include paths for nvcc
                * [f'-I{inc}' for inc in ext.include_dirs],
                # Basic NVCC flags
                '-std=c++17',   # Use C++17 for device code as well
                '--default-stream', 'per-thread',
                '-O3',          # Optimization for device code
                # Add architecture flags if needed, e.g., '-gencode=arch=compute_75,code=sm_75'
            ]

            # Add host compiler specific flags via -Xcompiler
            # Important: Join flags with comma for MSVC if passing multiple via one -Xcompiler
            # Or use multiple -Xcompiler flags
            if compiler_type == 'msvc':
                # Pass flags one by one using multiple -Xcompiler args
                for flag in nvcc_host_compiler_flags:
                    nvcc_command.extend(['-Xcompiler', flag])
                # Alternatively join: nvcc_command.extend(['-Xcompiler', ','.join(nvcc_host_compiler_flags)])
            else: # unix
                for flag in nvcc_host_compiler_flags:
                    nvcc_command.extend(['-Xcompiler', flag])

            print(f"--- Running NVCC --- \n{' '.join(nvcc_command)}")
            try:
                subprocess.check_call(nvcc_command)
            except subprocess.CalledProcessError as e:
                 print(f"NVCC Compilation Failed: {e}")
                 raise # Stop the build

            # Replace .cu source with the compiled object file for the Extension
            ext.sources = other_sources
            ext.extra_objects = [str(cu_object_file)] # Link the CUDA object file

        # Let the default build_ext handle the rest (compiling .cpp, linking)
        super().build_extensions()


# --- Extension Definition ---
ext_modules = [
    Extension(
        'cuSTF_backend',
        sources=['starfm_bindings.cpp', 'starfm_cuda_core.cu'], # List all sources
        # include_dirs, library_dirs, extra_compile_args, extra_link_args
        # will be populated/overridden correctly by the CudaBuildExt class
        language='c++'
    ),
]

# --- Setup Call ---
setup(
    name='cuSTF',
    version='0.1.0',
    author='Your Name',
    author_email='your.email@example.com',
    description='CUDA-accelerated STARFM implementation',
    long_description='Python bindings for a C++/CUDA STARFM implementation using pybind11.',
    packages=['cuSTF', 'cuSTF.models'],
    package_dir={'': 'src'},
    package_data={'cuSTF': ['py.typed']},
    ext_modules=ext_modules,
    cmdclass={'build_ext': CudaBuildExt},
    zip_safe=False,
    python_requires='>=3.7',
    install_requires=[
        'numpy>=1.18',
        'pybind11>=2.6',
    ],
)
