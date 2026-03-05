# setup.py
from setuptools import setup, find_packages
import os

# Function to read the requirements.txt file
def parse_requirements(filename):
    """Load requirements from a pip requirements file."""
    lineiter = (line.strip() for line in open(filename))
    return [line for line in lineiter if line and not line.startswith("#")]

# Function to read the README file for long description
def read_readme(filename="README.md"):
    """Read the README file."""
    try:
        with open(os.path.join(os.path.dirname(__file__), filename), encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return "High-performance Spatiotemporal Fusion Toolkit with CUDA acceleration." # Fallback

# --- Package Configuration ---
setup(
    name='cuSTFold-fusion', # Replace 'cuSTFold-fusion' with your chosen PyPI name
    version='0.1.0', # Initial version
    author='Zefeng Li / NODA', # Replace with your name/org
    author_email='234813374@qq.com', # Replace with your email
    description='High-performance Spatiotemporal Fusion Toolkit (STARFM, ESTARFM, FitFC, etc.) accelerated with Numba CUDA.',
    long_description=read_readme(),
    long_description_content_type='text/markdown',
    url='https://github.com/lizf16/cuSTF', # Replace with your GitHub repo URL
    license='MIT', # Or Apache 2.0, etc. Choose a license
    packages=find_packages(exclude=["examples*", "scripts*", "tests*"]), # Find packages automatically
    include_package_data=True, # Include non-code files specified in MANIFEST.in (like YAML, icons)
    install_requires=parse_requirements('requirements.txt'), # Read dependencies
    python_requires='>=3.8', # Specify minimum Python version
    entry_points={
        'console_scripts': [
            'cuSTF_cli=examples.run_fusion_cli:main_cli', # Make CLI runnable directly
        ],
        'gui_scripts': [
             'cuSTF_gui=examples.run_fusion_gui:main', # Make GUI runnable directly (less common)
        ]
    },
    classifiers=[ # PyPI classifiers: https://pypi.org/classifiers/
        'Development Status :: 3 - Alpha', # Initial development stage
        'Intended Audience :: Science/Research',
        'Intended Audience :: Developers',
        'License :: OSI Approved :: MIT License', # Match your chosen license
        'Operating System :: OS Independent', # Should work on Win, Linux, macOS if CUDA/deps are set up
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Topic :: Scientific/Engineering :: GIS',
        'Topic :: Scientific/Engineering :: Image Processing',
        'Topic :: Software Development :: Libraries :: Python Modules',
    ],
    keywords='spatiotemporal fusion, remote sensing, cuda, numba, starfm, estarfm, fitfc, fsdaf, image fusion, gpu',
)