# cuSTFold/models/registry.py
# Description: Manages registration and instantiation of algorithm implementations.
# 说明: 管理算法实现的注册和实例化。
import importlib
import os
import inspect
from .base_model import BaseModelImplementation
from ..utils.config_parser import get_available_algorithms, get_available_versions, get_algorithm_definition

_ALGORITHM_REGISTRY = {}  # Stores { 'algo_key': { 'version': ImplementationClass } }


def register_algorithm(algo_key, version, implementation_class):
    """Registers an algorithm implementation class."""
    """注册一个算法实现类。"""
    if not issubclass(implementation_class, BaseModelImplementation):
        raise TypeError(f"Class {implementation_class.__name__} must inherit from BaseModelImplementation.")
    if algo_key not in _ALGORITHM_REGISTRY:
        _ALGORITHM_REGISTRY[algo_key] = {}
    if version in _ALGORITHM_REGISTRY[algo_key]:
        print(f"WARNING: Overwriting existing implementation for {algo_key} version {version}.")
    _ALGORITHM_REGISTRY[algo_key][version] = implementation_class
    # print(f"INFO: Registered {algo_key} version {version} -> {implementation_class.__name__}")


def find_and_register_implementations():
    """Automatically finds and registers implementations in the algorithms directory."""
    """自动查找并注册 algorithms 目录中的实现。"""
    if _ALGORITHM_REGISTRY:  # Avoid re-registering if already done
        return

    print("INFO: Searching for algorithm implementations...")
    algorithms_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'algorithms'))
    available_algos = get_available_algorithms()  # Get keys from YAML definitions

    for algo_key in available_algos:
        algo_dir = os.path.join(algorithms_root, algo_key)
        if not os.path.isdir(algo_dir):
            # print(f"DEBUG: No directory found for algorithm '{algo_key}' at {algo_dir}")
            continue

        # print(f"DEBUG: Checking directory {algo_dir}")
        for filename in os.listdir(algo_dir):
            if filename.endswith('.py') and filename != '__init__.py':
                module_name = filename[:-3]  # e.g., starfm_cuda_v1
                module_path = f"cuSTF.algorithms.{algo_key}.{module_name}"
                # print(f"DEBUG: Attempting to import {module_path}")
                try:
                    module = importlib.import_module(module_path)
                    # Find classes inheriting from BaseModelImplementation within the module
                    for name, obj in inspect.getmembers(module):
                        if inspect.isclass(obj) and issubclass(obj,
                                                               BaseModelImplementation) and obj is not BaseModelImplementation:
                            # Infer version from module name (e.g., 'cpu', 'cuda_v1')
                            version = module_name.split('_')[-1]  # Simple heuristic
                            if module_name == f"{algo_key}_cpu":
                                version = "cpu"
                            elif "_cuda_" in module_name:
                                version = "_".join(module_name.split('_')[1:])  # e.g., cuda_v1
                            else:
                                version = "unknown"  # Fallback if naming convention differs

                            # Check if this version is listed in the YAML definition
                            defined_versions = get_available_versions(algo_key)
                            if version in defined_versions:
                                register_algorithm(algo_key, version, obj)
                            else:
                                print(
                                    f"WARNING: Found implementation {obj.__name__} for version '{version}' of '{algo_key}', but version not listed in {algo_key}.yaml. Skipping registration.")

                except ImportError as e:
                    print(f"ERROR: Failed to import module {module_path}: {e}")
                except Exception as e:
                    print(f"ERROR: Unexpected error processing {module_path}: {e}")

    if not _ALGORITHM_REGISTRY:
        print("WARNING: No algorithm implementations were successfully registered.")


def get_implementation_class(algo_key, version):
    """Gets the implementation class for a given algorithm and version."""
    """获取给定算法和版本的实现类。"""
    if not _ALGORITHM_REGISTRY:
        find_and_register_implementations()  # Ensure registry is populated

    if algo_key not in _ALGORITHM_REGISTRY:
        raise ValueError(f"Algorithm '{algo_key}' is not registered or defined.")
    if version not in _ALGORITHM_REGISTRY[algo_key]:
        available = list(_ALGORITHM_REGISTRY[algo_key].keys())
        raise ValueError(f"Version '{version}' not found for algorithm '{algo_key}'. Available: {available}")
    return _ALGORITHM_REGISTRY[algo_key][version]


def create_model_instance(algo_key, version, params, verbose=True):
    """Creates an instance of the specified algorithm implementation."""
    """创建指定算法实现的实例。"""
    ImplementationClass = get_implementation_class(algo_key, version)
    # Validate params against YAML definition here (optional but recommended)
    # ...
    try:
        instance = ImplementationClass(params=params, verbose=verbose)
        return instance
    except Exception as e:
        print(f"ERROR: Failed to instantiate {ImplementationClass.__name__} for {algo_key} v{version}")
        raise e


# Automatically register implementations when the registry module is imported
find_and_register_implementations()
