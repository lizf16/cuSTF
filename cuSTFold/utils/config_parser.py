# cuSTFold/utils/config_parser.py
# Description: Handles loading and basic validation of algorithm YAML definitions.
# 说明: 处理算法 YAML 定义的加载和基本验证。
import yaml
import os
import glob
from collections import OrderedDict

# Store loaded definitions to avoid redundant loading
_ALGORITHM_DEFINITIONS = None
_DEFINITIONS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'algorithms', 'definitions'))


def load_algorithm_definitions():
    """Loads all algorithm YAML definitions from the definitions directory."""
    """从定义目录加载所有算法 YAML 定义。"""
    global _ALGORITHM_DEFINITIONS
    if _ALGORITHM_DEFINITIONS is not None:
        return _ALGORITHM_DEFINITIONS

    definitions = OrderedDict() # Keep order for GUI/CLI listings
    try:
        yaml_files = glob.glob(os.path.join(_DEFINITIONS_DIR, '*.yaml'))
        yaml_files.sort() # Ensure consistent order
        if not yaml_files:
            print(f"WARNING: No algorithm definitions (*.yaml) found in {_DEFINITIONS_DIR}")
            _ALGORITHM_DEFINITIONS = definitions
            return definitions

        for yaml_path in yaml_files:
            algo_key = os.path.splitext(os.path.basename(yaml_path))[0]
            try:
                with open(yaml_path, 'r', encoding='utf-8') as f:
                    data = yaml.safe_load(f)
                    # Basic validation (can be expanded)
                    if not data or 'display_name' not in data or 'versions' not in data:
                        print(f"WARNING: Skipping invalid definition file {yaml_path}. Missing required keys.")
                        continue
                    definitions[algo_key] = data
                    print(f"INFO: Loaded definition for algorithm '{algo_key}'")
            except yaml.YAMLError as e:
                print(f"ERROR: Failed to parse YAML file {yaml_path}: {e}")
            except Exception as e:
                print(f"ERROR: Failed to load definition file {yaml_path}: {e}")

    except Exception as e:
        print(f"ERROR: Failed to access definitions directory {_DEFINITIONS_DIR}: {e}")

    _ALGORITHM_DEFINITIONS = definitions
    return definitions


def get_algorithm_definition(algo_key):
    """Returns the definition for a specific algorithm key."""
    """返回特定算法键的定义。"""
    definitions = load_algorithm_definitions()
    return definitions.get(algo_key)


def get_available_algorithms():
    """Returns a list of available algorithm keys."""
    """返回可用算法键的列表。"""
    definitions = load_algorithm_definitions()
    return list(definitions.keys())


def get_display_name(algo_key):
    """Gets the display name for an algorithm."""
    """获取算法的显示名称。"""
    defn = get_algorithm_definition(algo_key)
    return defn.get('display_name', algo_key) if defn else algo_key


def get_available_versions(algo_key):
    """Gets the available implementation versions for an algorithm."""
    """获取算法可用的实现版本。"""
    defn = get_algorithm_definition(algo_key)
    return defn.get('versions', []) if defn else []