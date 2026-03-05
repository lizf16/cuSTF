# cuSTFold/models/__init__.py
# Import the registry functions/classes to make them easily accessible
from .registry import (
    register_algorithm,
    find_and_register_implementations,
    get_implementation_class,
    create_model_instance,
    get_available_algorithms,
    get_available_versions
)
# Import the base class if needed externally (usually not)
# from .base_model import BaseModelImplementation

# Optionally, pre-register implementations when models package is imported
# find_and_register_implementations()

__all__ = [
    "register_algorithm",
    "find_and_register_implementations",
    "get_implementation_class",
    "create_model_instance",
    "get_available_algorithms",
    "get_available_versions",
    # "BaseModelImplementation", # Usually not needed externally
]