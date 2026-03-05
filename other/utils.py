# utils.py
import time
import numba.cuda

class Timer:
    """Simple timer class using 'with' statement."""
    def __init__(self, name="Operation", indent=0):
        self.name = name
        self.indent = "\t" * indent # Indentation for nested timers

    def __enter__(self):
        self.start_time = time.perf_counter() # More precise than time.time()
        print(f"{self.indent}Starting {self.name}...")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed_time = time.perf_counter() - self.start_time
        print(f"{self.indent}{self.name} finished in {elapsed_time:.4f} seconds.")
        # Optional: return False to propagate exceptions if needed
        # return False

# Example Usage:
# with Timer("Outer Task", indent=0):
#     time.sleep(0.1)
#     with Timer("Inner Task 1", indent=1):
#         time.sleep(0.2)
#     with Timer("Inner Task 2", indent=1):
#         time.sleep(0.1)