# cuSTFold/utils/timer.py
import time


class Timer:
    """Simple timer class using 'with' statement."""
    def __init__(self, name="Operation", indent=0, verbose=True):
        self.name = name
        self.indent = "\t" * indent
        self.verbose = verbose
        self.start_time = None

    def __enter__(self):
        if self.verbose:
            print(f"{self.indent}Starting {self.name}...")
        self.start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed_time = time.perf_counter() - self.start_time
        if self.verbose:
            print(f"{self.indent}{self.name} finished in {elapsed_time:.4f} seconds.")
        # Return False to propagate exceptions if they occur
        return False