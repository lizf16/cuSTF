# spatiotemporal_fusion/preprocessing/scaling.py
import numpy as np

def scale_to_01(data, add=1.0, mul=0.5):
    """Scales data assumed to be in [-1, 1] to [0, 1]."""
    # Ensure float calculation
    return (data.astype(np.float32) + float(add)) * float(mul)

def scale_from_01(data, add=1.0, mul=0.5):
    """Scales data from [0, 1] back to original range (inverse of scale_to_01)."""
    # Ensure float calculation
    return (data.astype(np.float32) / float(mul)) - float(add)

# Add other scaling functions if needed
