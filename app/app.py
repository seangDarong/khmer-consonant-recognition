import numpy as np


def to_array(value):
    """Gradio gives the sketchpad as a dict with a 'composite' image, and an upload as a plain array."""
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("composite")
    return None if value is None else np.asarray(value)
