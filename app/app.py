import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.predict import predict  # noqa: E402

LOW_CONFIDENCE = 0.40   # below this we tell the user we're not sure


def to_array(value):
    """Gradio gives the sketchpad as a dict with a 'composite' image, and an upload as a plain array."""
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("composite")
    return None if value is None else np.asarray(value)


def classify(drawing, photo):
    img = to_array(drawing)
    if img is None or (img.ndim == 3 and img.shape[2] == 4 and img[:, :, 3].max() == 0):
        img = to_array(photo)  # nothing drawn: use the uploaded photo instead
    if img is None:
        return {}, "Draw a letter or upload a photo first."

    top = predict(img, top_k=3)
    scores = {f"{t['letter']}  ({t['romanization']})": t["confidence"] for t in top}
    best = top[0]
    if best["confidence"] < LOW_CONFIDENCE:
        msg = f"Not sure. Best guess **{best['letter']}** ({best['romanization']}) at {best['confidence']:.0%}. Try drawing it bigger and clearer."
    else:
        msg = f"# {best['letter']}\n**{best['romanization']}**, {best['confidence']:.0%} confident"
    return scores, msg
