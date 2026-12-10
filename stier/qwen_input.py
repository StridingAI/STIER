"""Apply the calibrated raster orientation to Qwen's image and boxes."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .sam import file_sha256


def upright_turns(calibration):
    rotation = calibration.get("R_camera_from_native")
    if rotation is None:
        return 0
    # Only a quarter-turn about the optical axis describes raster orientation.
    for turns, (cosine, sine) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1))):
        raster_rotation = ((cosine, -sine, 0), (sine, cosine, 0), (0, 0, 1))
        if np.allclose(rotation, raster_rotation, rtol=0, atol=1e-6):
            return turns
    return 0


@contextmanager
def upright_image(path, candidates, turns):
    if not turns:
        yield path, candidates
        return

    transposes = (Image.Transpose.ROTATE_270, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_90)
    with Image.open(path) as source:
        width, height = source.size
        image = source.transpose(transposes[turns - 1])
    boxes = [candidate["box_xyxy"] for candidate in candidates]
    for _ in range(turns):
        boxes = [[height - y2, x1, height - y1, x2] for x1, y1, x2, y2 in boxes]
        width, height = height, width
    rotated = [{**candidate, "box_xyxy": box} for candidate, box in zip(candidates, boxes, strict=True)]
    with TemporaryDirectory(prefix="stier-qwen-") as directory:
        image_path = str(Path(directory) / "frame.png")
        image.save(image_path, compress_level=1)
        yield image_path, rotated


def infer_upright(infer_joint, model, processor, sample, candidates, turns):
    source_sha = file_sha256(Path(sample["image_path"]))
    with upright_image(sample["image_path"], candidates, turns) as (path, boxes):
        evidence = {**sample, "image_path": path, "image_sha256": file_sha256(Path(path)) if turns else source_sha}
        result = infer_joint(model, processor, evidence, boxes, mark_crops=True)
    return {**result, "image_sha256": source_sha}
