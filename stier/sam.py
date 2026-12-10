"""Generate SAM 3 hand proposals at the selected image timestamps."""

import argparse
import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run(manifest: Path, output: Path, checkpoint: Path) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    torch.manual_seed(20261109)
    model = build_sam3_image_model(checkpoint_path=str(checkpoint), load_from_HF=False, device="cuda")
    processor = Sam3Processor(model, resolution=1008, confidence_threshold=0.5)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for sample in json.loads(manifest.read_text(encoding="utf-8")):
            with Image.open(sample["image_path"]) as source:
                image = source.convert("RGB")
            state = processor.set_image(image)
            processor.reset_all_prompts(state)
            prediction = processor.set_text_prompt(prompt="hand", state=state)
            boxes = prediction["boxes"].detach().cpu().float().numpy()
            masks = prediction["masks"].detach().cpu().numpy()
            if masks.ndim == 4 and masks.shape[1] == 1:
                masks = masks[:, 0]
            expected = (len(boxes), image.height, image.width)
            if (boxes.shape != (len(boxes), 4) or not np.isfinite(boxes).all()
                    or masks.shape != expected or masks.dtype != np.bool_):
                raise ValueError(f"Invalid SAM 3 proposals for {sample['image_path']}")
            np.savez_compressed(output / sample["proposal_file"], boxes=boxes, masks=masks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    run(args.manifest, args.output, args.checkpoint)
