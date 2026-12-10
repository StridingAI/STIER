"""Single-view joint selection; references never enter model messages."""

import json
import hashlib
from pathlib import Path
import time

from PIL import Image, ImageDraw


PROMPT = (
    "These images are from one head-mounted camera frame. The first image shows "
    "ALL candidates with IDs; subsequent expanded crops follow the listed ID order. "
    "Select at most one camera wearer anatomical LEFT hand and one RIGHT hand, "
    "using wrist/forearm connection and scene context, not image position alone. "
    "Ignore bystanders and false detections. Duplicate boxes may describe the same "
    "physical hand: choose one representative. Use null when no candidate can be "
    "reliably accepted for a side; null does not assert absence of a visible hand. "
    'Return ONLY {"left":"H1","right":null}, using current IDs or null. '
    "Never select the same ID for both sides. Crop order: "
)
SYSTEM = "Return exactly one JSON object with only left and right. No explanation or Markdown."


def parse_selection(text, candidate_ids):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None, False
    if not isinstance(value, dict) or set(value) != {"left", "right"}:
        return None, False
    if any(
        v is not None and (not isinstance(v, str) or v not in candidate_ids)
        for v in value.values()
    ):
        return None, False
    if value["left"] is not None and value["left"] == value["right"]:
        return None, False
    return value, True


def joint_images(row, *, mark_crops=False):
    with Image.open(row["image_path"]) as image:
        source = image.convert("RGB")
    marked = source.copy()
    draw = ImageDraw.Draw(marked)
    crops = []
    w, h = source.size
    for candidate in row["candidates"]:
        x1, y1, x2, y2 = candidate["box_xyxy"]
        if max(-x1, -y1, x2 - w, y2 - h) > 1 or x1 >= x2 or y1 >= y2:
            raise ValueError("Invalid source candidate box")
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        draw.rectangle((x1, y1, x2, y2), outline="red", width=3)
        draw.text(
            (x1, max(0, y1 - 22)),
            candidate["id"],
            fill="white",
            stroke_width=2,
            stroke_fill="black",
            font_size=20,
        )
        dx, dy = (x2 - x1) * 0.75, (y2 - y1) * 0.75
        bounds = (
            max(0, int(x1 - dx)),
            max(0, int(y1 - dy)),
            min(w, int(x2 + dx + 1)),
            min(h, int(y2 + dy + 1)),
        )
        crop = source.crop(bounds)
        original_width, original_height = crop.size
        crop.thumbnail((384, 384))
        if mark_crops:
            sx, sy = crop.width / original_width, crop.height / original_height
            target = (
                (x1 - bounds[0]) * sx,
                (y1 - bounds[1]) * sy,
                min(crop.width - 1, (x2 - bounds[0]) * sx),
                min(crop.height - 1, (y2 - bounds[1]) * sy),
            )
            local = ImageDraw.Draw(crop)
            local.rectangle(target, outline="red", width=1)
            local.text(
                (target[0], max(0, target[1] - 14)),
                candidate["id"],
                fill="white",
                stroke_width=1,
                stroke_fill="black",
                font_size=12,
            )
        crops.append(crop)
    marked.thumbnail((512, 512))
    return [marked, *crops]


def infer_joint(model, processor, sample, candidates, *, mark_crops=False):
    """Review an entire raw SAM package before any candidate enters TAM memory."""
    import torch  # Only called by the quality-gated GPU frontend.

    tick = time.perf_counter()
    if processor.image_processor.size["longest_edge"] != 262144:
        raise ValueError(
            "Joint review requires the frozen 262144 pixel processor budget"
        )
    if (
        hashlib.sha256(Path(sample["image_path"]).read_bytes()).hexdigest()
        != sample["image_sha256"]
    ):
        raise ValueError("Joint review source image hash changed")
    row = {
        "image_path": sample["image_path"],
        "candidates": [{"id": c["id"], "box_xyxy": c["box_xyxy"]} for c in candidates],
    }
    images = joint_images(row, mark_crops=mark_crops)
    prepared = time.perf_counter()
    content = [{"type": "image", "image": image} for image in images]
    content.append(
        {"type": "text", "text": PROMPT + ", ".join(c["id"] for c in row["candidates"])}
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": content},
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)
    if inputs["input_ids"].shape[1] > 8192:
        raise ValueError(
            "Full candidate package exceeds token budget; no truncation allowed"
        )
    torch.cuda.synchronize()
    encoded = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    torch.cuda.synchronize()
    generated = time.perf_counter()
    raw = processor.decode(
        output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )
    return {
        "raw_output": raw,
        "metrics": {
            "crop_target_marking": mark_crops,
            "material_seconds": prepared - tick,
            "preprocess_seconds": encoded - prepared,
            "generate_seconds": generated - encoded,
            "images": len(images),
            "prepared_pixels": sum(im.width * im.height for im in images),
            "input_tokens": inputs["input_ids"].shape[1],
            "visual_tokens": int(
                (inputs["image_grid_thw"].prod(dim=1) // 4).sum().item()
            ),
            "output_tokens": output.shape[1] - inputs["input_ids"].shape[1],
        },
    }
