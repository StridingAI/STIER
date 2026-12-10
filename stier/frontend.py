"""SAM 3 proposals, Qwen wearer-hand selection and EfficientTAM propagation."""

from contextlib import contextmanager
import gc
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .frames import shared_predictor_with_bounded_frames
from .local_review import SIDES, Stereo, apply_window, plan, read_window
from .qwen_input import infer_upright, upright_turns
from .stereo_inference import plan_review, review_tracks


DETECTION_INTERVAL_NS = 250_000_000
CAMERAS = {"primary": "camera2", "secondary": "camera3"}


def prepare_samples(sequence_dir, manifest, folder, view):
    camera = CAMERAS[view]
    turns = upright_turns(manifest["camera"][view])
    folder.mkdir()
    samples = []
    for position, frame in enumerate(manifest["frames"]):
        source = frame["camera_frames"][camera]
        frame_path = (sequence_dir / source["rgb_frame"]).resolve(strict=True)
        linked_frame = folder / f"{position:08d}.jpg"
        linked_frame.symlink_to(frame_path)
        timestamp = source["timestamp_ns"]
        if type(timestamp) is not int or (samples and timestamp <= samples[-1]["source_timestamp_ns"]):
            raise ValueError(f"{camera} image timestamps must be strictly increasing")
        source_id = source["source_frame_id"]
        if type(source_id) not in (int, str) or source_id == "":
            raise ValueError(f"Missing source frame identity for {camera} at position {position}")
        samples.append({
            "episode": manifest["episode_id"],
            "episode_frame_index": frame["episode_frame_index"],
            "camera": camera,
            "qwen_turns": turns,
            "source_frame_id": str(source_id),
            "source_timestamp_ns": timestamp,
            "image_path": str(linked_frame),
            "native_frame_id": source_id,
            "native_frame_path": str(frame_path),
            "proposal_file": f"{view}-{position:08d}.npz",
        })
    if not samples:
        raise ValueError("Stereo input has no frames")
    return samples


def anchor_requests(samples):
    previous = None
    for sample in samples:
        timestamp = sample["source_timestamp_ns"]
        if previous is None or timestamp - previous >= DETECTION_INTERVAL_NS:
            yield {key: sample[key] for key in ("image_path", "proposal_file")}
            previous = timestamp


def build_tam(checkpoint):
    from efficient_track_anything import build_efficienttam

    tam = build_efficienttam.build_efficienttam_video_predictor(
        "configs/efficienttam/efficienttam_s.yaml", checkpoint, device="cuda:0",
        apply_postprocessing=False, vos_optimized=False,
        hydra_overrides_extra=["++model.compile_image_encoder=false"],
    )
    tam.max_cond_frames_in_attn = 2
    tam.add_all_frames_to_correct_as_cond = True
    return tam


def sam_candidates(np, proposal_dir, sample, image_size):
    with np.load(proposal_dir / sample["proposal_file"], allow_pickle=False) as proposal:
        masks = proposal["masks"]
        boxes = proposal["boxes"]
    height, width = image_size
    candidates = []
    for index, (mask, box) in enumerate(zip(masks, boxes, strict=True)):
        x1, y1, x2, y2 = (float(value) for value in box)
        bbox = [max(0., x1), max(0., y1), min(float(width), x2), min(float(height), y2)]
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            raise ValueError(f"SAM 3 proposal lies outside source frame {sample['native_frame_id']}")
        candidates.append({"id": f"H{index + 1}", "box_xyxy": bbox, "mask": mask})
    return candidates


def track_record(sample, accepted):
    camera = sample["camera"]
    timestamp = sample["source_timestamp_ns"]
    source_id = sample["native_frame_id"]
    hands = {"left": None, "right": None}
    for side, value in accepted.items():
        ys, xs = value["mask"].nonzero()
        native_id = value["native_id"]
        observed = value["last_observed_timestamp_ns"]
        if observed > timestamp:
            raise ValueError(f"EfficientTAM track on {camera} uses a future observation")
        hands[side] = {
            "bbox_xyxy": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
            "physical_track_id": f"selected:{camera}:{native_id}",
            "owner_epoch_id": f"{camera}:{side}:{native_id}",
            "candidate_id": f"{camera}:{source_id}:{native_id}",
            "last_observed_timestamp_ns": observed,
        }
    return {
        "episode_frame_index": sample["episode_frame_index"],
        "source_frame_id": source_id,
        "timestamp_ns": timestamp,
        "frame_path": sample["native_frame_path"],
        "hands": hands,
    }


def load_qwen(runtime):
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(runtime["qwen_model"], local_files_only=True)
    processor.image_processor.size["longest_edge"] = 262144
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        runtime["qwen_model"], dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", local_files_only=True,
    )
    qwen = PeftModel.from_pretrained(base, runtime["qwen_adapter"], is_trainable=False).eval()
    return qwen, processor


@contextmanager
def frontend_models(runtime):
    import numpy as np
    import torch

    from .selection import infer_joint, parse_selection
    from .tam_frames import SharedFramePredictor
    from .track import decode_target, track_selected_sequence

    torch.manual_seed(20261109)
    tam = build_tam(runtime["tam_checkpoint"])
    qwen, processor = load_qwen(runtime)

    def review(sample, candidates):
        return infer_upright(infer_joint, qwen, processor, sample, candidates, sample["qwen_turns"])

    def shared(folder):
        return shared_predictor_with_bounded_frames(tam, folder, SharedFramePredictor)

    def detect(proposals, sample, image_size):
        return sam_candidates(np, proposals, sample, image_size)

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        yield shared, track_selected_sequence, decode_target, review, parse_selection, detect


def track(runtime, samples_per_view, frame_root, proposal_dir, diagnostics):
    from PIL import Image

    outputs = {}
    with frontend_models(runtime) as (shared_frames, track_sequence, _, review, _, detect):
        for view, samples in samples_per_view.items():
            with Image.open(samples[0]["image_path"]) as image:
                image_size = (image.height, image.width)

            def detect_anchor(sample):
                return detect(proposal_dir, sample, image_size)

            frames = frame_root / view
            reviews = 0
            valid_reviews = 0
            records = []
            diagnostics[view] = []
            with shared_frames(frames) as (shared, loader):
                with shared.image_feature_scope():
                    tracked = track_sequence(shared, frames, samples, detect_anchor, review, image_size=image_size)
                    for sample, accepted, event in tracked:
                        record = track_record(sample, accepted)
                        records.append(record)
                        diagnostics[view].append({
                            side: (int(accepted[side]["mask"].sum()) if side in accepted else 0,
                                   event["gaps"].get(side))
                            for side in SIDES
                        })
                        reviews += event["raw_review_output"] is not None
                        valid_reviews += event["review_valid"] is True
            if len(records) != len(samples):
                raise ValueError(f"EfficientTAM tracking skipped source frames for {view}")
            stats = {
                "frames": len(records),
                "qwen_reviews": reviews,
                "qwen_valid_reviews": valid_reviews,
                "peak_decoded_or_prefetched_frames": loader.peak,
            }
            outputs[view] = {"camera": samples[0]["camera"], "qwen_turns": samples[0]["qwen_turns"],
                             "records": records, "stats": stats}
            print(f"Qwen / EfficientTAM {view}: {json.dumps(stats)}", flush=True)
    return outputs


def run_sam(runtime, requests_path, proposal_dir, requests):
    requests_path.write_text(json.dumps(requests), encoding="utf-8")
    subprocess.run([
        runtime.get("sam_python", sys.executable), "-m", "stier.sam",
        str(requests_path), str(proposal_dir), runtime["sam_checkpoint"],
    ], check=True, cwd=Path(__file__).resolve().parent.parent)


def recover_tracks(runtime, samples, scratch, proposal_dir, tracks, stereo, diagnostics):
    windows = plan(tracks, diagnostics, stereo)
    receipt = {"status": "completed", "additional_sam_anchors": 0, "windows": []}
    if not windows:
        return receipt
    requests = []
    for view, rows in samples.items():
        for index in sorted({index for window in windows for index in window.anchors}):
            sample = rows[index]
            if not (proposal_dir / sample["proposal_file"]).is_file():
                requests.append({key: sample[key] for key in ("image_path", "proposal_file")})
    if requests:
        import torch

        gc.collect()
        torch.cuda.empty_cache()
        run_sam(runtime, scratch / "review-anchors.json", proposal_dir, requests)
    receipt["additional_sam_anchors"] = len(requests)
    with frontend_models(runtime) as (shared, _, decode, review, parse, detect):
        for window in windows:
            matched, reviewed, anchor_receipts = read_window(
                window, samples, scratch / f"review-{window.start}", proposal_dir,
                (shared, decode, review, parse), detect,
            )
            changes = apply_window(window, tracks, stereo, matched, reviewed)
            receipt["windows"].append({
                "trigger_episode_frame_index": samples["primary"][window.event]["episode_frame_index"],
                "trigger_reasons": window.risks,
                "anchors": anchor_receipts,
                "changes": changes,
            })
    return receipt


def reassociate(runtime, tracks, stereo):
    groups, anchors = plan_review(tracks, stereo)
    if not groups:
        return {}

    import torch

    torch.manual_seed(20261109)
    model, processor = load_qwen(runtime)
    _, changes = review_tracks(model, processor, tracks, groups, anchors)
    return changes


def run(sequence_dir: Path, output: Path, runtime: dict) -> None:
    if "tam_root" in runtime:
        sys.path.insert(0, str(Path(runtime["tam_root"]).resolve(strict=True)))
    sequence_dir = sequence_dir.resolve()
    manifest = json.loads((sequence_dir / "stereo.json").read_text(encoding="utf-8"))
    stereo = Stereo(manifest["camera"])
    diagnostics = {}
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".frontend-", dir=output) as temporary:
        scratch = Path(temporary)
        samples = {
            view: prepare_samples(sequence_dir, manifest, scratch / view, view)
            for view in CAMERAS
        }
        proposal_dir = scratch / "proposals"
        proposal_dir.mkdir()
        requests = [request for rows in samples.values() for request in anchor_requests(rows)]
        run_sam(runtime, scratch / "anchors.json", proposal_dir, requests)
        anchors = {view: sum(1 for _ in anchor_requests(rows)) for view, rows in samples.items()}
        print(f"SAM 3 anchors: {json.dumps(anchors)}", flush=True)
        tracks = track(runtime, samples, scratch, proposal_dir, diagnostics)
        for view, rows in samples.items():
            camera = manifest["camera"][view]
            rows[0]["image_size"] = camera["height"], camera["width"]
        local = recover_tracks(runtime, samples, scratch, proposal_dir, tracks, stereo, diagnostics)
        changes = reassociate(runtime, tracks, stereo)
        for view, result in tracks.items():
            records = result["records"]
            positive = {side: sum(row["hands"][side] is not None for row in records) for side in SIDES}
            result["stats"].update(positive_frames=positive,
                                   missing_frames={side: len(records) - n for side, n in positive.items()})
            staged = scratch / f"{view}.json"
            staged.write_text(json.dumps(result) + "\n", encoding="utf-8")
            staged.replace(output / staged.name)
        receipt = {
            "sam_anchors": anchors,
            "local_review_windows": len(local["windows"]),
            "additional_sam_anchors": local["additional_sam_anchors"],
            "reassociated_frames": changes,
            "views": {view: result["stats"] for view, result in tracks.items()},
        }
        staged = scratch / "frontend.json"
        staged.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        staged.replace(output / staged.name)
