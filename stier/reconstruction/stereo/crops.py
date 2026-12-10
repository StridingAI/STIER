"""Run WiLoR for tracked and completed hand crops."""

from copy import deepcopy
from pathlib import Path

from .association import CropInferenceCache, build_completed_crop_requests
from .contracts import canonical_sha256
from .fisheye_crop import infer_native_fisheye
from .inference import WilorRuntime


VIEWS = ("camera2", "camera3")
SIDES = ("left", "right")


def prepare_crops(timeline, delivery):
    observations, completed = [], []
    for record, row in zip(timeline["records"], delivery["records"], strict=True):
        views, hands = {}, {}
        for view in VIEWS:
            source = record["camera_frames"][view]
            views[view] = {
                "source": {"source_frame_id": source["source_frame_id"],
                           "source_timestamp_ns": source["timestamp_ns"]},
                "rgb_path": source["rgb_frame"],
                "candidates": [(side, row["cameras"][view][side]) for side in SIDES
                               if row["cameras"][view][side] is not None],
            }
        for side in SIDES:
            rois = {view: row["cameras"][view][side] for view in VIEWS if row["cameras"][view][side] is not None}
            tracks = {view: rois.get(view, {}).get("physical_track_id") for view in VIEWS}
            epochs = [rois[view]["owner_epoch_id"] for view in VIEWS if view in rois]
            hands[side] = {
                "deliver_wearer_bbox": len(rois) == 2,
                "delivered_bboxes": rois,
                "physical_track_ids": tracks,
                "owner_epoch_id": "|".join(epochs) if epochs else None,
                "pair_id": "|".join(tracks.values()) if all(tracks.values()) else None,
                "bbox_delivery_state": "tracked_roi",
                "completion_gap_id": None,
            }
        common = {key: record[key] for key in ("episode_frame_index", "episode_id", "slam_segment_id",
                                               "source_frame_id", "source_timestamp_ns")}
        completed.append(dict(common, hands=hands))
        observations.append(views)
    return observations, {"records": completed}


def reconstruct_crops(timeline, delivery, runtime):
    observations, completion = prepare_crops(timeline, delivery)
    wilor = WilorRuntime(Path(runtime["wilor_root"]), Path(runtime["wilor_checkpoint"]),
                         Path(runtime["wilor_config"]))
    model, preprocess = wilor.model_version, wilor.preprocess_version
    cameras = {view: timeline["camera"][name] for view, name in zip(VIEWS, ("primary", "secondary"))}
    if any(camera["distortion_model"] == "fisheye624" for camera in cameras.values()):
        preprocess += ":native_fisheye624_v1"

    computed = {}

    def infer(view, index, side, bbox, request=None):
        observation = observations[index][view]
        identity = view, index, side, tuple(bbox)
        if identity not in computed:
            if cameras[view]["distortion_model"] == "fisheye624":
                hand = infer_native_fisheye(wilor, observation, bbox, side, cameras[view])
            elif request is not None:
                hand = wilor.infer_completed_crop(request)
            else:
                image, _ = wilor._decode_image(Path(observation["rgb_path"]))
                hand, = wilor._infer_boxes(image, [bbox], [float(side == "right")], [1.0], completed=False)
            computed[identity] = hand
        hand = deepcopy(computed[identity])
        if hand is not None:
            hand.update(score=1.0, detector_score=1.0,
                        detector_bbox_source="track_gap_bbox_completion" if request else "tracked_roi")
        return hand

    predictions = {}
    candidates = {view: [] for view in VIEWS}
    for view in VIEWS:
        rows = []
        for i, views in enumerate(observations):
            frame = views[view]
            hands, bindings = [], []
            for j, (side, roi) in enumerate(frame["candidates"]):
                hand = infer(view, i, side, roi["bbox_xyxy"])
                hand.update(person_id=j, detection_index=j)
                hands.append(hand)
                bindings.append({"candidate_id": roi["candidate_id"], "detector_bbox_xyxy": roi["bbox_xyxy"],
                                 "raw_candidate_semantic_sha256": canonical_sha256(hand)})
            rows.append(dict(episode_frame_index=i, **frame["source"], hands=hands))
            candidates[view].append(bindings)
        predictions[view] = {"records": rows, "model_version": model, "preprocess_version": preprocess}

    requests = build_completed_crop_requests(completion, timeline, model_version=model, preprocess_version=preprocess)
    completed = {
        request["cache_key"]: infer(request["view"], request["frame_index"], request["side"],
                                    request["bbox_xyxy"], request)
        for request in requests["requests"]
    }
    contract = {"records": [{
        "source_frame_id": record["source_frame_id"],
        "candidates": {view: candidates[view][i] for view in VIEWS},
        "camera_source_frame_ids": {view: record["camera_frames"][view]["source_frame_id"] for view in VIEWS},
    } for i, record in enumerate(timeline["records"])]}
    cache = CropInferenceCache(model_version=model, preprocess_version=preprocess,
                               reconstruct_completed_bbox=lambda request: deepcopy(completed[request["cache_key"]]))
    cache.seed_detected_crop(contract, predictions["camera2"], predictions["camera3"])
    metrics = wilor.metrics()
    wilor.release()
    return contract, completion, cache, metrics
