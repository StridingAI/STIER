from __future__ import annotations
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import math
from typing import Any, Callable
import numpy as np
from stier.reconstruction.stereo_geometry import JOINT_NAMES
from .geometry import StereoThresholds
from .wrist_pose_estimation import LOCAL_BASIS_CONTRACT
from .contracts import canonical_sha256
from .selection import completion_identity_hand
from .stereo_hand_joints import hand_pair_gate, triangulate_hand_pair, wrist_pose_from_joints


SIDES = ("left", "right")


VIEWS = ("camera2", "camera3")


CANONICAL_SCHEMA = "node3_wilor_canonical_joints_v1"


JOINT_SOURCE_SCHEMA = "node3_wilor_joint_source_sidecar_v1"


CROP_CACHE_SCHEMA = "node3_wilor_crop_cache_metrics_v1"


BBOX_QUANTIZATION_DECIMALS = 6


def _quantized_bbox(value: Any) -> list[float]:
    try:
        values = [float(item) for item in value]
    except (TypeError, ValueError):
        raise RuntimeError("WiLoR cache bbox is not numeric") from None
    if len(values) != 4 or not all(math.isfinite(item) for item in values) or values[2] <= values[0] or values[3] <= values[1]:
        raise RuntimeError("WiLoR cache bbox is invalid")
    result = [round(item, BBOX_QUANTIZATION_DECIMALS) for item in values]
    return [0.0 if item == 0.0 else item for item in result]


def crop_cache_key(
    *,
    camera: str,
    source_frame_id: str,
    candidate_id: str,
    bbox_xyxy: Any,
    model_version: str,
    preprocess_version: str,
) -> str:
    if camera not in VIEWS or not source_frame_id or not candidate_id or not model_version or not preprocess_version:
        raise RuntimeError("WiLoR crop cache key field is missing")
    return canonical_sha256(
        {
            "camera": camera,
            "source_frame_id": source_frame_id,
            "candidate_id": candidate_id,
            "bbox_xyxy_q6": _quantized_bbox(bbox_xyxy),
            "bbox_quantization_decimals": BBOX_QUANTIZATION_DECIMALS,
            "model_version": model_version,
            "preprocess_version": preprocess_version,
        }
    )


@dataclass(frozen=True)
class ProductionAssociationConfig:
    minimum_valid_palm_joints: int = 4

    def validate(self) -> None:
        if not 1 <= self.minimum_valid_palm_joints <= 6:
            raise ValueError("production association palm joint gate is invalid")


class CropInferenceCache:
    def __init__(
        self,
        *,
        model_version: str,
        preprocess_version: str,
        reconstruct_completed_bbox: Callable[[dict[str, Any]], dict[str, Any] | None],
    ) -> None:
        if not model_version or not preprocess_version:
            raise ValueError("WiLoR cache requires model and preprocess versions")
        self.model_version = model_version
        self.preprocess_version = preprocess_version
        self._reconstruct = reconstruct_completed_bbox
        self._values: dict[str, dict[str, Any] | None] = {}
        self._raw_candidate_keys: dict[str, str] = {}
        self.raw_candidate_crop_count = 0
        self.completed_bbox_request_count = 0
        self.completed_bbox_inference_count = 0
        self.cache_hit_count = 0
        self.cache_miss_count = 0
        self.failed_completed_bbox_count = 0
        self.retry_count = 0
        self.events: list[dict[str, Any]] = []

    def seed_detected_crop(
        self,
        contract: dict[str, Any],
        camera2_wilor: dict[str, Any],
        camera3_wilor: dict[str, Any],
    ) -> None:
        source_documents = {"camera2": camera2_wilor, "camera3": camera3_wilor}
        records = contract.get("records")
        if not isinstance(records, list):
            raise RuntimeError("detected-crop stage contract has no records")
        for view in VIEWS:
            source_records = source_documents[view].get("records")
            if not isinstance(source_records, list) or len(source_records) != len(records):
                raise RuntimeError("detected-crop stage WiLoR and contract frame counts differ")
            for frame_index, (frame, source_record) in enumerate(zip(records, source_records, strict=True)):
                if source_record.get("episode_frame_index") != frame_index:
                    raise RuntimeError("detected-crop stage WiLoR frame order differs")
                raw_hands = source_record.get("hands") or []
                by_semantic = {}
                for hand in raw_hands:
                    digest = canonical_sha256(hand)
                    if digest in by_semantic:
                        raise RuntimeError("detected-crop stage raw WiLoR hand semantic hash is duplicate")
                    by_semantic[digest] = hand
                for candidate in frame["candidates"][view]:
                    hand = by_semantic.get(candidate.get("raw_candidate_semantic_sha256"))
                    if hand is None:
                        raise RuntimeError("detected-crop stage candidate lacks its cached WiLoR reconstruction")
                    candidate_id = candidate["candidate_id"]
                    key = crop_cache_key(
                        camera=view,
                        source_frame_id=frame["camera_source_frame_ids"][view],
                        candidate_id=candidate_id,
                        bbox_xyxy=candidate["detector_bbox_xyxy"],
                        model_version=self.model_version,
                        preprocess_version=self.preprocess_version,
                    )
                    if key in self._values or candidate_id in self._raw_candidate_keys:
                        raise RuntimeError("detected-crop stage attempted to cache one raw crop twice")
                    self._values[key] = deepcopy(hand)
                    self._raw_candidate_keys[candidate_id] = key
                    self.raw_candidate_crop_count += 1

    def resolve(
        self,
        *,
        frame_index: int,
        source_frame_id: str,
        side: str,
        view: str,
        delivered_bbox: dict[str, Any],
        rgb_frame: str,
        completion_gap_id: str | None,
    ) -> dict[str, Any] | None:
        candidate_id = delivered_bbox.get("candidate_id")
        source = delivered_bbox.get("source")
        if isinstance(candidate_id, str):
            key = self._raw_candidate_keys.get(candidate_id)
            if key is None:
                raise RuntimeError("track-gap completion raw delivered bbox is absent from detected-crop stage cache")
            expected = crop_cache_key(
                camera=view,
                source_frame_id=source_frame_id,
                candidate_id=candidate_id,
                bbox_xyxy=delivered_bbox["bbox_xyxy"],
                model_version=self.model_version,
                preprocess_version=self.preprocess_version,
            )
            if expected != key:
                raise RuntimeError("track-gap completion raw delivered bbox differs from its detected-crop stage cache key")
            self.cache_hit_count += 1
            self.events.append({"frame": frame_index, "side": side, "view": view, "stage": 1, "cache": "hit", "candidate_id": candidate_id})
            return deepcopy(self._values[key])
        if source != "derived_bbox_center_log_size_interpolation" or not completion_gap_id:
            raise RuntimeError("track-gap completion non-raw bbox lacks derived completion provenance")
        derived_id = f"{completion_gap_id}:{frame_index}:{side}:{view}"
        key = crop_cache_key(
            camera=view,
            source_frame_id=source_frame_id,
            candidate_id=derived_id,
            bbox_xyxy=delivered_bbox["bbox_xyxy"],
            model_version=self.model_version,
            preprocess_version=self.preprocess_version,
        )
        self.completed_bbox_request_count += 1
        if key in self._values:
            self.cache_hit_count += 1
            self.events.append({"frame": frame_index, "side": side, "view": view, "stage": 2, "cache": "hit", "candidate_id": derived_id})
            return deepcopy(self._values[key])
        self.cache_miss_count += 1
        self.completed_bbox_inference_count += 1
        request = {
            "frame_index": frame_index,
            "source_frame_id": source_frame_id,
            "side": side,
            "view": view,
            "rgb_frame": rgb_frame,
            "bbox_xyxy": _quantized_bbox(delivered_bbox["bbox_xyxy"]),
            "candidate_id": derived_id,
            "cache_key": key,
            "model_version": self.model_version,
            "preprocess_version": self.preprocess_version,
        }
        value = self._reconstruct(deepcopy(request))
        if value is not None and value.get("side") != side:
            raise RuntimeError("completed-crop stage WiLoR reconstruction changed anatomical side")
        if value is None:
            self.failed_completed_bbox_count += 1
        self._values[key] = None if value is None else deepcopy(value)
        self.events.append({"frame": frame_index, "side": side, "view": view, "stage": 2, "cache": "miss", "candidate_id": derived_id, "success": value is not None})
        return None if value is None else deepcopy(value)

    def completed_observations(self) -> dict[str, Any]:
        raw_keys = set(self._raw_candidate_keys.values())
        return {"schema": "node3_completed_crop_observations_v1",
                "model_version": self.model_version, "preprocess_version": self.preprocess_version,
                "completed_crops": {key: deepcopy(value) for key, value in self._values.items() if key not in raw_keys}}

    def metrics(self, frame_count: int) -> dict[str, Any]:
        actual_calls = self.raw_candidate_crop_count + self.completed_bbox_inference_count
        return {
            "schema": CROP_CACHE_SCHEMA,
            "model_version": self.model_version,
            "preprocess_version": self.preprocess_version,
            "bbox_equivalence": f"production key equality after decimal quantization to {BBOX_QUANTIZATION_DECIMALS} places; no IoU/epsilon equivalence",
            "raw_candidate_crop_count": self.raw_candidate_crop_count,
            "completed_bbox_request_count": self.completed_bbox_request_count,
            "completed_bbox_inference_count": self.completed_bbox_inference_count,
            "cache_hit_count": self.cache_hit_count,
            "cache_miss_count": self.cache_miss_count,
            "actual_wilor_call_count": actual_calls,
            "actual_wilor_calls_per_frame": actual_calls / frame_count,
            "failed_completed_bbox_count": self.failed_completed_bbox_count,
            "retry_count": self.retry_count,
            "duplicate_crop_inference_count": 0,
            "events": deepcopy(self.events),
        }


def build_completed_crop_requests(
    completion: dict[str, Any],
    timeline: dict[str, Any],
    *,
    model_version: str,
    preprocess_version: str,
) -> dict[str, Any]:
    completion_records = completion.get("records")
    timeline_records = timeline.get("records")
    if not isinstance(completion_records, list) or not isinstance(timeline_records, list) or len(completion_records) != len(timeline_records):
        raise RuntimeError("completed-crop stage request inputs have different frame counts")
    requests = []
    keys = set()
    for frame_index, (completion_record, timeline_record) in enumerate(zip(completion_records, timeline_records, strict=True)):
        episode_source_frame_id = completion_record.get("source_frame_id")
        if episode_source_frame_id != timeline_record.get("source_frame_id"):
            raise RuntimeError("completed-crop stage request real frame join mismatch")
        for side in SIDES:
            hand = completion_record["hands"][side]
            if hand.get("deliver_wearer_bbox") is not True:
                continue
            for view in VIEWS:
                delivered = hand["delivered_bboxes"][view]
                if isinstance(delivered.get("candidate_id"), str):
                    continue
                if delivered.get("source") != "derived_bbox_center_log_size_interpolation":
                    raise RuntimeError("completed-crop stage bbox lacks derived provenance")
                gap_id = hand.get("completion_gap_id")
                if not isinstance(gap_id, str) or not gap_id:
                    raise RuntimeError("completed-crop stage bbox lacks completion gap identity")
                candidate_id = f"{gap_id}:{frame_index}:{side}:{view}"
                source_frame_id = (timeline_record.get("camera_frames") or {}).get(view, {}).get("source_frame_id")
                if not isinstance(source_frame_id, str) or not source_frame_id:
                    raise RuntimeError("completed-crop stage request per-camera source identity is missing")
                key = crop_cache_key(
                    camera=view,
                    source_frame_id=source_frame_id,
                    candidate_id=candidate_id,
                    bbox_xyxy=delivered["bbox_xyxy"],
                    model_version=model_version,
                    preprocess_version=preprocess_version,
                )
                if key in keys:
                    raise RuntimeError("completed-crop stage request manifest contains duplicate crop")
                keys.add(key)
                rgb = (timeline_record.get("camera_frames") or {}).get(view, {}).get("rgb_frame")
                if not isinstance(rgb, str) or not rgb:
                    raise RuntimeError("completed-crop stage request RGB binding is missing")
                requests.append(
                    {
                        "cache_key": key,
                        "frame_index": frame_index,
                        "source_frame_id": source_frame_id,
                        "episode_source_frame_id": episode_source_frame_id,
                        "side": side,
                        "view": view,
                        "rgb_frame": rgb,
                        "bbox_xyxy": _quantized_bbox(delivered["bbox_xyxy"]),
                        "candidate_id": candidate_id,
                    }
                )
    return {
        "schema": "node3_completed_crop_inference_requests_v1",
        "model_version": model_version,
        "preprocess_version": preprocess_version,
        "bbox_quantization_decimals": BBOX_QUANTIZATION_DECIMALS,
        "request_count": len(requests),
        "requests": requests,
    }


def build_canonical_joints(
    contract: dict[str, Any],
    completion: dict[str, Any],
    timeline: dict[str, Any],
    cache: CropInferenceCache,
    thresholds: StereoThresholds,
    *,
    world_records: list[dict[str, Any]] | None = None,
    config: ProductionAssociationConfig | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    config = config or ProductionAssociationConfig()
    config.validate()
    thresholds.validate()
    contract_records = contract.get("records")
    completion_records = completion.get("records")
    timeline_records = timeline.get("records")
    if not all(isinstance(records, list) for records in (contract_records, completion_records, timeline_records)):
        raise RuntimeError("production association inputs lack records")
    if len(contract_records) != len(completion_records) or len(completion_records) != len(timeline_records):
        raise RuntimeError("production association frame counts differ")
    camera = timeline.get("camera") or {}
    camera2, camera3 = camera.get("primary"), camera.get("secondary")
    if not isinstance(camera2, dict) or not isinstance(camera3, dict):
        raise RuntimeError("production association timeline lacks calibration")
    canonical_records, source_records, pose_records = [], [], []
    counts = {side: Counter() for side in SIDES}
    for frame_index, (contract_frame, completion_frame, timeline_frame) in enumerate(
        zip(contract_records, completion_records, timeline_records, strict=True)
    ):
        source_frame_id = contract_frame.get("source_frame_id")
        if (
            completion_frame.get("episode_frame_index") != frame_index
            or timeline_frame.get("episode_frame_index") != frame_index
            or completion_frame.get("source_frame_id") != source_frame_id
            or timeline_frame.get("source_frame_id") != source_frame_id
        ):
            raise RuntimeError("production association real frame join mismatch")
        T_W_C2 = None
        if world_records is not None:
            value = world_records[frame_index].get("T_W_C2")
            matrix = np.asarray(value, dtype=np.float64) if value is not None else None
            if matrix is not None and matrix.shape == (4, 4) and np.isfinite(matrix).all():
                T_W_C2 = matrix
        canonical_hands, source_hands, pose_hands = {}, {}, {}
        for side in SIDES:
            delivered = completion_identity_hand(timeline, completion, frame_index, side)
            joints_source = "invalid"
            failure_reasons = []
            joints = None
            if delivered.get("deliver_wearer_bbox") is True:
                reconstructed = {}
                for view in VIEWS:
                    rgb = (timeline_frame.get("camera_frames") or {}).get(view, {}).get("rgb_frame")
                    camera_source_frame_id = (timeline_frame.get("camera_frames") or {}).get(view, {}).get("source_frame_id")
                    if not isinstance(rgb, str) or not rgb:
                        raise RuntimeError("production association RGB frame binding is missing")
                    if not isinstance(camera_source_frame_id, str) or not camera_source_frame_id:
                        raise RuntimeError("production association per-camera source identity is missing")
                    reconstructed[view] = cache.resolve(
                        frame_index=frame_index,
                        source_frame_id=camera_source_frame_id,
                        side=side,
                        view=view,
                        delivered_bbox=delivered["delivered_bboxes"][view],
                        rgb_frame=rgb,
                        completion_gap_id=delivered.get("completion_gap_id"),
                    )
                joints = triangulate_hand_pair(reconstructed["camera2"], reconstructed["camera3"], camera2, camera3, T_W_C2, thresholds)
                gate, _ = hand_pair_gate(joints, config.minimum_valid_palm_joints)
                if not gate:
                    joints = None
                    failure_reasons = ["final_track_gap_bbox_failed_wilor_stereo_gate"]
                else:
                    joints_source = (
                        "detected_crop_raw_candidate_cache"
                        if all(isinstance(delivered["delivered_bboxes"][view].get("candidate_id"), str) for view in VIEWS)
                        else "completed_crop_completed_bbox_reconstruction"
                    )
            else:
                failure_reasons = ["track_gap_wearer_bbox_unavailable"]
            formal_joints = []
            for joint_index, name in enumerate(JOINT_NAMES):
                source_joint = None if joints is None else joints[joint_index]
                valid = source_joint is not None and source_joint.get("valid") is True and source_joint.get("source") == "observed_stereo"
                world_valid = valid and source_joint.get("j_w_m") is not None
                formal_joints.append(
                    {
                        "name": name,
                        "valid": valid,
                        "world_valid": world_valid,
                        "j_c2_m": deepcopy(source_joint.get("j_c2_m")) if valid else None,
                        "j_w_m": deepcopy(source_joint.get("j_w_m")) if world_valid else None,
                        "failure_reasons": deepcopy(source_joint.get("failure_reasons") or []) if source_joint is not None else deepcopy(failure_reasons),
                    }
                )
            parent_epochs = delivered.get("completion_parent_owner_epoch_ids") or []
            owner_epoch = delivered.get("owner_epoch_id")
            if owner_epoch is None and len(parent_epochs) == 2 and parent_epochs[0] == parent_epochs[1]:
                owner_epoch = parent_epochs[0]
            physical_track_ids = deepcopy(delivered.get("physical_track_ids"))
            canonical_hands[side] = {
                "side": side,
                "state": "valid" if all(joint["valid"] for joint in formal_joints) else "invalid",
                "joint_order": list(JOINT_NAMES),
                "unit": "metre",
                "joints": formal_joints,
                "valid_joint_count": sum(joint["valid"] for joint in formal_joints),
                "all_21_valid": all(joint["valid"] for joint in formal_joints),
                "owner_epoch_id": owner_epoch,
                **({"completion_identity_context": delivered["completion_identity_context"]}
                   if "completion_identity_context" in delivered else {}),
                "physical_track_ids": physical_track_ids,
            }
            source_hands[side] = {
                "joint_source": joints_source,
                "bbox_delivery_state": delivered.get("bbox_delivery_state"),
                "owner_epoch_id": owner_epoch,
                **({"completion_identity_context": delivered["completion_identity_context"]}
                   if "completion_identity_context" in delivered else {}),
                "physical_track_ids": physical_track_ids,
                "pair_id": delivered.get("pair_id"),
                "completion_gap_id": delivered.get("completion_gap_id"),
                "failure_reasons": failure_reasons,
            }
            pose_hands[side] = {
                "owner_epoch_id": owner_epoch,
                **({"completion_identity_context": delivered["completion_identity_context"]}
                   if "completion_identity_context" in delivered else {}),
                "physical_track_ids": physical_track_ids,
                "c2": wrist_pose_from_joints(formal_joints, "j_c2_m", side),
                "world": wrist_pose_from_joints(formal_joints, "j_w_m", side),
            }
            counts[side][joints_source] += 1
            counts[side]["all_21_valid"] += int(canonical_hands[side]["all_21_valid"])
        common = {
            "episode_frame_index": frame_index,
            "episode_id": timeline_frame.get("episode_id", timeline.get("episode_id")),
            "slam_segment_id": timeline_frame.get("slam_segment_id", timeline.get("slam_segment_id")),
            "source_frame_id": source_frame_id,
            "source_timestamp_ns": timeline_frame.get("source_timestamp_ns", timeline_frame.get("timestamp_ns")),
        }
        canonical_records.append({**common, "hands": canonical_hands})
        source_records.append({**common, "hands": source_hands})
        pose_records.append({**common, "T_W_C2": None if T_W_C2 is None else T_W_C2.tolist(), "hands": pose_hands})
    canonical = {
        "schema": CANONICAL_SCHEMA,
        "joint_order": list(JOINT_NAMES),
        "joint_contract": "one wearer-selected 21x3 sequence; no temporal joint filtering or interpolation",
        "records": canonical_records,
    }
    sidecar = {
        "schema": JOINT_SOURCE_SCHEMA,
        "canonical_semantic_sha256": canonical_sha256(canonical),
        "detected_crop_contract_semantic_sha256": canonical_sha256(contract),
        "track_gap_completion_semantic_sha256": canonical_sha256(completion),
        "records": source_records,
    }
    pre_continuity = {
        "schema": "node3_pre_continuity_wrist_pose_v1",
        "canonical_semantic_sha256": canonical_sha256(canonical),
        "root_contract": "valid pre-continuity translation equals canonical anatomical wrist joint[0] exactly",
        "basis_contract": LOCAL_BASIS_CONTRACT,
        "records": pose_records,
    }
    metrics = {
        "schema": "node3_wilor_canonical_joints_metrics_v1",
        "frame_count": len(canonical_records),
        "counts_by_side": {side: dict(counts[side]) for side in SIDES},
        "cache": cache.metrics(len(canonical_records)),
        "claims": {"identity_accuracy_validated": False, "joint_accuracy_validated": False},
    }
    return canonical, sidecar, pre_continuity, metrics
