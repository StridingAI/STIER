from __future__ import annotations
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import Any
import numpy as np
from scipy.spatial.transform import Rotation, Slerp


SIDES = ("left", "right")


MANO21_OPENPOSE_MAP = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)


class _DirectWindowItemCache:
    def __init__(self, windows: list[list[Any]]):
        self._remaining = Counter(key for window in windows for key in window)
        self._items: dict[Any, dict[str, Any]] = {}
        self.peak_items = 0

    def get_or_prepare(self, key: Any, prepare: Any) -> tuple[dict[str, Any], bool]:
        item = self._items.get(key)
        hit = item is not None
        if item is None:
            item = prepare()
            self._items[key] = item
        remaining = self._remaining[key] - 1
        if remaining < 0:
            raise RuntimeError("HaWoR preprocessing cache consumed a frame too many times")
        self._remaining[key] = remaining
        if remaining == 0:
            self._items.pop(key, None)
            del self._remaining[key]
        self.peak_items = max(self.peak_items, len(self._items))
        return item, hit

    def clear(self) -> None:
        self._items.clear()
        self._remaining.clear()

    def __len__(self) -> int:
        return len(self._items)


def overlap_windows(frame_indices: list[int], window: int = 16, stride: int = 8) -> list[list[int]]:
    if any(right != left + 1 for left, right in zip(frame_indices, frame_indices[1:])):
        raise ValueError("HaWoR direct input must be contiguous")
    if window != 16 or stride != 8:
        raise ValueError("HaWoR schedule is fixed at 16 frames with stride 8")
    output = []
    for start in range(0, len(frame_indices), stride):
        clip = frame_indices[start : start + window]
        if not clip:
            break
        output.append(clip)
        if clip[-1] == frame_indices[-1]:
            break
    return output


def _slerp_pair(first: np.ndarray, second: np.ndarray, alpha: float) -> np.ndarray:
    rotations = Rotation.from_matrix(np.stack((first, second)))
    return Slerp([0.0, 1.0], rotations)([alpha]).as_matrix()[0]


def blend_window_outputs(windows: list[dict[str, Any]], frame_count: int) -> dict[str, np.ndarray]:
    has_joints = bool(windows) and all("pred_joints" in window for window in windows)
    if any("pred_joints" in window for window in windows) and not has_joints:
        raise ValueError("HaWoR windows must consistently provide joints")
    contributions: list[list[tuple[dict[str, Any], int]]] = [[] for _ in range(frame_count)]
    for window in windows:
        frames = list(window["frames"])
        length = len(frames)
        for name, tail in (
            ("pred_trans", (3,)),
            ("pred_shape", (10,)),
            ("pred_rotmat", (16, 3, 3)),
        ):
            values = np.asarray(window[name])
            if values.shape != (length, *tail) or not np.isfinite(values).all():
                raise ValueError(f"HaWoR window {name} is invalid")
        if has_joints:
            values = np.asarray(window["pred_joints"])
            if values.shape != (length, 21, 3) or not np.isfinite(values).all():
                raise ValueError("HaWoR window pred_joints is invalid")
        for local_index, frame_index in enumerate(frames):
            if not 0 <= frame_index < frame_count:
                raise ValueError("HaWoR window frame is out of range")
            contributions[frame_index].append((window, local_index))
    valid = np.zeros(frame_count, dtype=np.bool_)
    trans = np.full((frame_count, 3), np.nan)
    shape = np.full((frame_count, 10), np.nan)
    rotmat = np.full((frame_count, 16, 3, 3), np.nan)
    joints = np.full((frame_count, 21, 3), np.nan)
    weights = np.full(frame_count, np.nan)
    counts = np.zeros(frame_count, dtype=np.int64)
    for frame_index, values in enumerate(contributions):
        if not values:
            continue
        if len(values) > 2:
            raise ValueError("16/8 HaWoR schedule produced more than two contributions")
        valid[frame_index], counts[frame_index] = True, len(values)
        if len(values) == 1:
            item, local = values[0]
            trans[frame_index] = item["pred_trans"][local]
            shape[frame_index] = item["pred_shape"][local]
            rotmat[frame_index] = item["pred_rotmat"][local]
            if has_joints:
                joints[frame_index] = item["pred_joints"][local]
            weights[frame_index] = 0.0
            continue
        (first, first_local), (second, second_local) = values
        overlap = sorted(set(first["frames"]) & set(second["frames"]))
        position = overlap.index(frame_index)
        alpha = position / (len(overlap) - 1) if len(overlap) > 1 else 0.5
        trans[frame_index] = (1.0 - alpha) * first["pred_trans"][first_local] + alpha * second["pred_trans"][second_local]
        shape[frame_index] = (1.0 - alpha) * first["pred_shape"][first_local] + alpha * second["pred_shape"][second_local]
        for joint_index in range(16):
            rotmat[frame_index, joint_index] = _slerp_pair(
                first["pred_rotmat"][first_local, joint_index],
                second["pred_rotmat"][second_local, joint_index],
                alpha,
            )
        if has_joints:
            joints[frame_index] = (
                (1.0 - alpha) * first["pred_joints"][first_local]
                + alpha * second["pred_joints"][second_local]
            )
        weights[frame_index] = alpha
    output = {
        "valid": valid,
        "pred_trans": trans,
        "pred_shape": shape,
        "pred_rotmat": rotmat,
        "later_window_weight": weights,
        "window_contribution_count": counts,
    }
    if has_joints:
        output["pred_joints"] = joints
    return output


def _identity_value(record: dict[str, Any], side: str, *, stereo: bool) -> str | None:
    episode = record.get("episode_id")
    segment = record.get("slam_segment_id")
    hand = (record.get("hands") or {}).get(side) or {}
    epoch = hand.get("owner_epoch_id")
    if not isinstance(epoch, str) or not epoch:
        parents = hand.get("completion_parent_owner_epoch_ids")
        if (
            isinstance(parents, list)
            and len(parents) == 2
            and isinstance(parents[0], str)
            and parents[0]
            and parents[0] == parents[1]
        ):
            epoch = parents[0]
    tracks = hand.get("physical_track_ids")
    if not all(isinstance(value, str) and value for value in (episode, segment)) or not isinstance(tracks, dict):
        return None
    camera2, camera3 = tracks.get("camera2"), tracks.get("camera3")
    if isinstance(epoch, str) and epoch and isinstance(camera2, str) and camera2:
        if stereo and (not isinstance(camera3, str) or not camera3):
            return None
        values = [episode, segment, side, epoch, camera2]
        if stereo:
            values.append(camera3)
        return json.dumps(values, ensure_ascii=False, separators=(",", ":"))
    context = hand.get("completion_identity_context")
    if not isinstance(context, dict) or any(
        context.get(key) != value
        for key, value in (("episode_id", episode), ("slam_segment_id", segment), ("side", side))
    ):
        return None
    support = context.get("support")
    if not isinstance(support, dict) or not support:
        return None
    for view, item in support.items():
        if (view not in ("camera2", "camera3") or not isinstance(item, dict)
                or not item.get("owner_epoch_id")
                or not isinstance(item.get("physical_track_id"), str)
                or not item["physical_track_id"]
                or item["physical_track_id"] != tracks.get(view)):
            return None
    # The tagged context is not a camera2 physical-track ID or a parent owner epoch.
    values = [episode, segment, side, {"completion": context}]
    if stereo:
        values.append("completed_bbox_pair")
    return json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def owner_identity_id(record: dict[str, Any], side: str) -> str | None:
    return _identity_value(record, side, stereo=False)


def stereo_pair_identity_id(record: dict[str, Any], side: str) -> str | None:
    return _identity_value(record, side, stereo=True)


def _identity_matrix(records: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray(
        [
            [owner_identity_id(record, side) or "" for record in records]
            for side in SIDES
        ],
        dtype=str,
    )


def _valid_runs(records: list[dict[str, Any]], side: str) -> list[list[int]]:
    runs, current = [], []
    for frame_index, record in enumerate(records):
        hand = record["hands"][side]
        identity = owner_identity_id(record, side)
        valid = hand.get("valid") is True and identity is not None
        if valid and current:
            previous = records[current[-1]]
            same_context = (
                frame_index == current[-1] + 1
                and record.get("episode_id") == previous.get("episode_id")
                and record.get("slam_segment_id") == previous.get("slam_segment_id")
                and identity == owner_identity_id(previous, side)
            )
            if not same_context:
                runs.append(current)
                current = []
        if valid:
            current.append(frame_index)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


@contextmanager
def _asset_layout(root: Path, source_root: Path, assets: dict[str, Path]):
    layout = root / "official_runtime_layout"
    links = {
        layout / "hawor/checkpoints/hawor.ckpt": assets["direct_checkpoint"],
        layout / "hawor/checkpoints/infiller.pt": assets["infiller_checkpoint"],
        layout / "hawor/model_config.yaml": assets["model_config"],
        layout / "_DATA/data/mano/MANO_RIGHT.pkl": assets["mano_right"],
        layout / "_DATA/data_left/mano_left/MANO_LEFT.pkl": assets["mano_left"],
        layout / "_DATA/data/mano_mean_params.npz": assets["mano_mean"],
    }
    for destination, target in links.items():
        if not target.is_file():
            raise RuntimeError(f"required HaWoR runtime asset is missing: {target}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() or destination.is_symlink():
            if destination.resolve() != target.resolve():
                raise RuntimeError(f"HaWoR runtime asset link mismatch: {destination}")
        else:
            destination.symlink_to(target.resolve())
    source_value = str(source_root)
    if source_value not in sys.path:
        sys.path.insert(0, source_value)
    previous = Path.cwd()
    os.chdir(layout)
    try:
        yield layout
    finally:
        os.chdir(previous)
        shutil.rmtree(layout)


def _load_model(checkpoint: Path):
    import torch
    from hawor.configs import get_config
    from lib.models.hawor import HAWOR

    config = get_config(str(checkpoint.parent.parent / "model_config.yaml"), update_cachedir=True)
    if config.MODEL.BACKBONE.TYPE == "vit" and "BBOX_SHAPE" not in config.MODEL:
        config.defrost()
        if config.MODEL.IMAGE_SIZE != 256:
            raise RuntimeError("official HaWoR ViT requires MODEL.IMAGE_SIZE=256")
        config.MODEL.BBOX_SHAPE = [192, 256]
        config.freeze()
    try:
        model = HAWOR.load_from_checkpoint(str(checkpoint), strict=False, cfg=config, weights_only=False)
    except TypeError:
        model = HAWOR.load_from_checkpoint(str(checkpoint), strict=False, cfg=config)
    if not torch.cuda.is_available():
        raise RuntimeError("official HaWoR production runtime requires CUDA")
    device = torch.device("cuda")
    return model.to(device).eval(), device


def _mano_fk(side: str, trans, root, pose, betas):
    from hawor.utils.process import run_mano, run_mano_left

    runner = run_mano_left if side == "left" else run_mano
    return runner(trans, root, pose.reshape(*pose.shape[:-1], 15, 3), betas=betas)["joints"]


def _verify_mano_joint_order() -> None:
    from lib.models.mano_wrapper import MANO

    configurations = (
        {"data_dir": "_DATA/data/", "model_path": "_DATA/data/mano"},
        {"data_dir": "_DATA/data_left/", "model_path": "_DATA/data_left/mano_left", "is_rhand": False},
    )
    for configuration in configurations:
        model = MANO(
            **configuration,
            gender="neutral",
            num_hand_joints=15,
            create_body_pose=False,
        )
        if tuple(int(value) for value in model.joint_map.tolist()) != MANO21_OPENPOSE_MAP:
            raise RuntimeError("official HaWoR MANO21 order differs from Production canonical order")


def _camera_to_world_params(direct: dict[str, np.ndarray], world_records: list[dict[str, Any]], device):
    import torch

    trans = np.full_like(direct["trans"], np.nan)
    root = np.full_like(direct["root"], np.nan)
    pose, betas = direct["pose"].copy(), direct["betas"].copy()
    joints = np.full_like(direct["joints"], np.nan)
    for side_index, side in enumerate(SIDES):
        for frame_index in np.flatnonzero(direct["valid"][side_index]):
            if world_records[frame_index]["T_W_C2"] is None:
                continue
            T = np.asarray(world_records[frame_index]["T_W_C2"], dtype=np.float64)
            root[side_index, frame_index] = Rotation.from_matrix(
                T[:3, :3] @ Rotation.from_rotvec(direct["root"][side_index, frame_index]).as_matrix()
            ).as_rotvec()
            joints[side_index, frame_index] = direct["joints"][side_index, frame_index] @ T[:3, :3].T + T[:3, 3]
            with torch.no_grad():
                zero = _mano_fk(
                    side,
                    torch.zeros((1, 1, 3), device=device),
                    torch.from_numpy(root[side_index, frame_index]).float().to(device)[None, None],
                    torch.from_numpy(pose[side_index, frame_index]).float().to(device)[None, None],
                    torch.from_numpy(betas[side_index, frame_index]).float().to(device)[None, None],
                ).detach().cpu().numpy()[0, 0]
            trans[side_index, frame_index] = joints[side_index, frame_index, 0] - zero[0]
    return trans, root, pose, betas, joints


def _world_to_camera_filled(
    values: dict[str, np.ndarray], direct_valid: np.ndarray, world_records: list[dict[str, Any]], device
) -> None:
    import torch

    for side_index, side in enumerate(SIDES):
        for frame_index in np.flatnonzero(values["valid"][side_index] & ~direct_valid[side_index]):
            T = np.asarray(world_records[frame_index]["T_W_C2"], dtype=np.float64)
            inverse = np.linalg.inv(T)
            world_joints = values["joints"][side_index, frame_index]
            camera_joints = world_joints @ inverse[:3, :3].T + inverse[:3, 3]
            camera_root = Rotation.from_matrix(
                T[:3, :3].T @ Rotation.from_rotvec(values["root"][side_index, frame_index]).as_matrix()
            ).as_rotvec()
            with torch.no_grad():
                zero = _mano_fk(
                    side,
                    torch.zeros((1, 1, 3), device=device),
                    torch.from_numpy(camera_root).float().to(device)[None, None],
                    torch.from_numpy(values["pose"][side_index, frame_index]).float().to(device)[None, None],
                    torch.from_numpy(values["betas"][side_index, frame_index]).float().to(device)[None, None],
                ).detach().cpu().numpy()[0, 0]
            values["trans"][side_index, frame_index] = camera_joints[0] - zero[0]
            values["root"][side_index, frame_index] = camera_root
            values["joints"][side_index, frame_index] = camera_joints


def _restore_direct_camera_values(values: dict[str, np.ndarray], direct: dict[str, np.ndarray]) -> None:
    direct_valid = direct["valid"]
    for name in ("trans", "root", "pose", "betas", "joints"):
        values[name][direct_valid] = direct[name][direct_valid]


def _internal_gaps(valid: np.ndarray, identities: np.ndarray, max_gap: int) -> list[tuple[int, int]]:
    output = []
    index = 0
    while index < len(valid):
        if valid[index]:
            index += 1
            continue
        start = index
        while index < len(valid) and not valid[index]:
            index += 1
        end = index
        if start == 0 or end == len(valid) or end - start > max_gap:
            continue
        identity = identities[start]
        if identity and len(set(identities[start - 1 : end + 1])) == 1:
            output.append((start, end))
    return output


def _infiller_context_rejection(
    seq_valid: np.ndarray, side_index: int, local_start: int, local_end: int
) -> str | None:
    other_index = 1 - side_index
    endpoints_valid = (
        local_start > 0
        and local_end < seq_valid.shape[1]
        and seq_valid[side_index, local_start - 1]
        and seq_valid[side_index, local_end]
    )
    if (
        not endpoints_valid
        or not seq_valid[:, 0].all()
        or int(seq_valid[other_index].sum()) < 2
    ):
        return "official_two_hand_context_insufficient"
    return None


def _infiller_context_start(
    valid: np.ndarray,
    identities: np.ndarray,
    side_index: int,
    gap_start: int,
    gap_end: int,
) -> int | None:
    other_index = 1 - side_index
    target_identity = identities[side_index, gap_start]
    other_identity = identities[other_index, gap_start]
    earliest_anchor = max(0, gap_end - 119)
    for frame in range(gap_start - 1, earliest_anchor - 1, -1):
        if (
            valid[:, frame].all()
            and identities[side_index, frame] == target_identity
            and other_identity
            and identities[other_index, frame] == other_identity
        ):
            return frame
    return None


def _official_filling_sequence(
    trans: np.ndarray,
    root: np.ndarray,
    pose: np.ndarray,
    betas: np.ndarray,
    valid: np.ndarray,
    start: int,
    end: int,
) -> dict[str, np.ndarray]:
    return {
        "trans": trans[:, start:end].astype(np.float32, copy=True),
        "rot": root[:, start:end].astype(np.float32, copy=True),
        "hand_pose": pose[:, start:end].astype(np.float32, copy=True),
        "betas": betas[:, start:end].astype(np.float32, copy=True),
        "valid": valid.copy(),
    }


def _run_infiller(
    direct: dict[str, np.ndarray],
    world_records: list[dict[str, Any]],
    checkpoint: Path,
    device,
    max_gap: int,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]]]:
    if not any(record.get("T_W_C2") is not None for record in world_records):
        return {name: direct[name].copy() for name in ("valid", "trans", "root", "pose", "betas", "joints")}, []

    import torch
    from infiller.lib.model.network import TransformerModel
    from lib.eval_utils.filling_utils import filling_postprocess, filling_preprocess

    trans, root, pose, betas, joints = _camera_to_world_params(direct, world_records, device)
    world_valid = np.asarray([r["T_W_C2"] is not None for r in world_records])
    valid = direct["valid"] & world_valid[None, :]
    identities = direct["identity"].copy()
    identities[:, ~world_valid] = ""
    try:
        checkpoint_value = torch.load(checkpoint, map_location=device, weights_only=False)
    except TypeError:
        checkpoint_value = torch.load(checkpoint, map_location=device)
    model = TransformerModel(
        seq_len=120, input_dim=218, d_model=384, nhead=8, d_hid=2048,
        nlayers=8, dropout=0.05, out_dim=218, masked_attention_stage=True,
    ).to(device)
    model.load_state_dict(checkpoint_value["transformer_encoder_state_dict"])
    model.eval()
    invocations = []
    frame_count = valid.shape[1]
    for side_index, side in enumerate(SIDES):
        for gap_start, gap_end in _internal_gaps(valid[side_index], identities[side_index], max_gap):
            target_identity = identities[side_index, gap_start]
            other_index = 1 - side_index
            other_identity = identities[other_index, gap_start]
            anchor = _infiller_context_start(
                valid, identities, side_index, gap_start, gap_end
            )
            context_start = anchor if anchor is not None else max(0, gap_start - 1)
            context_end = min(frame_count, context_start + 120)
            allowed = np.zeros((2, context_end - context_start), dtype=np.bool_)
            allowed[side_index] = identities[side_index, context_start:context_end] == target_identity
            if other_identity:
                allowed[other_index] = identities[other_index, context_start:context_end] == other_identity
            seq_valid = valid[:, context_start:context_end] & allowed
            invocation = {
                "side": side,
                "identity_id": target_identity,
                "gap_start": gap_start,
                "gap_end_exclusive": gap_end,
                "context_start": context_start,
                "context_end_exclusive": context_end,
                "accepted": False,
                "rejection_reason": None,
            }
            local_start, local_end = gap_start - context_start, gap_end - context_start
            context_rejection = (
                "official_two_hand_context_insufficient"
                if anchor is None
                else _infiller_context_rejection(seq_valid, side_index, local_start, local_end)
            )
            if context_rejection:
                invocation["rejection_reason"] = context_rejection
                invocations.append(invocation)
                continue
            sequence = _official_filling_sequence(
                trans, root, pose, betas, seq_valid, context_start, context_end
            )
            try:
                input_value, transform = filling_preprocess(sequence)
                tensor = torch.from_numpy(input_value).unsqueeze(0).to(device).permute(1, 0, 2)
                original_length = len(tensor)
                if original_length < 120:
                    tensor = torch.cat((tensor, tensor[-1:].repeat(120 - original_length, 1, 1)), dim=0)
                    padded_valid = np.concatenate(
                        (seq_valid, np.ones((2, 120 - original_length), dtype=np.bool_)), axis=1
                    )
                else:
                    padded_valid = seq_valid
                jointly_valid = torch.from_numpy(padded_valid).unsqueeze(0).all(dim=1).permute(1, 0)
                attention_valid = torch.from_numpy(padded_valid).unsqueeze(0).all(dim=1).unsqueeze(1)
                data_mask = torch.zeros((120, 1, 1), device=device, dtype=tensor.dtype)
                data_mask[jointly_valid] = 1
                attention_mask = torch.ones((1, 1, 120), device=device, dtype=torch.bool)
                attention_mask[attention_valid] = False
                attention_mask = attention_mask.unsqueeze(2).repeat(1, 1, 120, 1)
                with torch.no_grad():
                    output = model(
                        tensor,
                        torch.zeros((120, 120), device=device, dtype=torch.bool),
                        data_mask,
                        attention_mask,
                    )
                result = filling_postprocess(
                    output.permute(1, 0, 2).reshape(120, 2, -1).cpu()[:original_length], transform
                )
                candidates = {
                    name: np.asarray(result[name][side_index, local_start:local_end])
                    for name in ("trans", "rot", "hand_pose", "betas")
                }
            except (IndexError, KeyError, RuntimeError, TypeError, ValueError) as error:
                invocation["rejection_reason"] = f"official_infiller_gap_failed:{type(error).__name__}"
                invocations.append(invocation)
                continue
            if any(not np.isfinite(candidate).all() for candidate in candidates.values()):
                invocation["rejection_reason"] = "official_infiller_gap_non_finite"
                invocations.append(invocation)
                continue
            for name, target in (("trans", trans), ("rot", root), ("hand_pose", pose), ("betas", betas)):
                target[side_index, gap_start:gap_end] = candidates[name]
            valid[side_index, gap_start:gap_end] = True
            invocation["accepted"] = True
            invocations.append(invocation)
    with torch.no_grad():
        for side_index, side in enumerate(SIDES):
            frames = np.flatnonzero(valid[side_index])
            if not len(frames):
                continue
            result = _mano_fk(
                side,
                torch.from_numpy(trans[side_index, frames]).float().to(device)[None],
                torch.from_numpy(root[side_index, frames]).float().to(device)[None],
                torch.from_numpy(pose[side_index, frames]).float().to(device)[None],
                torch.from_numpy(betas[side_index, frames]).float().to(device)[None],
            ).detach().cpu().numpy()[0]
            finite = np.isfinite(result).all(axis=(1, 2))
            joints[side_index, frames[finite]] = result[finite]
            valid[side_index, frames[~finite]] = False
    values = {"valid": valid, "trans": trans, "root": root, "pose": pose, "betas": betas, "joints": joints}
    _world_to_camera_filled(values, direct["valid"], world_records, device)
    _restore_direct_camera_values(values, direct)
    values["valid"] |= direct["valid"]
    del model
    return values, invocations


def _prepare_direct_window(
    records: list[dict[str, Any]],
    frames: list[int],
    side: str,
    *,
    img_focal: float,
    img_center: list[float],
    dataset_class: Any,
    cache: _DirectWindowItemCache | None,
    window_view: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], int, int, float]:
    import torch
    from torch.utils.data import default_collate

    started = time.perf_counter()
    if window_view is None:
        images = [records[index]["rectified_rgb"] for index in frames]
        boxes = np.asarray([records[index]["hands"][side]["bbox_xyxy"] for index in frames])
        cache_keys = list(frames)
    else:
        images = list(window_view["images"])
        boxes = np.asarray(window_view["boxes"])
        img_focal = float(window_view["K"][0][0])
        img_center = [float(value) for value in np.asarray(window_view["K"])[:2, 2]]
        fingerprint = window_view["projection_fingerprint"]
        cache_keys = [(side, frame_index, fingerprint) for frame_index in frames]
    dataset = dataset_class(
        images,
        boxes.copy(),
        img_focal=img_focal,
        img_center=img_center,
        normalization=True,
        dilate=1.2,
        do_flip=side == "left",
    )
    items = []
    prepared_count = 0
    cache_hits = 0
    for local_index, cache_key in enumerate(cache_keys):
        if cache is None:
            item = dataset[local_index]
            prepared_count += 1
        else:
            item, hit = cache.get_or_prepare(cache_key, lambda: dataset[local_index])
            prepared_count += int(not hit)
            cache_hits += int(hit)
        current = dict(item)
        current["img_idx"] = torch.tensor(local_index).long()
        items.append(current)
    original_length = len(items)
    if original_length < 16:
        items.extend([items[-1]] * (16 - original_length))
    batch = default_collate(items)
    return batch, prepared_count, cache_hits, time.perf_counter() - started


def _window_output_to_camera2(
    result: dict[str, Any],
    side: str,
    rotation_c2_from_virtual: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rotations_virtual = np.asarray(result["pred_rotmat"].detach().cpu(), dtype=np.float64)
    translations_virtual = np.asarray(result["pred_trans"][:, 0].detach().cpu(), dtype=np.float64)
    shapes = np.asarray(result["pred_shape"].detach().cpu(), dtype=np.float64)
    if (
        rotations_virtual.ndim != 4
        or rotations_virtual.shape[1:] != (16, 3, 3)
        or translations_virtual.shape != (len(rotations_virtual), 3)
        or shapes.shape != (len(rotations_virtual), 10)
        or not np.isfinite(rotations_virtual).all()
        or not np.isfinite(translations_virtual).all()
        or not np.isfinite(shapes).all()
    ):
        raise ValueError("HaWoR direct window output is invalid")
    root_rotvec = Rotation.from_matrix(rotations_virtual[:, 0]).as_rotvec()
    pose_rotvec = Rotation.from_matrix(rotations_virtual[:, 1:].reshape(-1, 3, 3)).as_rotvec().reshape(
        len(rotations_virtual), 15, 3
    )
    if side == "left":
        root_rotvec[:, 1:] *= -1.0
        pose_rotvec[..., 1:] *= -1.0
    root_virtual = Rotation.from_rotvec(root_rotvec).as_matrix()
    local_rotations = Rotation.from_rotvec(pose_rotvec.reshape(-1, 3)).as_matrix().reshape(
        len(rotations_virtual), 15, 3, 3
    )
    rotation = np.asarray(rotation_c2_from_virtual, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("virtual camera rotation is invalid")
    roots_camera2 = np.einsum("ij,tjk->tik", rotation, root_virtual)
    translations_camera2 = np.einsum("ij,tj->ti", rotation, translations_virtual)
    rotations_camera2 = np.concatenate((roots_camera2[:, None], local_rotations), axis=1)
    return rotations_camera2, translations_camera2, shapes, pose_rotvec


def _infer_prepared_window(
    model: Any,
    batch: dict[str, Any],
    length: int,
    device: Any,
) -> tuple[dict[str, Any], float]:
    import torch

    started = time.perf_counter()
    with torch.no_grad():
        device_batch = {
            key: value.to(device).unsqueeze(0)
            for key, value in batch.items()
            if type(value) is torch.Tensor
        }
        output = model.forward(device_batch)["out"]
        if length < 16:
            output = {key: value[:length] for key, value in output.items()}
        result = {
            "pred_cam": output["pred_cam"].cpu(),
            "pred_pose": output["pred_pose"].cpu(),
            "pred_shape": output["pred_shape"].cpu(),
            "pred_rotmat": output["pred_rotmat"].cpu(),
            "pred_trans": output["trans_full"].cpu(),
        }
    return result, time.perf_counter() - started


def run_official_temporal_backend(
    rectified: dict[str, Any],
    world_records: list[dict[str, Any]],
    output_root: Path,
    *,
    official_source_root: Path,
    assets: dict[str, Path],
    max_fill_gap_frames: int,
    window_optimization: bool = True,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("official HaWoR production runtime requires CUDA")
    torch.cuda.reset_peak_memory_stats()
    records = rectified["records"]
    frame_count = len(records)
    direct = {
        "valid": np.zeros((2, frame_count), dtype=np.bool_),
        "trans": np.full((2, frame_count, 3), np.nan),
        "root": np.full((2, frame_count, 3), np.nan),
        "pose": np.full((2, frame_count, 45), np.nan),
        "betas": np.full((2, frame_count, 10), np.nan),
        "joints": np.full((2, frame_count, 21, 3), np.nan),
        "identity": _identity_matrix(records),
        "contribution_count": np.zeros((2, frame_count), dtype=np.int64),
        "later_window_weight": np.full((2, frame_count), np.nan),
    }
    direct_window_calls = 0
    direct_window_shape_counts: dict[str, int] = {}
    direct_window_call_seconds = 0.0
    direct_preprocess_seconds = 0.0
    direct_forward_seconds = 0.0
    direct_mano_fk_seconds = 0.0
    direct_blend_seconds = 0.0
    direct_prefetch_wait_seconds = 0.0
    direct_prepared_item_count = 0
    direct_preprocess_cache_hits = 0
    direct_preprocess_cache_peak_items = 0
    virtual_view_seconds = 0.0
    virtual_view_audit: list[dict[str, Any]] = []
    virtual_view_failure_counts: Counter[str] = Counter()
    from stier.reconstruction.camera import camera_from_calibration
    from .rectification import (
        VirtualViewError,
        release_virtual_window_images,
        render_virtual_window,
        virtual_window_geometry,
    )

    camera = camera_from_calibration(rectified["camera"])
    virtual_windows_root = Path(rectified["rectification"]["virtual_windows_root"])
    virtual_windows_root.mkdir(parents=True, exist_ok=False)
    load_started = time.perf_counter()
    with _asset_layout(output_root, official_source_root, assets) as layout:
        from hawor.utils.rotation import rotation_matrix_to_angle_axis
        from lib.datasets.track_dataset import TrackDatasetEval

        _verify_mano_joint_order()
        model, device = _load_model(layout / "hawor/checkpoints/hawor.ckpt")
        model_load_seconds = time.perf_counter() - load_started
        inference_started = time.perf_counter()
        for side_index, side in enumerate(SIDES):
            raw_windows = []
            windows = [frames for run in _valid_runs(records, side) for frames in overlap_windows(run)]
            specifications = []
            for frames in windows:
                try:
                    geometry = virtual_window_geometry(
                        camera,
                        [records[index]["hands"][side]["bbox_xyxy"] for index in frames],
                    )
                except VirtualViewError as error:
                    reason = str(error)
                    virtual_view_failure_counts[reason] += 1
                    virtual_view_audit.append(
                        {"side": side, "frames": frames, "accepted": False, "rejection_reason": reason}
                    )
                else:
                    specifications.append(
                        {
                            "frames": frames,
                            "projection_fingerprint": geometry["fingerprint"],
                        }
                    )
            cache_keys = [
                [(side, frame, specification["projection_fingerprint"]) for frame in specification["frames"]]
                for specification in specifications
            ]
            cache = _DirectWindowItemCache(cache_keys) if window_optimization else None

            def prepare(specification: dict[str, Any]) -> dict[str, Any]:
                view_started = time.perf_counter()
                try:
                    view = render_virtual_window(
                        records,
                        specification["frames"],
                        side,
                        camera,
                        virtual_windows_root,
                    )
                except VirtualViewError as error:
                    return {
                        "failure": str(error),
                        "view_seconds": time.perf_counter() - view_started,
                    }
                view_seconds = time.perf_counter() - view_started
                if not window_optimization:
                    return {"view": view, "view_seconds": view_seconds}
                try:
                    batch, prepared_count, cache_hits, preprocess_seconds = _prepare_direct_window(
                        records,
                        specification["frames"],
                        side,
                        img_focal=float(view["K"][0][0]),
                        img_center=[float(value) for value in np.asarray(view["K"])[:2, 2]],
                        dataset_class=TrackDatasetEval,
                        cache=cache,
                        window_view=view,
                    )
                except BaseException:
                    release_virtual_window_images(view, virtual_windows_root)
                    raise
                return {
                    "view": view,
                    "view_seconds": view_seconds,
                    "batch": batch,
                    "prepared_count": prepared_count,
                    "cache_hits": cache_hits,
                    "preprocess_seconds": preprocess_seconds,
                }

            prepared = None
            executor = None
            future = None
            try:
                prepared = (
                    prepare(specifications[0])
                    if specifications and window_optimization
                    else None
                )
                executor = (
                    ThreadPoolExecutor(
                        max_workers=1,
                        thread_name_prefix="hawor-window-prefetch",
                    )
                    if window_optimization
                    else None
                )
                for window_index, specification in enumerate(specifications):
                    frames = specification["frames"]
                    future = None
                    if prepared is None:
                        prepared = prepare(specification)
                    if executor is not None and window_index + 1 < len(specifications):
                        future = executor.submit(prepare, specifications[window_index + 1])
                    virtual_view_seconds += prepared["view_seconds"]
                    reason = prepared.get("failure")
                    view = prepared.get("view")
                    if reason is None:
                        call_started = time.perf_counter()
                        if window_optimization:
                            direct_preprocess_seconds += prepared["preprocess_seconds"]
                            direct_prepared_item_count += prepared["prepared_count"]
                            direct_preprocess_cache_hits += prepared["cache_hits"]
                            result, forward_seconds = _infer_prepared_window(
                                model, prepared["batch"], len(frames), device
                            )
                            direct_forward_seconds += forward_seconds
                        else:
                            result = model.inference(
                                np.asarray(view["images"]),
                                np.asarray(view["boxes"]).copy(),
                                img_focal=float(view["K"][0][0]),
                                img_center=[float(value) for value in np.asarray(view["K"])[:2, 2]],
                                do_flip=side == "left",
                            )
                        direct_window_call_seconds += time.perf_counter() - call_started
                        direct_window_calls += 1
                        shape = f"1x16x3x256x256:{len(frames)}"
                        direct_window_shape_counts[shape] = direct_window_shape_counts.get(shape, 0) + 1
                        try:
                            window_rotations, window_translations, window_shapes, window_poses = (
                                _window_output_to_camera2(result, side, view["R_C2_from_V"])
                            )
                            window_roots = Rotation.from_matrix(window_rotations[:, 0]).as_rotvec()
                            mano_started = time.perf_counter()
                            with torch.no_grad():
                                window_joints = _mano_fk(
                                    side,
                                    torch.from_numpy(window_translations).float().to(device)[None],
                                    torch.from_numpy(window_roots).float().to(device)[None],
                                    torch.from_numpy(window_poses.reshape(len(frames), 45)).float().to(device)[None],
                                    torch.from_numpy(window_shapes).float().to(device)[None],
                                ).detach().cpu().numpy()[0]
                            direct_mano_fk_seconds += time.perf_counter() - mano_started
                            if not np.isfinite(window_joints).all():
                                raise ValueError("HaWoR MANO joints are non-finite")
                        except ValueError:
                            reason = "model_output_invalid"
                    if reason is None:
                        raw_windows.append(
                            {
                                "frames": frames,
                                "pred_trans": window_translations,
                                "pred_shape": window_shapes,
                                "pred_rotmat": window_rotations,
                                "pred_joints": window_joints,
                            }
                        )
                        virtual_view_audit.append(
                            {
                                key: value
                                for key, value in view.items()
                                if key not in {"images", "boxes"}
                            }
                            | {"accepted": True, "rejection_reason": None}
                        )
                    else:
                        virtual_view_failure_counts[reason] += 1
                        virtual_view_audit.append(
                            {"side": side, "frames": frames, "accepted": False, "rejection_reason": reason}
                        )
                    if view is not None:
                        prepared = None
                        release_virtual_window_images(view, virtual_windows_root)
                    if future is not None:
                        waited = time.perf_counter()
                        prepared = future.result()
                        direct_prefetch_wait_seconds += time.perf_counter() - waited
                    else:
                        prepared = None
            finally:
                if executor is not None:
                    executor.shutdown(wait=True)
                pending = []
                if prepared is not None:
                    pending.append(prepared)
                if future is not None and future.done() and not future.cancelled():
                    try:
                        pending.append(future.result())
                    except Exception:
                        pass
                released_images: set[tuple[str, ...]] = set()
                for item in pending:
                    view = item.get("view") if isinstance(item, dict) else None
                    if not isinstance(view, dict):
                        continue
                    image_key = tuple(str(path) for path in view.get("images", ()))
                    if image_key and image_key not in released_images:
                        release_virtual_window_images(view, virtual_windows_root)
                        released_images.add(image_key)
                if cache is not None:
                    direct_preprocess_cache_peak_items = max(
                        direct_preprocess_cache_peak_items, cache.peak_items
                    )
                    cache.clear()
            blend_started = time.perf_counter()
            blended = blend_window_outputs(raw_windows, frame_count)
            direct_blend_seconds += time.perf_counter() - blend_started
            frames = np.flatnonzero(blended["valid"])
            if not len(frames):
                continue
            rotations = torch.from_numpy(blended["pred_rotmat"][frames]).float().to(device)
            roots = rotation_matrix_to_angle_axis(rotations[None, :, 0])
            poses = rotation_matrix_to_angle_axis(rotations[None, :, 1:])
            roots_np = roots.detach().cpu().numpy()[0]
            poses_np = poses.detach().cpu().numpy()[0].reshape(-1, 45)
            trans_np, betas_np = blended["pred_trans"][frames], blended["pred_shape"][frames]
            joints = blended["pred_joints"][frames]
            finite = np.isfinite(joints).all(axis=(1, 2)) & (joints[..., 2] > 1e-6).all(axis=1)
            direct["valid"][side_index, frames[finite]] = True
            direct["trans"][side_index, frames] = trans_np
            direct["root"][side_index, frames] = roots_np
            direct["pose"][side_index, frames] = poses_np
            direct["betas"][side_index, frames] = betas_np
            direct["joints"][side_index, frames] = joints
            direct["contribution_count"][side_index] = blended["window_contribution_count"]
            direct["later_window_weight"][side_index] = blended["later_window_weight"]
        direct_seconds = time.perf_counter() - inference_started
        del model
        values, invocations = _run_infiller(
            direct,
            world_records,
            layout / "hawor/checkpoints/infiller.pt",
            device,
            max_fill_gap_frames,
        )
    filled = values["valid"] & ~direct["valid"]
    output = {**values, "direct_valid": direct["valid"], "filled": filled, "identity": direct["identity"]}
    metrics = {
        "model_load_seconds": model_load_seconds,
        "direct_inference_seconds": direct_seconds,
        "direct_count": {side: int(direct["valid"][index].sum()) for index, side in enumerate(SIDES)},
        "filled_count": {side: int(filled[index].sum()) for index, side in enumerate(SIDES)},
        "infiller_invocations": invocations,
        "infiller_invocation_count": len(invocations),
        "infiller_disabled_reason": (
            None if any(record.get("T_W_C2") is not None for record in world_records)
            else "camera_trajectory_unavailable"
        ),
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated()),
        "window_frames": 16,
        "stride_frames": 8,
        "rotation_overlap_blend": "SO3_SLERP",
        "translation_and_joints_overlap_blend": "linear",
        "infiller_context_frames": 120,
        "infiller_max_writeback_gap_frames": max_fill_gap_frames,
        "direct_window_calls": direct_window_calls,
        "direct_window_shape_counts": direct_window_shape_counts,
        "direct_window_call_seconds": direct_window_call_seconds,
        "direct_preprocess_seconds": direct_preprocess_seconds,
        "direct_forward_seconds": direct_forward_seconds,
        "direct_mano_fk_seconds": direct_mano_fk_seconds,
        "direct_blend_seconds": direct_blend_seconds,
        "direct_prefetch_wait_seconds": direct_prefetch_wait_seconds,
        "direct_prepared_item_count": direct_prepared_item_count,
        "direct_preprocess_cache_hits": direct_preprocess_cache_hits,
        "direct_preprocess_cache_peak_items": direct_preprocess_cache_peak_items,
        "virtual_view_seconds": virtual_view_seconds,
        "virtual_view_failure_counts": dict(virtual_view_failure_counts),
        "virtual_view_audit": virtual_view_audit,
        "window_optimization": window_optimization,
    }
    return output, metrics
