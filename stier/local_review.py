"""Bounded, source-frame identity rechecks for suspect stereo tracks."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import product
from math import cos, pi, sin, sqrt

import numpy as np

from .input import SYNC_NS


SIDES = ("left", "right")
VIEWS = ("primary", "secondary")
WINDOW_NS = 150_000_000
MAX_WINDOWS = 12
EPIPOLAR_LIMIT = 0.06
INSTANCE_IOU = 0.55


@dataclass(frozen=True)
class Window:
    start: int
    event: int
    stop: int
    risks: dict

    @property
    def anchors(self):
        anchors = {self.start, self.stop}
        if any({"one_view_missing", "merged_tracks", "mask_area_jump", "reentry"}.intersection(reasons)
               for reasons in self.risks.values()):
            anchors.add(self.event)
        return sorted(anchors)


def box_iou(first, second):
    x1, y1, x2, y2 = first
    u1, v1, u2, v2 = second
    overlap = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    return overlap / ((x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - overlap)


def mask_iou(first, second):
    union = np.count_nonzero(first | second)
    return np.count_nonzero(first & second) / union if union else 0.0


def mask_box(mask):
    y, x = mask.nonzero()
    if not len(x):
        return None
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


class Fisheye624:
    """Invert the Fisheye624 equidistant radial, tangential and thin-prism lens."""

    def __init__(self, calibration):
        params = np.asarray(calibration["projection_params"], dtype=float)
        self.rotation = np.asarray(calibration["R_camera_from_native"], dtype=float)
        if (params.shape != (15,) or not np.isfinite(params).all() or params[0] <= 0
                or self.rotation.shape != (3, 3)
                or not np.allclose(self.rotation.T @ self.rotation, np.eye(3), atol=1e-6)
                or not np.isclose(np.linalg.det(self.rotation), 1, atol=1e-6)):
            raise ValueError("Invalid fisheye624 projection parameters or native rotation")
        self.f, self.cx, self.cy = params[:3]
        self.radial = np.r_[1.0, params[3:9]]
        self.radial_derivative = self.radial * np.arange(1, 14, 2)
        self.tangential = params[9:]
        self.width, self.height = calibration["width"], calibration["height"]

    def untwist(self, u, v):
        p1, p2, s1, s2, s3, s4 = self.tangential
        x, y = u, v
        for _ in range(12):
            r2 = x * x + y * y
            du = x + 2 * p2 * x * y + p1 * (r2 + 2 * x * x) + r2 * (s1 + s2 * r2) - u
            dv = y + 2 * p1 * x * y + p2 * (r2 + 2 * y * y) + r2 * (s3 + s4 * r2) - v
            if max(abs(du), abs(dv)) < 1e-10:
                return x, y
            a = 1 + 2 * p2 * y + 6 * p1 * x + 2 * x * (s1 + 2 * s2 * r2)
            b = 2 * p2 * x + 2 * p1 * y + 2 * y * (s1 + 2 * s2 * r2)
            c = 2 * p1 * y + 2 * p2 * x + 2 * x * (s3 + 2 * s4 * r2)
            d = 1 + 2 * p1 * x + 6 * p2 * y + 2 * y * (s3 + 2 * s4 * r2)
            determinant = a * d - b * c
            if not np.isfinite(determinant) or abs(determinant) < 1e-10:
                break
            x -= (d * du - b * dv) / determinant
            y -= (a * dv - c * du) / determinant
        return None

    def ray(self, x, y):
        if not (0 <= x <= self.width - 1 and 0 <= y <= self.height - 1):
            return None
        radial = self.untwist((x - self.cx) / self.f, (y - self.cy) / self.f)
        if radial is None:
            return None
        u, v = radial
        radius = sqrt(u * u + v * v)
        if radius == 0:
            return self.rotation[:, 2]
        theta = radius
        for _ in range(12):
            squared = theta * theta
            residual = theta * np.polynomial.polynomial.polyval(squared, self.radial) - radius
            if abs(residual) < 1e-10:
                if 0 <= theta < pi / 2:
                    scale = sin(theta) / radius
                    return self.rotation @ np.array([scale * u, scale * v, cos(theta)])
                break
            derivative = np.polynomial.polynomial.polyval(squared, self.radial_derivative)
            if not np.isfinite(derivative) or derivative <= 1e-10:
                break
            theta -= residual / derivative
        return None


class Camera:
    def __init__(self, calibration):
        self.K = np.asarray(calibration["K"], dtype=float).reshape(3, 3)
        transform = np.asarray(calibration["T_b_c"], dtype=float)
        self.origin = transform[:3]
        quaternion = transform[3:]
        norm = np.linalg.norm(quaternion)
        if (transform.shape != (7,) or not np.isfinite(transform).all() or norm == 0
                or not np.isfinite(self.K).all() or min(self.K[0, 0], self.K[1, 1]) <= 0):
            raise ValueError("Invalid stereo calibration for identity review")
        self.vector = quaternion[:3] / norm
        self.scalar = quaternion[3] / norm
        model = calibration.get("distortion_model", "pinhole")
        distortion = calibration.get("D", [])
        self.distortion = None
        self.fisheye = None
        if model == "fisheye624":
            self.fisheye = Fisheye624(calibration)
        elif model == "ds" and len(distortion) == 6 and np.isfinite(distortion).all():
            self.distortion = distortion[4:]
        elif model != "pinhole" or any(distortion):
            raise ValueError("Unsupported camera calibration for local identity review")

    def ray(self, box):
        px, py = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
        if self.fisheye is not None:
            ray = self.fisheye.ray(px, py)
            return self.to_rig(ray) if ray is not None else None
        x = (px - self.K[0, 2]) / self.K[0, 0]
        y = (py - self.K[1, 2]) / self.K[1, 1]
        ray = np.array([x, y, 1.0])
        if self.distortion is not None:
            xi, alpha = self.distortion
            r2 = x * x + y * y
            radicand = 1 - (2 * alpha - 1) * r2
            if radicand < 0:
                return None
            denominator = alpha * sqrt(radicand) + 1 - alpha
            if abs(denominator) < 1e-12:
                return None
            z = (1 - alpha * alpha * r2) / denominator
            radicand = z * z + (1 - xi * xi) * r2
            if radicand < 0 or z * z + r2 < 1e-12:
                return None
            scale = (z * xi + sqrt(radicand)) / (z * z + r2)
            ray = np.array([scale * x, scale * y, scale * z - xi])
        return self.to_rig(ray / np.linalg.norm(ray))

    def to_rig(self, ray):
        cross = 2 * np.cross(self.vector, ray)
        return ray + self.scalar * cross + np.cross(self.vector, cross)


class Stereo:
    """Use box-centre rays as a coarse association veto before joint reconstruction."""

    def __init__(self, calibrations):
        self.primary, self.secondary = (Camera(calibrations[view]) for view in VIEWS)
        self.baseline = self.secondary.origin - self.primary.origin
        if np.linalg.norm(self.baseline) < 1e-6:
            raise ValueError("Local identity review requires a nonzero stereo baseline")

    def error(self, primary, secondary):
        if primary is None or secondary is None:
            return np.inf
        first, second = self.primary.ray(primary), self.secondary.ray(secondary)
        if first is None or second is None:
            return np.inf
        normal = np.cross(first, second)
        determinant = float(normal @ normal)
        if determinant < 1e-8:
            return np.inf
        if (np.cross(self.baseline, second) @ normal <= 0
                or np.cross(self.baseline, first) @ normal <= 0):
            return np.inf
        first_plane = np.cross(self.baseline, first)
        second_plane = np.cross(self.baseline, second)
        norm = min(np.linalg.norm(first_plane), np.linalg.norm(second_plane))
        if norm < 1e-8:
            return np.inf
        return abs(float(self.baseline @ normal)) / norm


def plan(tracks, diagnostics, stereo):
    records = {view: tracks[view]["records"] for view in VIEWS}
    times = [row["timestamp_ns"] for row in records["primary"]]
    previous = {view: {} for view in VIEWS}
    seen = {view: set() for view in VIEWS}
    proposals = []
    for index, timestamp in enumerate(times):
        if abs(timestamp - records["secondary"][index]["timestamp_ns"]) > SYNC_NS:
            continue
        risks = {}
        for side in SIDES:
            hands = {view: records[view][index]["hands"][side] for view in VIEWS}
            boxes = {view: hand["bbox_xyxy"] if hand else None for view, hand in hands.items()}
            reasons = set()
            if sum(hand is not None for hand in hands.values()) == 1:
                reasons.add("one_view_missing")
            elif all(hands.values()) and stereo.error(*boxes.values()) > EPIPOLAR_LIMIT:
                reasons.add("stereo_mismatch")
            for view in VIEWS:
                area, gap = diagnostics[view][index][side]
                old_hand, old_area = previous[view].get(side, (None, 0))
                if gap == "duplicate_tracker_observation":
                    reasons.add("merged_tracks")
                if old_area and area >= 2 * old_area:
                    reasons.add("mask_area_jump")
                if old_hand and hands[view] and old_hand["physical_track_id"] != hands[view]["physical_track_id"]:
                    reasons.add("track_change")
                if hands[view]:
                    if old_hand is None and side in seen[view]:
                        reasons.add("reentry")
                    seen[view].add(side)
                previous[view][side] = hands[view], area
            if reasons:
                risks[side] = sorted(reasons)
        if risks:
            priority = {"merged_tracks": 5, "stereo_mismatch": 4, "mask_area_jump": 3,
                        "track_change": 2, "reentry": 1, "one_view_missing": 1}
            start = bisect_left(times, timestamp - WINDOW_NS)
            stop = bisect_right(times, timestamp + WINDOW_NS) - 1
            if start < stop:
                weight = sum(priority[reason] for reasons in risks.values() for reason in reasons)
                proposals.append((-weight, Window(start, index, stop, risks)))
    windows = []
    for _, window in sorted(proposals, key=lambda item: (item[0], item[1].event)):
        if all(window.start > old.stop or window.stop < old.start for old in windows):
            windows.append(window)
            if len(windows) == MAX_WINDOWS:
                break
    return sorted(windows, key=lambda window: window.start)


def same_instance(first, second):
    return first is not None and second is not None and (
        first["candidate_id"] == second["candidate_id"]
        or box_iou(first["bbox_xyxy"], second["bbox_xyxy"]) >= INSTANCE_IOU
    )


def associate(stereo, current, observed):
    """Compare assignments of both hands and both views against the existing tracks."""
    choices = []
    for view in VIEWS:
        for side, other in (SIDES, SIDES[::-1]):
            old = current[view][side]
            candidate = observed[view].get(side)
            same = same_instance(old, candidate)
            options = [(old, same, False)]
            if candidate is not None and not same:
                rival = current[view][other]
                if same_instance(rival, candidate):
                    # The pixels are already tracked. Transfer the crop with the new identity.
                    candidate = {**candidate, "bbox_xyxy": rival["bbox_xyxy"],
                                 "candidate_id": rival["candidate_id"]}
                options.append((candidate, True, True))
            choices.append(options)

    best = None
    best_score = None
    for assignment in product(*choices):
        p_left, p_right, s_left, s_right = (option[0] for option in assignment)
        changes = sum(option[2] for option in assignment)
        if changes and (same_instance(p_left, p_right) or same_instance(s_left, s_right)):
            continue
        invalid = 0
        pairs = 0
        for primary, secondary in ((p_left, s_left), (p_right, s_right)):
            if primary is not None and secondary is not None:
                if stereo.error(primary["bbox_xyxy"], secondary["bbox_xyxy"]) <= EPIPOLAR_LIMIT:
                    pairs += 1
                else:
                    invalid += 1
        score = (-invalid, sum(option[1] for option in assignment), pairs, -changes)
        if best_score is None or score > best_score:
            best, best_score = assignment, score
    return {view: {side: option[0] for side, option in zip(SIDES, best[offset:offset + 2]) if option[2]}
            for view, offset in zip(VIEWS, (0, 2))}


def apply_window(window, tracks, stereo, matched, reviewed):
    records = {view: tracks[view]["records"] for view in VIEWS}
    changes = {view: {side: [] for side in SIDES} for view in VIEWS}
    for index in range(window.start, window.stop + 1):
        if abs(records["primary"][index]["timestamp_ns"] - records["secondary"][index]["timestamp_ns"]) > SYNC_NS:
            continue
        current = {view: records[view][index]["hands"] for view in VIEWS}
        observed = {view: matched[view].get(index, {}) for view in VIEWS}
        if not any(observed.values()):
            continue
        for view, update in associate(stereo, current, observed).items():
            for side, hand in update.items():
                changes[view][side].append((index, hand))

    receipt = []
    for view, by_side in changes.items():
        bindings = {}
        for side, updates in by_side.items():
            if not updates:
                continue
            positions = {index for index, _ in updates}
            anchors = set()
            for index, candidates in reviewed[view].items():
                hand = records[view][index]["hands"][side]
                chosen = candidates.get(side)
                if index not in positions and chosen is not None and hand is not None and box_iou(
                    hand["bbox_xyxy"], chosen["box_xyxy"],
                ) >= INSTANCE_IOU:
                    anchors.add((hand["physical_track_id"], hand["owner_epoch_id"]))
            identity = f"review:{view}:{side}:{window.start}"
            bindings[side] = anchors.pop() if len(anchors) == 1 else (identity, identity)
        for side, (track, epoch) in bindings.items():
            updates = by_side[side]
            for index, hand in updates:
                records[view][index]["hands"][side] = {
                    **hand, "physical_track_id": track, "owner_epoch_id": epoch,
                }
            receipt.append({"view": view, "side": side, "replaced_frames": len(updates)})
    return receipt


def read_window(window, samples, scratch, proposal_dir, models, detect):
    """Use independent Qwen anchors and compare forward/backward TAM masks."""
    shared_context, decode, review, parse = models
    anchors = window.anchors
    reviewed = {view: {} for view in VIEWS}
    matched = {view: {} for view in VIEWS}
    reviews = []
    for view in VIEWS:
        rows = samples[view]
        sample_dir = scratch / view
        sample_dir.mkdir(parents=True)
        for position in range(window.start, window.stop + 1):
            frame = sample_dir / f"{position - window.start:08d}.jpg"
            frame.symlink_to(rows[position]["image_path"])
        height, width = rows[0]["image_size"]
        image_size = (height, width)
        for index in anchors:
            sample = rows[index]
            candidates = detect(proposal_dir, sample, image_size)
            by_id = {candidate["id"]: candidate for candidate in candidates}
            response = review(sample, candidates) if candidates else None
            selected, valid = parse(response["raw_output"], by_id) if response else (None, False)
            if valid:
                chosen = {side: by_id[value] for side, value in selected.items()
                          if value and np.any(by_id[value]["mask"])}
                if len(chosen) == 2 and mask_iou(*(chosen[side]["mask"] for side in SIDES)) >= 0.55:
                    chosen = {}
                reviewed[view][index] = chosen
            reviews.append({"view": view, "source_frame_id": sample["native_frame_id"],
                            "timestamp_ns": sample["source_timestamp_ns"],
                            "image_sha256": response["image_sha256"] if response else None,
                            "selection": selected if valid else None,
                            "valid": valid})

        if not any(reviewed[view].values()):
            continue
        with shared_context(sample_dir) as (shared, _):
            with shared.image_feature_scope():
                spans = dict.fromkeys(((anchors[0], anchors[-1]), *zip(anchors, anchors[1:])))
                for start, stop in spans:
                    left = reviewed[view].get(start, {})
                    right = reviewed[view].get(stop, {})
                    if not left or not right:
                        continue
                    first, last = start - window.start, stop - window.start
                    forward = {side: propagate(shared, decode, image_size, item["mask"], first, last)
                               for side, item in left.items()}
                    backward = {side: propagate(shared, decode, image_size, item["mask"], last, first)
                                for side, item in right.items()}
                    scores = {
                        (first_side, last_side): min(mask_iou(forward[first_side][last], end["mask"]),
                                                     mask_iou(backward[last_side][first], begin["mask"]))
                        for first_side, begin in left.items() for last_side, end in right.items()
                    }
                    for side, other in (SIDES, SIDES[::-1]):
                        score = scores.get((side, side), 0.0)
                        if score < 0.35 or score <= max(scores.get((side, other), 0.0),
                                                        scores.get((other, side), 0.0)):
                            continue
                        begin, end = left[side], right[side]
                        for pos in range(first, last + 1):
                            anchor = begin if pos == first else end if pos == last else None
                            fwd, bwd = forward[side][pos], backward[side][pos]
                            if anchor is None and mask_iou(fwd, bwd) < 0.60:
                                continue
                            index = pos + window.start
                            mask = anchor["mask"] if anchor else fwd & bwd
                            bbox = mask_box(mask)
                            if bbox is not None:
                                matched[view].setdefault(index, {}).setdefault(
                                    side, observation(rows, index, start, stop, bbox, anchor, begin["id"], end["id"]),
                                )
    return matched, reviewed, reviews


def propagate(shared, decode, image_size, mask, begin, end):
    state = shared.init_state()
    try:
        shared.add_new_mask(state, frame_idx=begin, obj_id=1, mask=mask)
        return {result[0]: decode(result, result[0], 1, image_size)
                for result in shared.propagate_in_video(
                    state, start_frame_idx=begin, max_frame_num_to_track=abs(end - begin),
                    reverse=end < begin,
                )}
    finally:
        shared.reset_state(state)


def observation(rows, index, start, stop, bbox, anchor, first_id, last_id):
    sample = rows[index]
    direct = anchor is not None
    candidate = anchor["id"] if direct else f"tam:{rows[start]['native_frame_id']}:{first_id}"
    return {
        "bbox_xyxy": bbox,
        "candidate_id": f"{sample['camera']}:{sample['native_frame_id']}:local:{candidate}",
        "last_observed_timestamp_ns": rows[index if direct else start]["source_timestamp_ns"],
        "local_review": {
            "source": "sam_qwen" if direct else "bidirectional_tam",
            "anchors": [{"source_frame_id": rows[position]["native_frame_id"],
                         "timestamp_ns": rows[position]["source_timestamp_ns"],
                         "candidate_id": candidate_id}
                        for position, candidate_id in ((start, first_id), (stop, last_id))],
        },
    }
