from __future__ import annotations
from typing import Any


VIEWS = ("camera2", "camera3")


def completion_identity_hand(
    timeline: dict[str, Any], completion: dict[str, Any], frame_index: int, side: str
) -> dict[str, Any]:
    """Carry bounded, track-supported completion identity to reconstruction."""
    records = completion["records"]
    hand = dict(records[frame_index]["hands"][side])
    hand.pop("completion_identity_context", None)
    if hand.get("bbox_delivery_state") != "track_preserving_completion":
        return hand
    parents = hand.get("completion_parent_frames")
    gap_id = hand.get("completion_gap_id")
    if (not isinstance(parents, list) or len(parents) != 2
            or any(type(index) is not int for index in parents)
            or not 0 <= parents[0] < frame_index < parents[1] < len(records)
            or not isinstance(gap_id, str) or not gap_id
            or hand.get("owner") != "wearer" or hand.get("deliver_wearer_bbox") is not True):
        return hand
    source_records = timeline["records"]
    context = tuple(source_records[frame_index].get(key, timeline.get(key))
                    for key in ("episode_id", "slam_segment_id"))
    if not all(isinstance(value, str) and value for value in context):
        return hand
    for index in range(parents[0], parents[1] + 1):
        if tuple(source_records[index].get(key, timeline.get(key))
                 for key in ("episode_id", "slam_segment_id")) != context:
            return hand
    endpoints = [records[index]["hands"][side] for index in parents]
    if any(item.get("owner") != "wearer" or item.get("publish_wearer") is not True
           for item in endpoints):
        return hand
    persistent = hand.get("persistent_physical_track_ids") or {}
    supports = {}
    for view in VIEWS:
        track = persistent.get(view)
        if (not isinstance(track, str) or not track
                or (hand.get("physical_track_ids") or {}).get(view) != track
                or any((item.get("physical_track_ids") or {}).get(view) != track
                       for item in endpoints)):
            continue
        epochs = [(item.get("delivered_bboxes") or {}).get(view, {}).get("owner_epoch_id")
                  for item in endpoints]
        if epochs == [None, None]:
            epochs = [item.get("owner_epoch_id") for item in endpoints]
        if not isinstance(epochs[0], str) or not epochs[0] or epochs[0] != epochs[1]:
            continue
        supports[view] = {"physical_track_id": track, "owner_epoch_id": epochs[0]}
    if supports:
        hand["completion_identity_context"] = {
            "episode_id": context[0], "slam_segment_id": context[1], "side": side,
            "gap_id": gap_id, "parent_frames": list(parents), "support": supports,
        }
    return hand
