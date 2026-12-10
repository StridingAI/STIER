"""Track Qwen-selected hands with EfficientTAM."""

import time

import numpy as np

from .selection import parse_selection


def mask_iou(first, second):
    union = np.count_nonzero(first | second)
    return np.count_nonzero(first & second) / union if union else 0.0


def associate_mask(mask, candidates, minimum, margin, *, ignore_duplicates=False):
    scores = sorted(
        (
            (mask_iou(mask, candidate["mask"]), index)
            for index, candidate in enumerate(candidates)
        ),
        reverse=True,
    )
    if not scores or scores[0][0] < minimum:
        return None
    best = scores[0][1]
    for score, index in scores[1:]:
        if scores[0][0] - score >= margin:
            break
        if (
            not ignore_duplicates
            or mask_iou(candidates[best]["mask"], candidates[index]["mask"]) < 0.9
        ):
            return None
    return candidates[best]["id"]


def decode_target(result, index, native_id, image_size):
    import torch  # Native GPU execution only; policy tests run without torch.

    frame, ids, logits = result
    if (
        frame != index
        or list(ids) != [native_id]
        or tuple(logits.shape) != (1, 1, *image_size)
    ):
        raise ValueError(
            "EfficientTAM changed source frame, object identity or mask dimensions"
        )
    if not torch.isfinite(logits).all():
        raise ValueError("Nonfinite EfficientTAM logits")
    return (logits[0, 0] > 0).cpu().numpy()


def track_selected_sequence(
    model,
    frames,
    samples,
    detect,
    review,
    *,
    image_size,
    decode=decode_target,
    association_iou=0.3,
    association_margin=0.15,
):
    """Propagate accepted masks and request review when their assignments become ambiguous."""
    if (
        model.max_cond_frames_in_attn != 2
        or not model.add_all_frames_to_correct_as_cond
    ):
        raise ValueError("EfficientTAM must retain two conditioning frames")
    keys = [
        (s["camera"], s["source_frame_id"], s["source_timestamp_ns"]) for s in samples
    ]
    if (
        any(
            not isinstance(k[0], str)
            or not isinstance(k[1], str)
            or not k[1]
            or type(k[2]) is not int
            for k in keys
        )
        or len(set(keys)) != len(keys)
        or len({k[0] for k in keys}) != 1
        or any(a[2] >= b[2] for a, b in zip(keys, keys[1:]))
    ):
        raise ValueError("Require one ordered, unique, source-bound camera sequence")
    active = {}
    slots = {}
    native_id = 0
    last_detection = None
    last_review = None
    unaccepted = []
    initial_pair_checked = False
    pending_reassignment = {}
    reassignment_review_at = None
    totals = dict(
        detection_seconds=0.0,
        review_seconds=0.0,
        propagation_seconds=0.0,
        initialization_seconds=0.0,
        correction_seconds=0.0,
        review_calls=0,
        propagated_object_frames=0,
        initialized_targets=0,
        state_initializations=0,
        loader_drain_seconds=0.0,
    )

    def close_stream(target):
        if target["stream"] is not None:
            target["stream"].close()
            target["stream"] = None

    def drop(side):
        target = active.pop(side)
        close_stream(target)
        model.reset_state(target["state"])

    def prompt(target, mask, index):
        close_stream(target)
        tick = time.perf_counter()
        result = model.add_new_mask(
            target["state"], frame_idx=index, obj_id=target["native_id"], mask=mask
        )
        target["mask"] = decode(result, index, target["native_id"], image_size)
        totals["correction_seconds"] += time.perf_counter() - tick

    def correct(side, chosen, confirmation):
        target = active[side]
        mask = lookup[chosen]["mask"]
        prompt(target, mask, index)
        target["last_observed"] = timestamp
        target["observation_mask"] = mask
        event["actions"].append(
            dict(
                side=side,
                candidate_id=chosen,
                native_id=target["native_id"],
                action="correct_confirmed_target",
                confirmation=confirmation,
            )
        )

    try:
        for index, sample in enumerate(samples):
            timestamp = sample["source_timestamp_ns"]
            event = dict(
                source_frame_id=sample["source_frame_id"],
                source_timestamp_ns=timestamp,
                raw_candidate_ids=[],
                raw_review_output=None,
                parsed_selection=None,
                review_valid=None,
                actions=[],
                gaps={},
            )
            for side, target in active.items():
                tick = time.perf_counter()
                if target["stream"] is None:
                    target["stream"] = model.propagate_in_video(
                        target["state"],
                        start_frame_idx=index,
                        max_frame_num_to_track=len(samples) - 1 - index,
                    )
                try:
                    result = next(target["stream"])
                except StopIteration as exc:
                    raise ValueError(
                        "EfficientTAM ended before the requested source frame"
                    ) from exc
                target["mask"] = decode(result, index, target["native_id"], image_size)
                totals["propagation_seconds"] += time.perf_counter() - tick
                totals["propagated_object_frames"] += 1

            if last_detection is None or timestamp - last_detection >= 250_000_000:
                last_detection = timestamp
                tick = time.perf_counter()
                candidates = detect(sample)
                totals["detection_seconds"] += time.perf_counter() - tick
                ids = [c["id"] for c in candidates]
                if (
                    any(not isinstance(i, str) for i in ids)
                    or len(set(ids)) != len(ids)
                    or any(
                        not isinstance(c["mask"], np.ndarray)
                        or c["mask"].dtype != np.bool_
                        or c["mask"].shape != image_size
                        for c in candidates
                    )
                ):
                    raise ValueError("Invalid complete raw SAM candidate package")
                event["raw_candidate_ids"] = ids
                lookup = {c["id"]: c for c in candidates}
                matches = {}
                for side, target in active.items():
                    chosen = associate_mask(
                        target["mask"],
                        candidates,
                        association_iou,
                        association_margin,
                        ignore_duplicates=True,
                    )
                    if chosen is not None:
                        matches[side] = chosen
                matches = {
                    side: chosen
                    for side, chosen in matches.items()
                    if all(
                        other == side
                        or (
                            chosen != rival
                            and (
                                mask_iou(lookup[chosen]["mask"], lookup[rival]["mask"])
                                < 0.9
                            )
                        )
                        for other, rival in matches.items()
                    )
                }
                ambiguous = set()
                for side, target in active.items():
                    chosen = matches.get(side)
                    overlapping = {
                        c["id"]
                        for c in candidates
                        if mask_iou(target["mask"], c["mask"]) >= association_iou
                    }
                    anchor = associate_mask(
                        target["observation_mask"],
                        candidates,
                        association_iou,
                        association_margin,
                        ignore_duplicates=True,
                    )
                    if (chosen is None and overlapping) or (
                        chosen is not None
                        and anchor is not None
                        and mask_iou(lookup[chosen]["mask"], lookup[anchor]["mask"])
                        < 0.9
                    ):
                        ambiguous.add(side)
                matches = {
                    side: chosen
                    for side, chosen in matches.items()
                    if side not in ambiguous
                }
                unmatched = [
                    candidate
                    for candidate in candidates
                    if not any(
                        mask_iou(candidate["mask"], lookup[chosen]["mask"]) >= 0.9
                        for chosen in matches.values()
                    )
                ]
                cached = [
                    associate_mask(
                        mask,
                        unmatched,
                        association_iou,
                        association_margin,
                        ignore_duplicates=True,
                    )
                    for mask in unaccepted
                ]
                new_candidate = any(cached.count(c["id"]) != 1 for c in unmatched)
                reason = None
                if ambiguous:
                    reason = "selected_target_association_conflict"
                elif pending_reassignment and candidates:
                    reason = "confirm_side_reassignment"
                elif unmatched and not active and last_review is None:
                    reason = "initial_selection"
                elif len(matches) == 2 and not initial_pair_checked:
                    reason = "confirm_initial_pair"
                elif unmatched and set(active) - matches.keys():
                    reason = "selected_target_unmatched"
                elif (
                    unmatched
                    and len(matches) < 2
                    and (
                        new_candidate
                        or last_review is None
                        or timestamp - last_review >= 2_000_000_000
                    )
                ):
                    reason = "unresolved_side_candidate"
                reliable = reason is None
                event["review_trigger"] = reason
                needs_review = bool(candidates) and not reliable
                # At initialization a nonempty candidate set is necessarily unexplained.
                if needs_review:
                    tick = time.perf_counter()
                    response = review(sample, candidates)
                    raw = response["raw_output"]
                    totals["review_seconds"] += time.perf_counter() - tick
                    totals["review_calls"] += 1
                    selected, valid = parse_selection(raw, ids)
                    if (
                        valid
                        and selected["left"] is not None
                        and selected["right"] is not None
                    ):
                        if (
                            mask_iou(
                                lookup[selected["left"]]["mask"],
                                lookup[selected["right"]]["mask"],
                            )
                            >= 0.9
                        ):
                            valid = False
                            event["review_rejection_reason"] = (
                                "selected_masks_duplicate_iou"
                            )
                    event.update(
                        raw_review_output=raw,
                        parsed_selection=selected,
                        review_valid=valid,
                        review_metrics=response["metrics"],
                    )
                    # A joint reply can seed an unresolved side without replacing a supported incumbent.
                    applied = dict(selected) if valid else {}
                    swapped = set()
                    if (
                        valid
                        and all(selected.values())
                        and all(
                            np.any(lookup[chosen]["mask"])
                            for chosen in selected.values()
                        )
                    ):
                        for side, chosen in matches.items():
                            rival = "right" if side == "left" else "left"
                            if (
                                mask_iou(
                                    lookup[chosen]["mask"],
                                    lookup[selected[rival]]["mask"],
                                )
                                >= 0.9
                            ):
                                swapped.add(side)
                    proposed_masks = (
                        {
                            side: lookup[chosen]["mask"]
                            for side, chosen in selected.items()
                        }
                        if swapped
                        else {}
                    )
                    acquiring_pair = (
                        not initial_pair_checked and len(matches) == len(active) == 1
                    )
                    repeated = (
                        reassignment_review_at is not None
                        and timestamp - reassignment_review_at <= 500_000_000
                        and all(
                            side in pending_reassignment
                            and mask_iou(mask, pending_reassignment[side])
                            >= association_iou
                            for side, mask in proposed_masks.items()
                        )
                    )
                    confirmed = bool(swapped) and (acquiring_pair or repeated)
                    pending_reassignment = {} if confirmed else proposed_masks
                    reassignment_review_at = timestamp if pending_reassignment else None
                    if valid and len(matches) == 2:
                        initial_pair_checked = True
                    if confirmed:
                        for side in swapped:
                            del matches[side]
                        event["side_reassignment_confirmed"] = sorted(swapped)
                        event["side_reassignment_evidence"] = (
                            "initial_reacquisition"
                            if acquiring_pair
                            else "repeated_joint_review"
                        )
                    for side, chosen in matches.items():
                        rival = "right" if side == "left" else "left"
                        proposed = applied.get(rival)
                        if (
                            proposed is not None
                            and mask_iou(
                                lookup[chosen]["mask"], lookup[proposed]["mask"]
                            )
                            >= 0.9
                        ):
                            applied[rival] = None
                        applied[side] = chosen
                    if valid:
                        last_review = timestamp
                        unaccepted = [
                            candidate["mask"]
                            for candidate in candidates
                            if not any(
                                chosen is not None
                                and mask_iou(candidate["mask"], lookup[chosen]["mask"])
                                >= 0.9
                                for chosen in applied.values()
                            )
                        ]
                    event["applied_selection"] = applied
                    selected = applied
                    if not valid:
                        for side in list(active):
                            if side in matches:
                                correct(
                                    side,
                                    matches[side],
                                    "unique_geometry_from_confirmed_target",
                                )
                            else:
                                drop(side)
                                event["gaps"][side] = "invalid_joint_review"
                    else:
                        last_review = timestamp
                        for side in ("left", "right"):
                            chosen = selected[side]
                            if chosen is None or not np.any(lookup[chosen]["mask"]):
                                if side in active:
                                    drop(side)
                                event["gaps"][side] = "not_accepted_this_review"
                                continue
                            if side in active and matches.get(side) == chosen:
                                correct(
                                    side,
                                    chosen,
                                    "unique_geometry_from_confirmed_target",
                                )
                                continue
                            else:
                                if side in active:
                                    drop(side)
                                native_id += 1
                                tick = time.perf_counter()
                                if side in slots:
                                    state = slots[side]
                                else:
                                    state = model.init_state(
                                        str(frames),
                                        offload_video_to_cpu=True,
                                        offload_state_to_cpu=False,
                                        async_loading_frames=False,
                                    )
                                    totals["state_initializations"] += 1
                                totals["initialization_seconds"] += (
                                    time.perf_counter() - tick
                                )
                                target = dict(
                                    state=state,
                                    native_id=native_id,
                                    stream=None,
                                    mask=None,
                                    empty_since=None,
                                    last_observed=timestamp,
                                )
                                active[side] = target
                                totals["initialized_targets"] += 1
                                action = "initialize_fresh_memory"
                            prompt(target, lookup[chosen]["mask"], index)
                            target["observation_mask"] = lookup[chosen]["mask"]
                            target["last_observed"] = timestamp
                            event["actions"].append(
                                dict(
                                    side=side,
                                    candidate_id=chosen,
                                    native_id=target["native_id"],
                                    action=action,
                                    confirmation="joint_vlm",
                                )
                            )
                elif reliable:
                    for side, chosen in matches.items():
                        correct(side, chosen, "unique_geometry_from_confirmed_target")

            accepted = {}
            for side, target in list(active.items()):
                if np.any(target["mask"]):
                    target["empty_since"] = None
                elif target["empty_since"] is None:
                    target["empty_since"] = timestamp
                reason = None
                if (
                    target["empty_since"] is not None
                    and timestamp - target["empty_since"] >= 500_000_000
                ):
                    reason = "continuous_empty_mask_expired"
                elif timestamp - target["last_observed"] >= 1_000_000_000:
                    reason = "reliable_observation_expired"
                if reason:
                    drop(side)
                    event["gaps"][side] = reason
                elif np.any(target["mask"]):
                    accepted[side] = dict(
                        mask=target["mask"].copy(),
                        native_id=target["native_id"],
                        last_observed_timestamp_ns=target["last_observed"],
                    )
                else:
                    event["gaps"][side] = "empty_tracker_observation"
            if (
                len(accepted) == 2
                and mask_iou(accepted["left"]["mask"], accepted["right"]["mask"]) >= 0.9
            ):
                accepted.clear()
                event["gaps"].update(
                    left="duplicate_tracker_observation",
                    right="duplicate_tracker_observation",
                )
            event.update(
                active_targets=len(active),
                accepted_sides=list(accepted),
                timing=dict(totals),
            )
            for side in ("left", "right"):
                if side not in accepted:
                    event["gaps"].setdefault(side, "no_confirmed_target")
            yield sample, accepted, event
    finally:
        for side in list(active):
            drop(side)
