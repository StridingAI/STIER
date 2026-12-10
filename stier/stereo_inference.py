"""Qwen wearer-side review of geometrically matched stereo tracks."""

from collections import Counter
from pathlib import Path

from .local_review import SIDES, VIEWS
from .qwen_input import infer_upright, upright_image
from .sam import file_sha256
from .selection import SYSTEM, infer_joint, joint_images, parse_selection
from .stereo_review import (
    Match, agree_with_witness, agreed_side, anchored_side, apply_side,
    confirmation_packets, review_packets, single_hand_view, swap_pair,
    temporal_evidence, track_bindings, two_votes, witness_frames,
)

PROMPT = (
    "Review one physical hand track called H1 across a synchronized stereo sequence from a head-mounted rig. "
    "The red boxes identify the same hand in all examples. At each time, cameras A and B show two views "
    "of the same moment; for each view you see a full image followed by an enlarged crop. "
    "Decide whether H1 is the camera wearer's anatomical LEFT or RIGHT hand across the sequence. "
    "Use the shape and orientation of the thumb, palm or back of the hand, and any connected forearm in "
    "the clearest frames. Do not infer handedness from which side of an image it appears on. "
    "These images have not been mirrored. If the hand is not the wearer's or the side is unclear, use null for both. "
    'Return only {"left":"H1","right":null} or {"left":null,"right":"H1"} or {"left":null,"right":null}.'
)


PAIR_PROMPT = (
    "These synchronized views show two tracked hands. A candidate named H1 is the same "
    "physical hand in every image, and H2 is the other hand. Each full image is followed "
    "by the labeled crops. Assign the wearer's anatomical left and right hand using the "
    "thumb, palm or back of the hand, and connected forearm across views. The image "
    "position is not handedness. You may leave a slot null if it is unclear or does "
    "not belong to the wearer. Return JSON only: "
    '{"left":"H1","right":"H2"} or {"left":"H2","right":"H1"}.'
)


def review_packet(model, processor, tracks, packet, number, *, both=False):
    import torch

    content = [{"type": "text", "text": PAIR_PROMPT if both else PROMPT}]
    frames = []
    for moment, match in enumerate(packet, 1):
        views = list(zip(VIEWS, match.sides, ("A", "B"), strict=True))
        if number % 3 == 1 or (number % 3 == 2 and moment % 2 == 0):
            views.reverse()
        for view, side, symbol in views:
            row = tracks[view]["records"][match.index]
            path = Path(row["frame_path"])
            sides = (side, next(s for s in SIDES if s != side)) if both else (side,)
            candidates = [{"id": f"H{i}", "box_xyxy": row["hands"][label]["bbox_xyxy"]}
                          for i, label in enumerate(sides, 1)]
            with upright_image(str(path), candidates, tracks[view].get("qwen_turns", 0)) as (image_path, boxes):
                images = joint_images({"image_path": image_path, "candidates": boxes}, mark_crops=True)
            crops = "H1 and H2 crops" if both else "H1 crop"
            content.append({"type": "text", "text": f"Time {moment}, camera {symbol}. Full image, then {crops}."})
            content.extend({"type": "image", "image": image} for image in images)
            frames.append({"view": view, "source_frame_id": row["source_frame_id"],
                           "timestamp_ns": row["timestamp_ns"], "image_sha256": file_sha256(path)})
    question = "Assign H1 and H2 to the wearer." if both else "What is H1?"
    content.append({"type": "text", "text": question + ' Return only JSON with keys "left" and "right".'})
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]
    inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_dict=True, return_tensors="pt").to(model.device)
    start = inputs["input_ids"].shape[1]
    if start > 8192:
        raise ValueError("Stereo sequence exceeds the frozen token budget")
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=48, do_sample=False)
    raw = processor.decode(output[0, start:], skip_special_tokens=True)
    selected, valid = parse_selection(raw, {"H1", "H2"} if both else {"H1"})
    if valid and both and set(selected.values()) != {"H1", "H2"}:
        valid = False
    side = next((side for side in SIDES if selected[side] == "H1"), None) if valid else None
    return {"frames": frames, "tokens": start, "raw": raw, "valid_json": valid, "side": side}


def review_witness(model, processor, tracks, matches, view_index):
    results = []
    view = VIEWS[view_index]
    for match in matches:
        row = tracks[view]["records"][match.index]
        hand = row["hands"][match.sides[view_index]]
        result = infer_upright(infer_joint, model, processor, {"image_path": row["frame_path"]},
                               [{"id": "H1", "box_xyxy": hand["bbox_xyxy"]}], tracks[view].get("qwen_turns", 0))
        raw = result["raw_output"]
        selected, valid = parse_selection(raw, {"H1"})
        side = next((side for side in SIDES if selected[side] == "H1"), None) if valid else None
        results.append({"view": view, "source_frame_id": row["source_frame_id"],
                        "image_sha256": result["image_sha256"], "raw": raw, "side": side})
    return results



def plan_review(tracks, stereo):
    conflicts = track_bindings(tracks, stereo, disagreement=True)
    anchors, dense = temporal_evidence(tracks, stereo)
    groups = [("conflict", matches) for matches in conflicts]
    groups.extend(("swap", [Match(i, (SIDES[0], SIDES[1]), (False, False)) for i in indices])
                  for indices in dense)
    return groups, anchors


def review_tracks(model, processor, tracks, groups, anchors):
    entries = []
    changes = Counter()
    pending = []
    for reason, matches in groups:
        both = reason == "swap"
        anchor = anchored_side(tracks, matches, anchors) if reason == "conflict" else None
        if both:
            other = [Match(m.index, m.sides[::-1], m.writable) for m in matches]
            first = anchored_side(tracks, matches, anchors)
            second = anchored_side(tracks, other, anchors)
            if first is not None and second is not None and first != second:
                anchor = first
        initial = review_packets(matches) if anchor is None else []
        packets = [review_packet(model, processor, tracks, packet, number, both=both)
                   for number, packet in enumerate(initial)]
        votes = [packet["side"] for packet in packets]
        extra_packets = (confirmation_packets(matches, initial)
                         if two_votes(votes) and agreed_side(votes) is None else [])
        confirmation = [review_packet(model, processor, tracks, packet, number, both=both)
                        for number, packet in enumerate(extra_packets, 3)]
        repeated = [packet["side"] for packet in confirmation]
        side = anchor or agreed_side(votes, repeated)
        witness = []
        if side is None and reason == "conflict" and repeated:
            index = single_hand_view(tracks, matches)
            if index is not None:
                incumbents = {match.sides[index] for match in matches}
                if len(incumbents) == 1:
                    incumbent = next(iter(incumbents))
                    if incumbent in votes and incumbent in repeated:
                        frames = witness_frames(matches, [*initial, *extra_packets])
                        witness = review_witness(model, processor, tracks, frames, index)
                        side = agree_with_witness(incumbent, votes, repeated, [r["side"] for r in witness])
        entry = {"trigger": reason, "stereo_pairs": len(matches), "incumbent_sides": matches[0].sides,
                 "decisions": packets, "confirmation": confirmation, "witness": witness,
                 "anchor": anchor, "consensus": side, "relabeled_frames": {}}
        entries.append(entry)
        if side is not None:
            pending.append((reason, matches, side, entry))
    for reason, matches, side, entry in pending:
        if reason == "swap":
            view = VIEWS[1] if side == SIDES[0] else VIEWS[0]
            moved = swap_pair(tracks, [m.index for m in matches], view)
        else:
            moved = apply_side(tracks, matches, side)
        entry["relabeled_frames"] = moved
        changes.update(moved)
    return entries, dict(changes)
