"""Track-level stereo correspondence and multi-frame wearer-side review."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np

from .input import SYNC_NS
from .local_review import EPIPOLAR_LIMIT, SIDES, VIEWS


@dataclass(frozen=True)
class Match:
    index: int
    sides: tuple
    writable: tuple


def stereo_frames(tracks, stereo):
    for index, (first, second) in enumerate(zip(*(tracks[v]["records"] for v in VIEWS), strict=True)):
        if abs(first["timestamp_ns"] - second["timestamp_ns"]) > SYNC_NS:
            continue
        p, s = first["hands"], second["hands"]
        errors = {
            (a, b): stereo.error(p[a]["bbox_xyxy"], s[b]["bbox_xyxy"])
            for a, b in product(SIDES, repeat=2) if p[a] is not None and s[b] is not None
        }
        yield index, (p, s), errors


def track_key(view, side, hand):
    return view, side, hand["physical_track_id"], hand["owner_epoch_id"]


def persistent(tracks, indices, opportunities):
    rows = tracks["primary"]["records"]
    span = rows[indices[-1]]["timestamp_ns"] - rows[indices[0]]["timestamp_ns"]
    return len(indices) >= 9 and 3 * len(indices) >= 2 * opportunities and span >= 250_000_000


def track_bindings(tracks, stereo, *, disagreement):
    """Group persistent stereo pairs and require unique matches for changes."""
    support = defaultdict(list)
    opportunities = Counter()
    for index, (p, s), errors in stereo_frames(tracks, stereo):
        counts = tuple(sum(hand is not None for hand in hands.values()) for hands in (p, s))
        if disagreement and counts == (2, 2):
            continue
        for (a, b), err in errors.items():
            if (a != b) != disagreement:
                continue
            key = tuple(track_key(view, side, hand)
                        for view, side, hand in zip(VIEWS, (a, b), (p[a], s[b]), strict=True))
            opportunities[key] += 1
            alternatives = [value for (u, v), value in errors.items()
                            if (u == a and v != b) or (v == b and u != a)]
            if err <= EPIPOLAR_LIMIT and (not disagreement or
                                          all(value > EPIPOLAR_LIMIT for value in alternatives)):
                writable = (
                    (p[b] is None or counts[1] == 1)
                    and all(value > EPIPOLAR_LIMIT for (u, _), value in errors.items() if u == b),
                    (s[a] is None or counts[0] == 1)
                    and all(value > EPIPOLAR_LIMIT for (_, v), value in errors.items() if v == a),
                )
                support[key].append(Match(index, (a, b), writable))
    neighbors = defaultdict(set)
    accepted = {}
    for key, matches in support.items():
        if persistent(tracks, [match.index for match in matches], opportunities[key]):
            accepted[key] = matches
            a, b = key
            neighbors[a].add(b)
            neighbors[b].add(a)

    groups = []
    for key in accepted:
        if not neighbors[key[0]]:
            continue
        component = {key[0]}
        frontier = [key[0]]
        while frontier:
            remaining = neighbors[frontier.pop()] - component
            component.update(remaining)
            frontier.extend(remaining)
        matches = [match for (a, b), rows in accepted.items()
                   if a in component and b in component for match in rows]
        for node in component:
            neighbors[node].clear()
        groups.append(sorted(matches, key=lambda match: match.index))
    return groups


def unique_matching(errors):
    pairs = [pair for pair, error in errors.items() if error <= EPIPOLAR_LIMIT]
    full = [
        ((SIDES[0], a), (SIDES[1], b))
        for a, b in (SIDES, SIDES[::-1])
        if (SIDES[0], a) in pairs and (SIDES[1], b) in pairs
    ]
    if len(full) == 1:
        return full[0]
    return tuple(pairs) if len(pairs) == 1 else ()


def temporal_evidence(tracks, stereo):
    """Find unique same-side anchors and persistent two-hand crossing assignments."""
    aligned, crossed = defaultdict(list), defaultdict(list)
    pair_opportunities, dense_opportunities = Counter(), Counter()
    for index, (p, s), errors in stereo_frames(tracks, stereo):
        keys = {(a, b): (track_key(VIEWS[0], a, p[a]), track_key(VIEWS[1], b, s[b]))
                for a, b in errors}
        pair_opportunities.update(key for (a, b), key in keys.items() if a == b)
        matching = unique_matching(errors)
        for a, b in matching:
            if a == b:
                aligned[keys[a, b]].append(index)
        if len(errors) != 4:
            continue
        key = tuple(keys[a, b] for a, b in zip(SIDES, reversed(SIDES), strict=True))
        dense_opportunities[key] += 1
        if len(matching) == 2 and all(a != b for a, b in matching):
            crossed[key].append(index)
    anchors = defaultdict(list)
    for key, indices in aligned.items():
        if persistent(tracks, indices, pair_opportunities[key]):
            for node in key:
                anchors[node].extend(indices)
    dense = [indices for key, indices in crossed.items()
             if persistent(tracks, indices, dense_opportunities[key])]
    return anchors, sorted(dense, key=lambda indices: indices[0])


def anchored_side(tracks, matches, anchors):
    indices = {match.index for match in matches}
    sides = set()
    for match in matches:
        for view, side in zip(VIEWS, match.sides, strict=True):
            row = tracks[view]["records"][match.index]
            node = track_key(view, side, row["hands"][side])
            if any(index not in indices for index in anchors.get(node, ())):
                sides.add(side)
    return next(iter(sides)) if len(sides) == 1 else None


def swap_pair(tracks, indices, view):
    """Commit complementary assignments together without discarding an occupied track."""
    for index in indices:
        row = tracks[view]["records"][index]
        row["hands"] = {side: relabeled(row["hands"][previous], side)
                        for side, previous in zip(SIDES, reversed(SIDES), strict=True)}
    return {view: 2 * len(indices)}


def relabeled(hand, side):
    return {**hand, "owner_epoch_id": f"stereo_review:{side}:{hand['owner_epoch_id']}"}


def review_packets(matches):
    sampled = [matches[i] for i in np.linspace(0, len(matches) - 1, 9, dtype=int)]
    return [sampled[offset::3] for offset in range(3)]


def confirmation_packets(matches, initial):
    used = {match.index for packet in initial for match in packet}
    fresh = [match for match in matches if match.index not in used]
    return review_packets(fresh) if len(fresh) >= 9 else []


def two_votes(decisions):
    return next((side for side, count in Counter(decisions).items()
                 if side is not None and count >= 2), None)


def agreed_side(decisions, confirmation=()):
    side = two_votes(decisions)
    if side is not None and (
        all(vote in (None, side) for vote in decisions) or side == two_votes(confirmation)
    ):
        return side
    return None


def single_hand_view(tracks, matches):
    for index, (view, other) in enumerate((VIEWS, VIEWS[::-1])):
        if all(sum(hand is not None for hand in tracks[view]["records"][match.index]["hands"].values()) == 1
               and all(tracks[other]["records"][match.index]["hands"].values()) for match in matches):
            return index
    return None


def witness_frames(matches, packets):
    used = {m.index for packet in packets for m in packet}
    fresh = [m for m in matches if m.index not in used]
    if len(fresh) < 3:
        return []
    return [fresh[i] for i in np.linspace(0, len(fresh) - 1, 3, dtype=int)]


def agree_with_witness(incumbent, decisions, confirmation, witness):
    if (incumbent in decisions and incumbent in confirmation
            and len(witness) == 3 and all(vote == incumbent for vote in witness)):
        return incumbent
    return None


def apply_side(tracks, matches, side):
    changes = Counter()
    for match in matches:
        for view, previous, writable in zip(VIEWS, match.sides, match.writable, strict=True):
            if previous == side or not writable:
                continue
            hands = tracks[view]["records"][match.index]["hands"]
            hand = hands[previous]
            hands[side] = relabeled(hand, side)
            hands[previous] = None
            changes[view] += 1
    return dict(changes)
