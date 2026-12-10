import json
import subprocess
from fractions import Fraction
from pathlib import Path


SYNC_NS = 10_000_000


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def probe(video: Path):
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,time_base:frame=best_effort_timestamp",
            "-of", "json", str(video),
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    info = json.loads(result.stdout)
    stream = info["streams"][0]
    time_base = Fraction(stream["time_base"])
    timestamps = [
        round(int(frame["best_effort_timestamp"]) * time_base * 1_000_000_000)
        for frame in info["frames"]
    ]
    if not timestamps or any(a >= b for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError(f"Expected strictly increasing presentation timestamps in {video}")
    return (stream["width"], stream["height"]), timestamps


def decode(video: Path, directory: Path, count: int):
    directory.mkdir()
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-noautorotate", "-i", str(video),
            "-map", "0:v:0", "-vsync", "0", "-start_number", "0",
            "-threads", "1", str(directory / "%08d.png"),
        ],
        check=True,
    )
    if len(list(directory.glob("*.png"))) != count:
        raise ValueError(f"Decoded frame count differs from ffprobe for {video}")


def prepare(manifest: Path, output: Path):
    manifest = manifest.resolve()
    spec = read_json(manifest)
    camera = spec["camera"]
    for view in camera.values():
        view.setdefault("distortion_model", "pinhole")
    left_video = manifest.parent / spec["left"]
    right_video = manifest.parent / spec["right"]
    left_size, left_pts = probe(left_video)
    right_size, right_pts = probe(right_video)
    for view, size in (("primary", left_size), ("secondary", right_size)):
        expected = (camera[view]["width"], camera[view]["height"])
        if size != expected:
            raise ValueError(f"{view} video is {size}; calibration describes {expected}")

    left_times = [timestamp - left_pts[0] for timestamp in left_pts]
    right_times = [timestamp - right_pts[0] for timestamp in right_pts]
    if len(left_times) != len(right_times) or any(
        abs(left - right) > 1_000_000 for left, right in zip(left_times, right_times)
    ):
        raise ValueError("Stereo videos must have equal frame counts and share a frame clock")

    metadata = spec.get("frames")
    if metadata is not None and len(metadata) != len(left_times):
        raise ValueError("Per-frame metadata must cover both videos")
    metadata = metadata if metadata is not None else [{} for _ in left_times]

    frames = []
    for index, (left_time, right_time, source) in enumerate(
        zip(left_times, right_times, metadata)
    ):
        frame_id = str(source.get("source_frame_id", f"left:pts_ns:{left_pts[index]}"))
        timestamp = int(source.get("source_timestamp_ns", left_time))
        if frames and timestamp <= frames[-1]["source_timestamp_ns"]:
            raise ValueError("Source timestamps must be strictly increasing")
        source_views = source.get("camera_frames", {})
        left = source_views.get("camera2", {})
        right = source_views.get("camera3", {})
        left_timestamp = int(left.get("timestamp_ns", timestamp))
        right_timestamp = int(right.get("timestamp_ns", timestamp + right_time - left_time))
        if frames:
            previous = frames[-1]["camera_frames"]
            if (left_timestamp <= previous["camera2"]["timestamp_ns"]
                    or right_timestamp <= previous["camera3"]["timestamp_ns"]):
                raise ValueError(f"Capture timestamps must be strictly increasing in each view at frame {index}")
        if abs(left_timestamp - right_timestamp) > SYNC_NS:
            raise ValueError(
                f"Stereo capture timestamps at frame {index} differ by more than {SYNC_NS / 1e6:g} ms"
            )
        frame = {
            "episode_frame_index": index,
            "source_frame_id": frame_id,
            "source_timestamp_ns": timestamp,
            "slam_segment_id": source.get("slam_segment_id", "segment_0"),
            "pose": source.get("pose", {"valid": False}),
            "camera_frames": {
                "camera2": {
                    "source_frame_id": str(left.get("source_frame_id", frame_id)),
                    "timestamp_ns": left_timestamp,
                    "rgb_frame": str(output / "left" / f"{index:08d}.png"),
                },
                "camera3": {
                    "source_frame_id": str(right.get("source_frame_id", f"right:pts_ns:{right_pts[index]}")),
                    "timestamp_ns": right_timestamp,
                    "rgb_frame": str(output / "right" / f"{index:08d}.png"),
                },
            },
        }
        if "camera_to_world" in source:
            frame["camera_to_world"] = source["camera_to_world"]
        frames.append(frame)

    if len({frame["source_frame_id"] for frame in frames}) != len(frames):
        raise ValueError("Primary source frame identifiers must be unique")
    output.mkdir()
    decode(left_video, output / "left", len(frames))
    decode(right_video, output / "right", len(frames))
    episode = spec.get("sequence_id", manifest.parent.name)
    write_json(output / "stereo.json", {
        "episode_id": episode,
        "session_id": episode,
        "camera": camera,
        "frames": frames,
    })
    return len(frames)
