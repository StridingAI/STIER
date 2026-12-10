import argparse
import os
import subprocess
import sys
from pathlib import Path

from .input import prepare, read_json, write_json


def load_runtime(path: Path):
    runtime = read_json(path)
    for stage in runtime.values():
        for key, value in stage.items():
            stage[key] = os.path.abspath(path.parent / value)
    return runtime


def run(sequence: Path, runtime_file: Path, output: Path, *, secondary_view: bool = False):
    runtime_file = runtime_file.resolve()
    runtime = load_runtime(runtime_file)
    output = output.resolve()
    output.mkdir(parents=True)
    sequence_dir = output / "sequence"
    tracks = output / "tracks"
    reconstruction = output / "reconstruction"

    count = prepare(sequence, sequence_dir)
    print(f"Decoded {count} stereo frames", flush=True)
    for stage in ("frontend", "backend"):
        print(f"Running {stage}", flush=True)
        interpreter = runtime[stage].get("python", sys.executable)
        command = [interpreter, "-m", "stier.pipeline", stage, str(runtime_file),
                   str(sequence_dir), str(tracks), str(reconstruction)]
        if stage == "backend" and secondary_view:
            command.append("--secondary-view")
        subprocess.run(command, check=True, cwd=Path(__file__).resolve().parents[1])

    write_json(output / "run.json", {
        "sequence": str(sequence.resolve()),
        "stereo_frames": count,
        "tracks": "tracks",
        "reconstruction": "reconstruction",
    })


def worker():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("frontend", "backend"))
    parser.add_argument("runtime", type=Path)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("tracks", type=Path)
    parser.add_argument("reconstruction", type=Path)
    parser.add_argument("--secondary-view", action="store_true")
    args = parser.parse_args()
    runtime = load_runtime(args.runtime)[args.stage]
    if args.stage == "frontend":
        from .frontend import run as run_frontend

        run_frontend(args.sequence, args.tracks, runtime)
    else:
        from .backend import run as run_backend

        run_backend(args.sequence, args.tracks, args.reconstruction, runtime,
                    secondary_view=args.secondary_view)


if __name__ == "__main__":
    worker()
