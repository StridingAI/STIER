import argparse
from pathlib import Path

from stier.pipeline import run


def main():
    parser = argparse.ArgumentParser(description="Reconstruct the wearer's hands from stereo video.")
    parser.add_argument("--sequence", type=Path, required=True, help="Stereo sequence JSON")
    parser.add_argument("--runtime", type=Path, default=Path(__file__).parent / "examples/models.json",
                        help="Model paths (default: examples/models.json)")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--secondary-view", action="store_true",
                        help="Try calibrated HaWoR recovery from the secondary view")
    args = parser.parse_args()
    run(args.sequence, args.runtime, args.output, secondary_view=args.secondary_view)


if __name__ == "__main__":
    main()
