"""Program entry point for the Spotify Song Similarity Network."""

import argparse

from cli import start_cli


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Explore a song similarity network from a Spotify tracks CSV."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=None,
        help="Optional path to a Spotify tracks CSV file. If omitted, KaggleHub is used.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=20000,
        help="Maximum number of CSV rows to load. Default: 20000.",
    )
    parser.add_argument(
        "--popularity-tolerance",
        type=int,
        default=8,
        help="Maximum popularity gap for song similarity edges. Default: 8.",
    )
    parser.add_argument(
        "--feature-tolerance",
        type=float,
        default=0.65,
        help="Maximum audio-feature distance for song similarity edges. Default: 0.65.",
    )
    parser.add_argument(
        "--max-neighbors",
        type=int,
        default=8,
        help="Maximum new similarity links per song. Default: 8.",
    )
    return parser.parse_args()


def main():
    """Run the Spotify song similarity CLI."""
    args = parse_args()
    start_cli(
        args.csv_path,
        max_rows=args.max_rows,
        popularity_tolerance=args.popularity_tolerance,
        feature_tolerance=args.feature_tolerance,
        max_neighbors=args.max_neighbors,
    )


if __name__ == "__main__":
    main()
