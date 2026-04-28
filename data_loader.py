"""CSV loading and graph-building utilities."""

import csv
from pathlib import Path


KAGGLE_DATASET = "maharshipandya/-spotify-tracks-dataset"
REQUIRED_COLUMNS = {"artists", "track_name", "track_genre", "popularity"}
AUDIO_FEATURE_COLUMNS = [
    "danceability",
    "energy",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]


def normalize_artist_name(artist_name):
    """Normalize one artist name by trimming spaces and using title case."""
    if artist_name is None:
        return ""
    return " ".join(str(artist_name).strip().title().split())


def clean_artists(artists_text):
    """Split an artists cell into a clean list of normalized artist names."""
    if artists_text is None:
        return []
    artists = []
    for artist_name in str(artists_text).split(","):
        cleaned_name = normalize_artist_name(artist_name)
        if cleaned_name:
            artists.append(cleaned_name)
    return artists


def download_kaggle_dataset():
    """Download the Spotify tracks dataset with KaggleHub and return its path."""
    try:
        import kagglehub
    except ImportError as error:
        raise ImportError(
            "kagglehub is required to download the dataset. "
            "Install it with: pip install kagglehub"
        ) from error

    return Path(kagglehub.dataset_download(KAGGLE_DATASET))


def find_csv_file(dataset_path):
    """Find the largest CSV file inside a downloaded Kaggle dataset folder."""
    dataset_folder = Path(dataset_path)
    csv_files = list(dataset_folder.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in {dataset_folder}")
    return max(csv_files, key=lambda path: path.stat().st_size)


def get_kaggle_csv_path():
    """Download the Kaggle dataset and return the path to its CSV file."""
    dataset_path = download_kaggle_dataset()
    return find_csv_file(dataset_path)


def load_tracks(csv_path, max_rows=5000):
    """Load tracks from a CSV path and return cleaned dictionaries."""
    tracks = []
    with open(csv_path, newline="", encoding="utf-8") as csv_file:
        tracks = load_tracks_from_file(csv_file, max_rows=max_rows)
    return tracks


def load_tracks_from_file(csv_file, max_rows=5000):
    """Load tracks from an open CSV file object and return cleaned dictionaries."""
    tracks = []
    reader = csv.DictReader(csv_file)
    if reader.fieldnames is None:
        raise ValueError("CSV file is empty or missing a header row.")

    missing_columns = REQUIRED_COLUMNS.difference(reader.fieldnames)
    if missing_columns:
        missing_text = ", ".join(sorted(missing_columns))
        raise ValueError(f"CSV file is missing required columns: {missing_text}")

    for row_number, row in enumerate(reader):
        if row_number >= max_rows:
            break
        tracks.append(
            {
                "track_id": row.get("track_id", "").strip(),
                "artists": clean_artists(row.get("artists", "")),
                "artist_text": row.get("artists", "").strip(),
                "album_name": row.get("album_name", "").strip(),
                "track_name": row.get("track_name", "").strip(),
                "track_genre": row.get("track_genre", "").strip().lower(),
                "popularity": parse_popularity(row.get("popularity")),
                "duration_ms": parse_float(row.get("duration_ms")),
                "danceability": parse_float(row.get("danceability")),
                "energy": parse_float(row.get("energy")),
                "speechiness": parse_float(row.get("speechiness")),
                "acousticness": parse_float(row.get("acousticness")),
                "instrumentalness": parse_float(row.get("instrumentalness")),
                "liveness": parse_float(row.get("liveness")),
                "valence": parse_float(row.get("valence")),
                "tempo": parse_float(row.get("tempo")),
            }
        )
    return tracks


def parse_popularity(value):
    """Convert popularity values to integers, defaulting invalid values to zero."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def parse_float(value):
    """Convert numeric values to floats, defaulting invalid values to zero."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def filter_tracks(tracks, genre=None, minimum_popularity=None):
    """Filter cleaned track dictionaries by genre and minimum popularity."""
    filtered_tracks = []
    genre_filter = genre.strip().lower() if genre else None

    for track in tracks:
        if genre_filter and track["track_genre"] != genre_filter:
            continue
        if minimum_popularity is not None and track["popularity"] < minimum_popularity:
            continue
        filtered_tracks.append(track)

    return filtered_tracks


def artists_from_tracks(tracks):
    """Return sorted unique artists from a list of cleaned tracks."""
    artists = set()
    for track in tracks:
        artists.update(track.get("artists", []))
    return sorted(artists)
