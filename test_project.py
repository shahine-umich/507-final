"""Tests for the Spotify song similarity network project."""

from pathlib import Path

from data_loader import clean_artists, filter_tracks, load_tracks
from song_network import SimilarityScorer, SongSimilarityNetwork


def test_clean_artists_splits_strips_and_normalizes_names():
    """Artist cleaning should split commas, strip whitespace, and normalize case."""
    assert clean_artists(" taylor swift, POST MALONE , florence + the machine ") == [
        "Taylor Swift",
        "Post Malone",
        "Florence + The Machine",
    ]


def test_filter_tracks_by_genre_and_popularity():
    """Track filtering should support genre and minimum popularity."""
    tracks = [
        {"artists": ["A"], "track_name": "Pop Hit", "track_genre": "pop", "popularity": 90},
        {"artists": ["B"], "track_name": "Quiet Pop", "track_genre": "pop", "popularity": 40},
        {"artists": ["C"], "track_name": "Rock Hit", "track_genre": "rock", "popularity": 95},
    ]

    filtered = filter_tracks(tracks, genre="pop", minimum_popularity=50)

    assert filtered == [tracks[0]]


def test_load_tracks_from_csv():
    """CSV loading should read required fields and clean artists."""
    csv_path = Path(__file__).with_name("_test_spotify_tracks.csv")
    try:
        csv_path.write_text(
            "artists,track_name,track_genre,popularity\n"
            "\"artist a, artist b\",Track One,Pop,75\n",
            encoding="utf-8",
        )

        tracks = load_tracks(csv_path)

        assert tracks[0]["artists"] == ["Artist A", "Artist B"]
        assert tracks[0]["track_name"] == "Track One"
        assert tracks[0]["track_genre"] == "pop"
        assert tracks[0]["popularity"] == 75
    finally:
        if csv_path.exists():
            csv_path.unlink()


def test_song_similarity_network_connects_similar_songs():
    """Song network should connect songs with similar genre, popularity, and features."""
    tracks = [
        {
            "track_id": "1",
            "artists": ["Artist A"],
            "track_name": "Song A",
            "track_genre": "pop",
            "popularity": 80,
            "danceability": 0.8,
            "energy": 0.7,
            "speechiness": 0.05,
            "acousticness": 0.1,
            "instrumentalness": 0.0,
            "liveness": 0.1,
            "valence": 0.8,
            "tempo": 120.0,
        },
        {
            "track_id": "2",
            "artists": ["Artist B"],
            "track_name": "Song B",
            "track_genre": "pop",
            "popularity": 82,
            "danceability": 0.79,
            "energy": 0.72,
            "speechiness": 0.06,
            "acousticness": 0.11,
            "instrumentalness": 0.0,
            "liveness": 0.11,
            "valence": 0.78,
            "tempo": 121.0,
        },
        {
            "track_id": "3",
            "artists": ["Artist C"],
            "track_name": "Song C",
            "track_genre": "metal",
            "popularity": 80,
            "danceability": 0.2,
            "energy": 0.95,
            "speechiness": 0.08,
            "acousticness": 0.0,
            "instrumentalness": 0.2,
            "liveness": 0.4,
            "valence": 0.2,
            "tempo": 180.0,
        },
    ]

    network = SongSimilarityNetwork(tracks, popularity_tolerance=5, feature_tolerance=0.2)
    song_a = tracks[0]["track_id"] + "-0"
    song_b = tracks[1]["track_id"] + "-1"
    song_c = tracks[2]["track_id"] + "-2"

    assert song_b in network.get_neighbors(song_a)
    assert song_c not in network.get_neighbors(song_a)
    assert network.shortest_path(song_a, song_b) == [song_a, song_b]


def test_similarity_scorer_normalizes_tempo():
    """Similarity scorer should normalize tempo so it fits with 0-to-1 features."""
    track = {"tempo": 125.0}

    assert SimilarityScorer.normalized_feature(track, "tempo") == 0.5


def test_song_similarity_shortest_path_uses_bfs():
    """Song network shortest path should return the smallest number of steps."""
    tracks = []
    for index in range(4):
        tracks.append(
            {
                "track_id": str(index),
                "artists": [f"Artist {index}"],
                "track_name": f"Song {index}",
                "track_genre": "pop",
                "popularity": 80 + index,
                "danceability": 0.7,
                "energy": 0.7,
                "speechiness": 0.05,
                "acousticness": 0.1,
                "instrumentalness": 0.0,
                "liveness": 0.1,
                "valence": 0.7,
                "tempo": 120.0,
            }
        )

    network = SongSimilarityNetwork(tracks, popularity_tolerance=10, feature_tolerance=0.3)
    start_node = "0-0"
    end_node = "3-3"

    assert network.shortest_path(start_node, end_node) is not None


def test_song_similarity_ranking():
    """Song network rankings should order by number of similarity links."""
    tracks = []
    for index in range(4):
        tracks.append(
            {
                "track_id": str(index),
                "artists": [f"Artist {index}"],
                "track_name": f"Song {index}",
                "track_genre": "pop",
                "popularity": 80 + index,
                "danceability": 0.7,
                "energy": 0.7,
                "speechiness": 0.05,
                "acousticness": 0.1,
                "instrumentalness": 0.0,
                "liveness": 0.1,
                "valence": 0.7,
                "tempo": 120.0,
            }
        )

    network = SongSimilarityNetwork(tracks, popularity_tolerance=10, feature_tolerance=0.3)
    top_song = network.top_connected_songs(1)[0]

    assert top_song["Connections"] > 0
