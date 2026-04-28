"""Streamlit app for the Spotify Song Similarity Network."""

from io import StringIO

import streamlit as st

from data_loader import (
    artists_from_tracks,
    filter_tracks,
    get_kaggle_csv_path,
    load_tracks,
    load_tracks_from_file,
)
from song_network import SongSimilarityNetwork


st.set_page_config(
    page_title="Spotify Song Similarity Network",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def load_kaggle_network(
    max_rows,
    popularity_tolerance,
    feature_tolerance,
    max_neighbors,
):
    """Download Spotify tracks with KaggleHub and build a song network."""
    csv_path = get_kaggle_csv_path()
    tracks = load_tracks(csv_path, max_rows=max_rows)
    network = SongSimilarityNetwork(
        tracks,
        popularity_tolerance=popularity_tolerance,
        feature_tolerance=feature_tolerance,
        max_neighbors=max_neighbors,
    )
    return network, tracks, str(csv_path)


def load_uploaded_tracks(uploaded_file, max_rows):
    """Load Spotify tracks from a Streamlit-uploaded CSV file."""
    text = uploaded_file.getvalue().decode("utf-8")
    return load_tracks_from_file(StringIO(text), max_rows=max_rows)


def build_uploaded_network(
    uploaded_file,
    max_rows,
    popularity_tolerance,
    feature_tolerance,
    max_neighbors,
):
    """Build a song network from an uploaded CSV."""
    tracks = load_uploaded_tracks(uploaded_file, max_rows=max_rows)
    network = SongSimilarityNetwork(
        tracks,
        popularity_tolerance=popularity_tolerance,
        feature_tolerance=feature_tolerance,
        max_neighbors=max_neighbors,
    )
    return network, tracks, uploaded_file.name


def find_song_options(network, query, limit=100):
    """Return song labels matching a search query."""
    labels = network.labels_to_ids()
    query = query.strip().lower()
    if not query:
        return list(labels)[:limit]
    return [label for label in labels if query in label.lower()][:limit]


def song_rows(songs):
    """Convert song dictionaries to display rows."""
    rows = []
    for song in songs:
        rows.append(
            {
                "Song": song["track_name"],
                "Artists": ", ".join(song["artists"]),
                "Genre": song["track_genre"],
                "Popularity": song["popularity"],
                "Danceability": round(song["danceability"], 3),
                "Energy": round(song["energy"], 3),
                "Valence": round(song["valence"], 3),
            }
        )
    return rows


def pick_song(network, key, label):
    """Render a searchable song picker and return the selected node ID."""
    query = st.text_input(f"Search {label}", key=f"{key}_query")
    options = find_song_options(network, query)
    if not options:
        st.warning("No matching songs found.")
        return None
    selected_label = st.selectbox(label, options, key=f"{key}_select")
    return network.labels_to_ids()[selected_label]


def show_similar_songs(network):
    """Render the similar-song search tab."""
    st.subheader("Find Similar Songs")
    node_id = pick_song(network, "similar", "Song")
    if node_id is None:
        return

    selected_song = network.nodes[node_id]
    st.write(
        f"Selected: **{selected_song['track_name']}** "
        f"by {', '.join(selected_song['artists'])}"
    )
    neighbors = network.similar_songs(node_id, limit=25)
    if neighbors:
        st.dataframe(song_rows(neighbors), use_container_width=True, hide_index=True)
    else:
        st.info("This song has no similarity connections with the current settings.")


def show_path_finder(network):
    """Render the shortest-path tab."""
    st.subheader("Shortest Song Similarity Path")
    col1, col2 = st.columns(2)
    with col1:
        start_node = pick_song(network, "start", "Start song")
    with col2:
        end_node = pick_song(network, "end", "End song")

    if st.button("Find Path") and start_node and end_node:
        path = network.shortest_path(start_node, end_node)
        if path:
            st.success(f"Path length: {len(path) - 1} step(s)")
            rows = song_rows([network.nodes[node_id] for node_id in path])
            st.dataframe(rows, use_container_width=True, hide_index=True)
        else:
            st.warning("No path found with the current network settings.")


def show_rankings(network):
    """Render the most-connected songs tab."""
    st.subheader("Most Connected Songs")
    limit = st.slider("Number of songs", min_value=5, max_value=100, value=25)
    rows = network.top_connected_songs(limit)
    for row in rows:
        row.pop("node_id")
    st.dataframe(rows, use_container_width=True, hide_index=True)


def show_filters(tracks):
    """Render the dataset filtering tab."""
    st.subheader("Filter Songs and Artists")
    genres = sorted({track["track_genre"] for track in tracks if track["track_genre"]})
    selected_genre = st.selectbox("Genre", ["All genres"] + genres)
    minimum_popularity = st.slider("Minimum popularity", 0, 100, 50)

    filtered_tracks = filter_tracks(
        tracks,
        genre=None if selected_genre == "All genres" else selected_genre,
        minimum_popularity=minimum_popularity,
    )
    filtered_artists = artists_from_tracks(filtered_tracks)

    st.write(
        f"{len(filtered_tracks):,} matching track(s), "
        f"{len(filtered_artists):,} matching artist(s)"
    )
    st.dataframe(song_rows(filtered_tracks[:200]), use_container_width=True, hide_index=True)


def show_genre_overview(tracks):
    """Render a genre summary tab."""
    st.subheader("Genre Overview")
    genre_counts = {}
    popularity_totals = {}
    for track in tracks:
        genre = track["track_genre"] or "unknown"
        genre_counts[genre] = genre_counts.get(genre, 0) + 1
        popularity_totals[genre] = popularity_totals.get(genre, 0) + track["popularity"]

    rows = []
    for genre, count in genre_counts.items():
        rows.append(
            {
                "Genre": genre,
                "Songs": count,
                "Average Popularity": round(popularity_totals[genre] / count, 2),
            }
        )
    rows.sort(key=lambda row: (-row["Songs"], row["Genre"]))
    st.dataframe(rows, use_container_width=True, hide_index=True)


def main():
    """Run the Streamlit application."""
    st.title("Spotify Song Similarity Network")
    st.caption(
        "Songs are connected when they share a genre and have similar popularity "
        "and Spotify audio features."
    )

    with st.sidebar:
        st.header("Dataset")
        source = st.radio("Source", ["KaggleHub dataset", "Upload CSV"])
        max_rows = st.slider("Rows to load", 1000, 114000, 20000, step=1000)
        st.header("Network Settings")
        popularity_tolerance = st.slider("Popularity tolerance", 1, 25, 8)
        feature_tolerance = st.slider("Audio similarity tolerance", 0.10, 1.50, 0.65)
        max_neighbors = st.slider("Max new links per song", 1, 20, 8)
        uploaded_file = None
        if source == "Upload CSV":
            uploaded_file = st.file_uploader("Upload Spotify CSV", type=["csv"])

    try:
        if source == "Upload CSV":
            if uploaded_file is None:
                st.info("Upload a CSV file to begin.")
                return
            network, tracks, dataset_label = build_uploaded_network(
                uploaded_file,
                max_rows,
                popularity_tolerance,
                feature_tolerance,
                max_neighbors,
            )
        else:
            with st.spinner("Downloading/loading Kaggle dataset and building graph..."):
                network, tracks, dataset_label = load_kaggle_network(
                    max_rows,
                    popularity_tolerance,
                    feature_tolerance,
                    max_neighbors,
                )
    except Exception as error:
        st.error(str(error))
        return

    stats = network.network_stats()
    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Songs Loaded", f"{stats['songs']:,}")
    metric2.metric("Similarity Links", f"{stats['edges']:,}")
    metric3.metric("Connected Songs", f"{stats['connected_songs']:,}")
    st.caption(f"Dataset source: {dataset_label}")

    tabs = st.tabs(
        [
            "Similar Songs",
            "Path Finding",
            "Ranking",
            "Filtering",
            "Genre Overview",
        ]
    )
    with tabs[0]:
        show_similar_songs(network)
    with tabs[1]:
        show_path_finder(network)
    with tabs[2]:
        show_rankings(network)
    with tabs[3]:
        show_filters(tracks)
    with tabs[4]:
        show_genre_overview(tracks)


if __name__ == "__main__":
    main()
