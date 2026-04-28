"""Song similarity network built from Spotify audio features."""

from collections import deque
from math import sqrt

from data_loader import AUDIO_FEATURE_COLUMNS


class SimilarityScorer:
    """Score how similar two Spotify songs are based on numeric audio features."""

    def __init__(self, feature_columns=None):
        """Create a scorer using the selected Spotify audio feature columns."""
        self.feature_columns = feature_columns or AUDIO_FEATURE_COLUMNS

    def feature_distance(self, track_one, track_two):
        """Calculate normalized Euclidean distance between two songs."""
        differences = []
        for column in self.feature_columns:
            value_one = self.normalized_feature(track_one, column)
            value_two = self.normalized_feature(track_two, column)
            differences.append((value_one - value_two) ** 2)

        popularity_difference = (
            (track_one["popularity"] - track_two["popularity"]) / 100
        ) ** 2
        differences.append(popularity_difference)
        return sqrt(sum(differences))

    @staticmethod
    def normalized_feature(track, column):
        """Normalize one feature value before distance calculations."""
        value = float(track.get(column, 0.0))
        if column == "tempo":
            return min(value, 250.0) / 250.0
        return value


class SongSimilarityNetwork:
    """Represent songs as nodes connected by similar genre, popularity, and sound."""

    def __init__(
        self,
        tracks,
        popularity_tolerance=5,
        feature_tolerance=0.55,
        max_neighbors=6,
        comparison_window=80,
        scorer=None,
    ):
        """Build a song similarity network from cleaned track dictionaries."""
        self.tracks = []
        self.nodes = {}
        self.edges = {}
        self.popularity_tolerance = popularity_tolerance
        self.feature_tolerance = feature_tolerance
        self.max_neighbors = max_neighbors
        self.comparison_window = comparison_window
        self.scorer = scorer or SimilarityScorer()
        self._build(tracks)

    def _build(self, tracks):
        """Create nodes and connect similar songs."""
        for index, track in enumerate(tracks):
            node_id = self._make_node_id(track, index)
            cleaned_track = dict(track)
            cleaned_track["node_id"] = node_id
            cleaned_track["label"] = self._make_label(cleaned_track)
            self.tracks.append(cleaned_track)
            self.nodes[node_id] = cleaned_track
            self.edges[node_id] = set()

        for group in self._group_tracks().values():
            group.sort(key=lambda track: track["popularity"])
            self._connect_group(group)

    def _group_tracks(self):
        """Group tracks by genre so edges stay musically meaningful."""
        groups = {}
        for track in self.tracks:
            genre = track.get("track_genre") or "unknown"
            groups.setdefault(genre, []).append(track)
        return groups

    def _connect_group(self, group):
        """Connect each track to its closest nearby tracks in one genre group."""
        for index, track in enumerate(group):
            candidates = []
            end_index = min(len(group), index + self.comparison_window + 1)

            for candidate in group[index + 1 : end_index]:
                popularity_gap = abs(track["popularity"] - candidate["popularity"])
                if popularity_gap > self.popularity_tolerance:
                    break

                distance = self.scorer.feature_distance(track, candidate)
                if distance <= self.feature_tolerance:
                    candidates.append((distance, candidate))

            for _, candidate in sorted(candidates, key=lambda item: item[0])[
                : self.max_neighbors
            ]:
                self.add_edge(track["node_id"], candidate["node_id"])

    def add_edge(self, node_one, node_two):
        """Add an undirected similarity edge between two songs."""
        if node_one == node_two:
            return
        self.edges[node_one].add(node_two)
        self.edges[node_two].add(node_one)

    def get_neighbors(self, node_id):
        """Return neighboring similar song IDs for a song node."""
        return sorted(self.edges.get(node_id, []), key=self.song_label)

    def similar_songs(self, node_id, limit=20):
        """Return similar song records for a node."""
        neighbors = self.get_neighbors(node_id)
        return [self.nodes[neighbor] for neighbor in neighbors[:limit]]

    def shortest_path(self, start_node, end_node):
        """Find the shortest similarity path between two songs using BFS."""
        if start_node not in self.nodes or end_node not in self.nodes:
            return None
        if start_node == end_node:
            return [start_node]

        queue = deque([(start_node, [start_node])])
        visited = {start_node}

        while queue:
            current_node, path = queue.popleft()
            for neighbor in self.edges[current_node]:
                if neighbor == end_node:
                    return path + [neighbor]
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append((neighbor, path + [neighbor]))
        return None

    def top_connected_songs(self, limit=20):
        """Return songs with the most similarity connections."""
        ranked = sorted(
            self.nodes,
            key=lambda node_id: (-len(self.edges[node_id]), self.song_label(node_id)),
        )
        return [
            {
                "Song": self.nodes[node_id]["track_name"],
                "Artists": ", ".join(self.nodes[node_id]["artists"]),
                "Genre": self.nodes[node_id]["track_genre"],
                "Popularity": self.nodes[node_id]["popularity"],
                "Connections": len(self.edges[node_id]),
                "node_id": node_id,
            }
            for node_id in ranked[:limit]
        ]

    def song_label(self, node_id):
        """Return a display label for a song node."""
        return self.nodes[node_id]["label"]

    def labels_to_ids(self):
        """Return a mapping from display labels to node IDs."""
        return {self.song_label(node_id): node_id for node_id in self.nodes}

    def network_stats(self):
        """Return basic graph statistics."""
        edge_count = sum(len(neighbors) for neighbors in self.edges.values()) // 2
        connected_nodes = sum(1 for neighbors in self.edges.values() if neighbors)
        return {
            "songs": len(self.nodes),
            "edges": edge_count,
            "connected_songs": connected_nodes,
        }

    @staticmethod
    def _make_node_id(track, index):
        """Create a stable node ID for a song row."""
        track_id = track.get("track_id")
        if track_id:
            return f"{track_id}-{index}"
        return f"{track.get('track_name', 'unknown')}-{index}"

    @staticmethod
    def _make_label(track):
        """Create a readable song label."""
        artists = ", ".join(track.get("artists", [])) or "Unknown Artist"
        return f"{track.get('track_name', 'Unknown Track')} - {artists}"
