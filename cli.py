"""Command-line interface for the Spotify Song Similarity Network."""

from data_loader import artists_from_tracks, filter_tracks, get_kaggle_csv_path, load_tracks
from song_network import SongSimilarityNetwork


class SpotifySongCLI:
    """Provide an interactive menu for exploring song similarity connections."""

    def __init__(self, network, tracks):
        """Create the CLI with a song network and its source tracks."""
        self.network = network
        self.tracks = tracks

    def run(self):
        """Run the command-line menu until the user exits."""
        while True:
            self.print_menu()
            choice = input("Choose an option: ").strip()

            if choice == "1":
                self.search_similar_songs()
            elif choice == "2":
                self.find_path()
            elif choice == "3":
                self.show_rankings()
            elif choice == "4":
                self.filter_data()
            elif choice == "5":
                self.show_genre_overview()
            elif choice == "6":
                print("Goodbye!")
                break
            else:
                print("Please choose a valid option.")

    def print_menu(self):
        """Print the available CLI actions."""
        print("\nSpotify Song Similarity Network")
        print("1. Search similar songs")
        print("2. Find shortest path between songs")
        print("3. Show most connected songs")
        print("4. Filter songs and artists")
        print("5. Show genre overview")
        print("6. Exit")

    def search_similar_songs(self):
        """Ask for a song search term and print similar songs."""
        node_id = self.choose_song("Song search term: ")
        if node_id is None:
            return

        similar_songs = self.network.similar_songs(node_id, limit=20)
        if not similar_songs:
            print("No similar songs found with the current network settings.")
            return

        print("Similar songs:")
        for song in similar_songs:
            print(self.format_song(song))

    def find_path(self):
        """Ask for two songs and print their shortest similarity path."""
        print("Choose the start song.")
        start_node = self.choose_song("Start song search term: ")
        if start_node is None:
            return

        print("Choose the end song.")
        end_node = self.choose_song("End song search term: ")
        if end_node is None:
            return

        path = self.network.shortest_path(start_node, end_node)
        if not path:
            print("No path found with the current network settings.")
            return

        print(f"Path length: {len(path) - 1} step(s)")
        for node_id in path:
            print(self.format_song(self.network.nodes[node_id]))

    def show_rankings(self):
        """Ask for a limit and print the most connected songs."""
        limit = self.read_positive_int("How many songs should be shown? ", default=10)
        for rank, song in enumerate(self.network.top_connected_songs(limit), start=1):
            print(
                f"{rank}. {song['Song']} by {song['Artists']} "
                f"({song['Genre']}, popularity {song['Popularity']}, "
                f"{song['Connections']} connections)"
            )

    def filter_data(self):
        """Filter tracks by genre and popularity, then print songs and artists."""
        genre = input("Genre filter (leave blank for all): ").strip()
        popularity_text = input("Minimum popularity (leave blank for all): ").strip()
        minimum_popularity = None
        if popularity_text:
            try:
                minimum_popularity = int(popularity_text)
            except ValueError:
                print("Popularity must be a number.")
                return

        filtered_tracks = filter_tracks(
            self.tracks,
            genre=genre or None,
            minimum_popularity=minimum_popularity,
        )
        filtered_artists = artists_from_tracks(filtered_tracks)

        print(f"Matching tracks: {len(filtered_tracks)}")
        for track in filtered_tracks[:20]:
            print(self.format_song(track))

        if len(filtered_tracks) > 20:
            print(f"...and {len(filtered_tracks) - 20} more tracks.")

        print(f"Matching artists: {len(filtered_artists)}")

    def show_genre_overview(self):
        """Print genre counts and average popularity."""
        genre_counts = {}
        popularity_totals = {}
        for track in self.tracks:
            genre = track["track_genre"] or "unknown"
            genre_counts[genre] = genre_counts.get(genre, 0) + 1
            popularity_totals[genre] = popularity_totals.get(genre, 0) + track["popularity"]

        rows = []
        for genre, count in genre_counts.items():
            average_popularity = popularity_totals[genre] / count
            rows.append((genre, count, average_popularity))

        rows.sort(key=lambda row: (-row[1], row[0]))
        for genre, count, average_popularity in rows[:25]:
            print(f"{genre}: {count} songs, average popularity {average_popularity:.2f}")

    def choose_song(self, prompt):
        """Ask for a search term and return a selected song node ID."""
        query = input(prompt).strip().lower()
        labels_to_ids = self.network.labels_to_ids()
        matches = [
            (label, node_id)
            for label, node_id in labels_to_ids.items()
            if query in label.lower()
        ]

        if not matches:
            print("No matching songs found.")
            return None

        matches = matches[:10]
        for index, (label, _) in enumerate(matches, start=1):
            print(f"{index}. {label}")

        choice = self.read_positive_int("Choose a song number: ", default=1)
        if choice < 1 or choice > len(matches):
            print("Invalid song number.")
            return None
        return matches[choice - 1][1]

    @staticmethod
    def format_song(song):
        """Format one song for CLI output."""
        artists = ", ".join(song.get("artists", [])) or "Unknown Artist"
        return (
            f"- {song['track_name']} by {artists} "
            f"({song['track_genre']}, popularity {song['popularity']})"
        )

    @staticmethod
    def read_positive_int(prompt, default=10):
        """Read a positive integer from the user, returning a default if blank."""
        text = input(prompt).strip()
        if not text:
            return default
        try:
            value = int(text)
            if value > 0:
                return value
        except ValueError:
            pass
        print(f"Using default value: {default}")
        return default


def start_cli(
    csv_path=None,
    max_rows=20000,
    popularity_tolerance=8,
    feature_tolerance=0.65,
    max_neighbors=8,
):
    """Load the dataset, build the song network, and start the CLI."""
    if csv_path is None:
        print("Downloading/loading Spotify dataset with KaggleHub...")
        csv_path = get_kaggle_csv_path()

    tracks = load_tracks(csv_path, max_rows=max_rows)
    network = SongSimilarityNetwork(
        tracks,
        popularity_tolerance=popularity_tolerance,
        feature_tolerance=feature_tolerance,
        max_neighbors=max_neighbors,
    )
    stats = network.network_stats()
    print(
        f"Loaded {stats['songs']} songs, "
        f"{stats['edges']} similarity links, "
        f"{stats['connected_songs']} connected songs."
    )
    SpotifySongCLI(network, tracks).run()
