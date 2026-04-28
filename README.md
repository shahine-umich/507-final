# Spotify Song Similarity Network

Note: In my original writeup, I planned to do an NBA-related project. I switched
to this Spotify network project because it felt new, interesting, and better
suited for exploring graph-based relationships.

## Project Overview

This project builds a graph-based recommendation system using the Kaggle
Spotify Tracks Dataset. Each song is represented as a node. Two songs are
connected by an undirected edge when they are musically similar.

The original idea was to connect artists who collaborated on the same track,
but this dataset often lists only one artist per row. That made the artist
collaboration graph too sparse to analyze. A song similarity network fits the
available data better because the dataset includes genre, popularity, and audio
features for every track.

## Research Question

How can Spotify songs be connected into a meaningful network based on genre,
popularity, and audio features, and how can that network be used to find similar
songs or paths between songs?

## Dataset

The project uses this Kaggle dataset:

```python
import kagglehub

path = kagglehub.dataset_download("maharshipandya/-spotify-tracks-dataset")
print("Path to dataset files:", path)
```

Important columns used:

- `track_id`
- `artists`
- `track_name`
- `popularity`
- `track_genre`
- `danceability`
- `energy`
- `speechiness`
- `acousticness`
- `instrumentalness`
- `liveness`
- `valence`
- `tempo`

The dataset has about 114,000 rows. The Streamlit app allows loading up to
114,000 rows, though smaller samples build faster.

## Network Design

Nodes:

- Songs from the Spotify dataset

Edges:

- Two songs are connected if they share the same genre and have similar
  popularity/audio features

Similarity features:

- Popularity
- Danceability
- Energy
- Speechiness
- Acousticness
- Instrumentalness
- Liveness
- Valence
- Tempo

The graph is undirected. Shortest paths are found with breadth-first search
(BFS).

## Features

The Streamlit app includes:

- Similar song search
- Shortest path between two songs
- Ranking of the most connected songs
- Filtering by genre and popularity
- Genre overview with counts and average popularity
- Adjustable row count and network similarity settings

The command-line interface includes the same main project features:

- Similar song search
- Path finding
- Ranking
- Filtering
- Genre overview

## File Structure

- `app.py`: Streamlit interface
- `main.py`: CLI entry point
- `cli.py`: command-line menu
- `data_loader.py`: KaggleHub download, CSV loading, cleaning, filtering
- `song_network.py`: song similarity graph, audio similarity scoring, and BFS logic
- `test_project.py`: pytest test suite
- `requirements.txt`: required packages

## Install Requirements

```powershell
cd spotify_artist_collaboration_network
pip install -r requirements.txt
```

## Run the Streamlit App

```powershell
cd spotify_artist_collaboration_network
streamlit run app.py
```

## Run the CLI

```powershell
cd spotify_artist_collaboration_network
python main.py
```

Optional local CSV:

```powershell
python main.py path\to\dataset.csv
```

Optional row count:

```powershell
python main.py --max-rows 50000
```

## Run Tests

```powershell
cd spotify_artist_collaboration_network
pytest
```

Current verification:

```text
6 passed
```
