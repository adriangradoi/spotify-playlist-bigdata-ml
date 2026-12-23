# Spotify Million Playlist: Big Data Pipeline

**Objective:** I cleaned, modelled and streamed one million Spotify playlists with PySpark.

## Problem

Playlists show how people group music, but at this scale the data is large, nested and messy. My aim was to turn it into useful features: a song radio, a playlist mood tagger, a next track recommender and a live ingestion job, with code that runs on one machine and is written for a cluster.

## Data

The [Spotify Million Playlist Dataset](https://www.aicrowd.com/challenges/spotify-million-playlist-dataset-challenge): 1,000,000 playlists and 66,346,428 track events in 1,000 JSON files, about 33 GB. Its terms allow research and non commercial use and forbid redistribution, so no data is stored here and notebook outputs that printed raw rows were cleared.

## Approach

1. **Clean** (`etl.ipynb`): I read the files in parallel with a fixed schema, split them into playlist and track tables, removed duplicates, repaired invalid durations and tagged each playlist with a theme.
2. **Model** (`ml_pipeline.ipynb`): I trained Word2Vec track embeddings with KMeans, a mood classifier, a next track recommender based on Locality Sensitive Hashing, popularity regression, ALS collaborative filtering, and built an artist graph.
3. **Stream** (`streaming.ipynb`): I built a job that processes new files as they arrive and tags their mood with the saved model.

## Results

Cleaning kept 998,083 playlists and 2,262,291 unique tracks. I found that 29.3% of playlists contained repeated tracks. Most playlist names do not reveal a theme, which is why a learned tagger is useful.

![Playlists per theme](figures/playlist_themes.png)

*Most playlists have personal names that match no theme rule.*

| Task | Model | Result |
|---|---|---|
| Playlist mood, 6 classes | Neural network | F1 0.955, accuracy 0.955 |
| Playlist mood, 6 classes | Logistic regression | F1 0.950, accuracy 0.950 |
| Next track recommendation | Word2Vec with hashing | Hit@10 0.009, MRR 0.004 |
| Playlist popularity | Gradient boosted trees | R2 0.033, RMSE 0.357 on a log scale |
| Track clusters | KMeans, 50 clusters | Silhouette 0.117 |

![Confusion matrices for the two mood models](figures/mood_confusion_matrices.png)

*Both mood models make few mistakes. The most common one is a rock playlist taken for a workout playlist.*

![Precision, recall and F1 of the mood models](figures/mood_scores_by_class.png)

*Precision and recall are high for every mood, and the neural network adds only half a point.*

![Mood classifier score by training size](figures/mood_learning_curve.png)

*The score is almost flat from 40% of the training data onwards. Note the very narrow scale.*

My streaming job ingested all 1,000,000 playlists.

## Conclusions

* **Mood tagging works from the playlist name alone.** A service could tag new playlists as soon as they are created, without audio analysis. The labels come from keywords in the names, so the score shows how well the model learns those rules, not how well it judges the music.
* **The simple model is enough.** Logistic regression is nearly as good as the neural network and cheaper to run.
* **Recommendations beat chance but are not ready for users.** Hit@10 is about 320 times a random guess over 359,569 tracks, yet still below 1%. The embeddings also saw the evaluated playlists in training, so the real figure is likely a little lower.
* **Popularity cannot be predicted from playlist size and theme.** Follower counts depend on things this data does not contain.
* **More data is not always the answer.** The mood model needed less than half of its training data.

## Tech stack

Python, PySpark 3.5 (Spark SQL, MLlib, Structured Streaming), GraphFrames, pandas, NumPy, Matplotlib

## How to run

1. Install JDK 17, then run `pip install -r requirements.txt`.
2. Request the dataset and place it at `spotify_million_playlist_dataset/data/` in the repository root.
3. Open the notebooks from the `notebooks` folder and run `setup.ipynb`, `etl.ipynb`, `ml_pipeline.ipynb` and `streaming.ipynb` in that order. In `streaming.ipynb`, set `DATA_DIR` to `../spotify_million_playlist_dataset/data`.
4. For a quick run on a laptop, lower `SAMPLE_FRAC` in `ml_pipeline.ipynb`.
