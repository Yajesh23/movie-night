"""Movie Night: the recommender logic (no web code in here).

Idea in plain words:
1. Two movies are 'similar' if people rate them alike AND they share genres.
2. A person's taste = the movies they like. We score every other movie by
   how similar it is to those liked movies.
3. For a group, we combine everyone's scores with a strategy (average,
   least misery, ...) and show how each person feels about each pick.
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


# ---------- Step 1: load data ----------
def load_data(data_dir='data', min_ratings=20):
    """Load MovieLens files and keep only movies with enough ratings.

    Why filter? Movies with 1-2 ratings give noisy similarities, and a
    smaller table keeps the app fast.
    """
    movies = pd.read_csv(f'{data_dir}/movies.csv')
    ratings = pd.read_csv(f'{data_dir}/ratings.csv')

    counts = ratings.groupby('movieId').size()
    keep = counts[counts >= min_ratings].index
    movies = movies[movies['movieId'].isin(keep)].reset_index(drop=True)
    ratings = ratings[ratings['movieId'].isin(movies['movieId'])].copy()
    return movies, ratings


# ---------- Step 2: movie-to-movie similarity ----------
def build_similarity(movies, ratings, genre_weight=0.3):
    """Return an (n_movies x n_movies) table of similarity scores (0 to 1)."""
    # (a) Rating similarity: subtract each user's average rating first, so a
    # generous rater's '4' and a harsh rater's '3' are treated fairly.
    ratings = ratings.copy()
    ratings['centered'] = ratings['rating'] - ratings.groupby('userId')['rating'].transform('mean')
    matrix = (
        ratings.pivot_table(index='movieId', columns='userId', values='centered')
        .reindex(movies['movieId'])
        .fillna(0)
    )
    rating_sim = np.clip(cosine_similarity(matrix.values), 0, 1)

    # (b) Genre similarity: movies sharing genres are similar.
    genres = movies['genres'].str.get_dummies(sep='|')
    genre_sim = cosine_similarity(genres.values)

    return (1 - genre_weight) * rating_sim + genre_weight * genre_sim


# ---------- Step 3: group strategies ----------
def average(scores):
    return scores.mean(axis=0)

def least_misery(scores):
    return scores.min(axis=0)

def fair(scores, lam=0.5):
    """High average, but punish movies that people disagree on."""
    return scores.mean(axis=0) - lam * scores.std(axis=0)

STRATEGIES = {
    'average': average,
    'least_misery': least_misery,
    'fair': fair,
}


# ---------- Step 4: the recommender ----------
class MovieRecommender:
    def __init__(self, data_dir='data'):
        self.movies, self.ratings = load_data(data_dir)
        self.sim = build_similarity(self.movies, self.ratings)
        self.titles = self.movies['title'].tolist()
        self.title_to_idx = {t: i for i, t in enumerate(self.titles)}

    def person_scores(self, liked_titles):
        """Score every movie (0 to 1) for one person based on what they like."""
        idx = [self.title_to_idx[t] for t in liked_titles]
        scores = self.sim[:, idx].mean(axis=1)
        scores[idx] = 0                      # don't recommend what they already like
        if scores.max() > 0:
            scores = scores / scores.max()   # best movie for this person = 1.0
        return scores

    def recommend_for_group(self, group_likes, strategy='average', k=10):
        """group_likes: {'Asha': ['Toy Story (1995)', ...], 'Ravi': [...]}"""
        names = list(group_likes)
        all_scores = np.vstack([self.person_scores(group_likes[n]) for n in names])
        combined = STRATEGIES[strategy](all_scores).astype(float)

        already_liked = {self.title_to_idx[t] for likes in group_likes.values() for t in likes}
        combined[list(already_liked)] = -np.inf

        top = np.argsort(-combined)[:k]
        rows = []
        for i in top:
            person = all_scores[:, i]
            lowest = int(person.argmin())
            row = {
                'Movie': self.titles[i],
                'Genres': self.movies.loc[i, 'genres'].replace('|', ', '),
                'Group score': round(float(combined[i]) * 100),
            }
            for n, s in zip(names, person):
                row[n] = round(float(s) * 100)
            # Who is compromising? Anyone whose own score is below 50.
            row['Compromise'] = names[lowest] if person[lowest] < 0.5 else 'Nobody'
            rows.append(row)
        return pd.DataFrame(rows)
