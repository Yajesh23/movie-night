"""Which group strategy works best? Test it on simulated groups.

For each simulated group we:
  1. pick 3 real MovieLens users,
  2. give the recommender 5 movies each user liked,
  3. check how many of their OTHER liked movies show up in the group's top picks.
A 'hit' means we recommended something that person really did like.
"""
import numpy as np
import pandas as pd
from recommender import MovieRecommender, STRATEGIES


def run(n_groups=200, group_size=3, n_likes=5, k=20, seed=42):
    rec = MovieRecommender('data')
    liked = rec.ratings[rec.ratings['rating'] >= 4].groupby('userId')['movieId'].apply(list)
    liked = liked[liked.map(len) >= n_likes + 5]        # need some movies to test on
    id_to_title = dict(zip(rec.movies['movieId'], rec.movies['title']))
    rng = np.random.default_rng(seed)

    results = []
    for _ in range(n_groups):
        users = rng.choice(liked.index, size=group_size, replace=False)
        group_likes, held_out = {}, {}
        for u in users:
            movies = rng.permutation(liked[u])
            group_likes[f'user{u}'] = [id_to_title[m] for m in movies[:n_likes]]
            held_out[f'user{u}'] = {id_to_title[m] for m in movies[n_likes:]}

        for strategy in STRATEGIES:
            picks = set(rec.recommend_for_group(group_likes, strategy, k)['Movie'])
            hits = [len(picks & held_out[n]) for n in group_likes]
            results.append({
                'strategy': strategy,
                'avg_hits_per_person': np.mean(hits),
                'worst_off_person_hits': min(hits),
                'everyone_got_a_hit': all(h >= 1 for h in hits),
            })
    return pd.DataFrame(results).groupby('strategy').mean().round(3)


if __name__ == '__main__':
    print(run())
