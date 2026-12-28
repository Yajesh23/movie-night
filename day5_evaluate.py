import numpy as np
import pandas as pd
from recommender import MovieRecommender, STRATEGIES

# --- 1. Load the model (similarity table + helper functions) ---
rec = MovieRecommender('data')
titles = rec.titles

# --- 2. A group of three friends with different tastes ---
group = {
    'Sai':   ['Toy Story (1995)', 'Aladdin (1992)', 'Lion King, The (1994)', 'Finding Nemo (2003)'],
    'Kiran': ['Matrix, The (1999)', 'Terminator 2: Judgment Day (1991)',
              'Die Hard (1988)', 'Star Wars: Episode IV - A New Hope (1977)'],
    'Meena': ['Titanic (1997)', 'Forrest Gump (1994)', 'Pretty Woman (1990)', 'Notting Hill (1999)'],
}
names = list(group)

# --- 3. Everyone's scores in one table: rows = people, columns = movies ---
all_scores = np.vstack([rec.person_scores(group[n]) for n in names])
print('Score table shape (people x movies):', all_scores.shape)

# movies anyone already likes must not be recommended
already = [rec.title_to_idx[t] for likes in group.values() for t in likes]


def top_movies(combined, n=5):
    combined = combined.astype(float).copy()
    combined[already] = -np.inf
    return np.argsort(-combined)[:n]


# --- 4. The three strategies, by hand ---
avg = all_scores.mean(axis=0)                                   # average
least = all_scores.min(axis=0)                                  # least misery
fair = all_scores.mean(axis=0) - 0.5 * all_scores.std(axis=0)   # fair

for label, combined in [('AVERAGE', avg), ('LEAST MISERY', least), ('FAIR', fair)]:
    print(f'\n{label}: top 5')
    for i in top_movies(combined):
        person = ', '.join(f'{n} {all_scores[k, i] * 100:.0f}' for k, n in enumerate(names))
        print(f'  {titles[i]}  ->  {person}')

# --- 5. The same thing using your recommender ---
for strategy in STRATEGIES:
    print(f'\n{strategy}:')
    print(rec.recommend_for_group(group, strategy, k=5).to_string(index=False))

# --- 6. Which strategy is best for this group? ---
rows = []
for name, fn in STRATEGIES.items():
    top = top_movies(fn(all_scores), n=10)
    per_person = all_scores[:, top]                  # shape (3, 10)
    rows.append({
        'strategy': name,
        'avg happiness': round(per_person.mean() * 100),
        'unhappiest person (avg)': round(per_person.mean(axis=1).min() * 100),
        'worst single pick': round(per_person.min() * 100),
    })
print('\nComparison (top 10 picks):')
print(pd.DataFrame(rows).to_string(index=False))