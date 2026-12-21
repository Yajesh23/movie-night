import numpy as np
import pandas as pd
from recommender import load_data,build_similarity

#rebuild similarity table
movies,ratings=load_data('data')
sim=build_similarity(movies,ratings)
titles=movies['title'].tolist()
title_to_idx={t:i for i,t in enumerate(titles)}
print('Similarity table:',sim.shape)

#helper for searching exact title or partial title
def find(text):
    return [t for t in titles if text.lower() in t.lower()]

#one person taste

likes=['Pulp Fiction (1994)','Dark Knight, The (2008)','Matrix, The (1999)']
idx=[title_to_idx[t] for t in likes]
print('positions:',idx )
picked=sim[:,idx]
print('shape of picked:',picked.shape)

scores=picked.mean(axis=1)
scores[idx]=0
scores=scores/scores.max()

best=np.argsort(-scores)[:5]
for i in best:
    print(titles[i],round(scores[i]*100))

#as reusable function
def person_scores(liked_titles):
    missing=[t for t in liked_titles if t not in title_to_idx]
    if missing:
        raise ValueError(f"Titles not found: {missing} . use find() to search for titles ")
    idx=[title_to_idx[t] for t in liked_titles]
    scores=sim[:,idx].mean(axis=1)
    scores[idx]=0
    if scores.max()>0:
        scores=scores/scores.max()
    return scores

def top_picks(liked_titles,n=10):
    scores=person_scores(liked_titles)
    order=np.argsort(-scores)[:n]
    return pd.DataFrame({
        'Title':[titles[i] for i in order],
        'genres':[movies.loc[i,'genres'] for i in order],
        'score':(scores[order]*100).round(),
    })

#two people with different taste
sai=['Toy Story (1995)', 'Aladdin (1992)', 'Lion King, The (1994)', 'Finding Nemo (2003)']
kiran=['Matrix, The (1999)', 'Terminator 2: Judgment Day (1991)',
        'Die Hard (1988)', 'Star Wars: Episode IV - A New Hope (1977)']

print('\nSai\'s top picks:')
print(top_picks(sai).to_string(index=False))
print('\nKiran\'s top picks:')
print(top_picks(kiran).to_string(index=False))

a,b=person_scores(sai),person_scores(kiran)
gap=np.abs(a-b)
print('\n biggest disagreements:')
for i in np.argsort(-gap)[:5]:
    print(f'{titles[i]} : Sai {a[i]*100:.0f} vs Kiran {b[i]*100:.0f}')

