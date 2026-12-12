import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Load the dataset with atleast 20 ratings
movies = pd.read_csv('data/movies.csv')
ratings = pd.read_csv('data/ratings.csv')
counts = ratings.groupby('movieId').size()
keep=counts[counts >= 20].index
movies=movies[movies['movieId'].isin(keep)].reset_index(drop=True)
ratings=ratings[ratings['movieId'].isin(movies['movieId'])].copy()
print( "Movies kept :", len(movies), "Ratings kept :", len(ratings))

#center each users rating around their mean
user_avg=ratings.groupby('userId')['rating'].transform('mean')
ratings['centered']=ratings['rating']-user_avg
print(ratings[['userId','movieId','rating','centered']].head())

#build a user-movie matrix with centered ratings
matrix=(
    ratings.pivot_table(index='userId', columns='movieId', values='centered')
    .reindex(movies['movieId'])
    .fillna(0)
)
print('table shape (movies x users):', matrix.shape)

#rating simiarity

rating_sim=np.clip(cosine_similarity(matrix.values), 0, 1)
print('rating similarity shape:',rating_sim.shape)

# genre similarity
genres=movies['genres'].str.get_dummies(sep='|')
genre_sim=cosine_similarity(genres.values)

#blend the two similarity matrices
genre_weight=1
sim=(1-genre_weight)*rating_sim + genre_weight*genre_sim

#sanity check

titles=movies['title'].tolist()

def similar_to(title,n=5):
    if title not in titles:
        print(f"{title} not found . Try one of these: {titles[:5]}")
        return
    i=titles.index(title)
    order=np.argsort(sim[i])[1:n+1]
    result=pd.DataFrame({
        'Title':[titles[j] for j in order],
        'genres':[movies.loc[j,'genres'] for j in order],
        'similarity':sim[i,order].round(2),
    })
    print(f"\nMovies similar to {title}:")
    print(result.to_string(index=False))
similar_to('Pulp Fiction (1994)')