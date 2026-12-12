import pandas as pd
import matplotlib.pyplot as plt

# Load the dataset
movies=pd.read_csv('data/movies.csv')
ratings=pd.read_csv('data/ratings.csv')

# look at the first few rows of the movies dataset
print(movies.head())
print(ratings.head())

#size of the datasets
print("Movies :", len(movies))
print("Ratings :", len(ratings))
print("Unique Users :", ratings['userId'].nunique())

#summary statistics of the ratings dataset
print(ratings['rating'].describe())

#chart on how people rate movies
ratings['rating'].value_counts().sort_index().plot(kind='bar')
plt.xlabel('Rating')
plt.ylabel('Count')
plt.title('Distribution of Movie Ratings')
plt.savefig('results/rating_distribution.png')

#how many ratings each movie has received
counts=ratings.groupby('movieId').size()
print('Movies with at least 20 ratings:', (counts>=20).sum())

top10=counts.sort_values(ascending=False).head(10)
titles=movies.set_index('movieId').loc[top10.index]['title']
print(pd.DataFrame({'Title': titles, 'num_ratings': top10.values}))

#genres most common in the dataset
genres=movies['genres'].str.get_dummies(sep='|').sum().sort_values(ascending=False)
print(genres)
