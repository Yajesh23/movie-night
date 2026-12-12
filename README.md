# 🎬 Movie Night: a group movie recommender

Most recommenders pick a movie for ONE person. Movie Night picks a movie for a
GROUP: everyone lists a few movies they like, and the app finds a pick the whole
group will enjoy and shows who is compromising.

## Run it

1. Install Python 3.10+.
2. Open a terminal in this folder and run:
   ```
   python -m venv venv
   venv\Scripts\activate          # Windows
   source venv/bin/activate       # Mac / Linux
   pip install -r requirements.txt
   ```
3. Download **ml-latest-small.zip** from https://grouplens.org/datasets/movielens/latest/
   Unzip it and copy `movies.csv` and `ratings.csv` into the `data/` folder.
4. Start the app:
   ```
   streamlit run app.py
   ```

## How it works

1. **Movie similarity:** two movies are similar if people rate them alike
   (70% weight) and they share genres (30% weight).
2. **One person's taste:** score every movie by its average similarity to the
   movies that person likes.
3. **Group decision:** combine everyone's scores using a strategy:
   - *average*: best total happiness
   - *least misery*: pick the movie whose unhappiest person is least unhappy
   - *fair*: high average, minus a penalty when people disagree
4. **Explanation:** the table shows each person's score (0-100) for every pick
   and names who is compromising.

## Check which strategy is best

```
python evaluate.py
```
It simulates 200 groups of 3 real users, gives the recommender 5 liked movies
per user, and counts how many of their *other* liked movies appear in the
group's top 20. Put the resulting table in this README once you've run it.

## Run the tests

```
python -m pytest tests
```

## Ideas to extend it (pick one at a time)

- Add movie posters using the free TMDB API.
- Add a "surprise me" slider that favors less popular movies.
- Let users type a mood ("light comedy") and match it to movie genres or tags.
- Try different `genre_weight` values in `build_similarity` and compare results.
- Deploy it free on Streamlit Community Cloud.
