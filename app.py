import pandas as pd
import streamlit as st
from recommender import MovieRecommender, STRATEGIES

st.set_page_config(page_title='Movie Night', page_icon='🎬')


# --- Load the model once (not on every click) ---
@st.cache_resource
def get_model():
    return MovieRecommender('data')


rec = get_model()

# --- Page header ---
st.title('🎬 Movie Night')
st.write('Everyone picks a few movies they like. We find one the whole group '
         'will enjoy and show who is compromising.')

# --- Inputs: one box per person ---
n_people = st.slider('How many people are watching?', 2, 6, 3)

group = {}
for i in range(n_people):
    with st.expander(f'Person {i + 1}', expanded=(i == 0)):
        name = st.text_input('Name', value=f'Friend {i + 1}', key=f'name{i}')
        likes = st.multiselect('Movies they like (pick 3 to 5)', rec.titles,
                               key=f'likes{i}', max_selections=5)
        group[name] = likes

# --- How should we decide? ---
labels = {
    'average': 'Make most people happy (average)',
    'least_misery': 'Make sure nobody hates it (least misery)',
    'fair': 'Balanced and fair',
}
choice = st.selectbox('How should we decide?', list(STRATEGIES), format_func=labels.get)

# --- Results ---
if st.button('Find a movie', type='primary'):
    if len(group) < n_people:
        st.error('Every person needs a different name.')
    elif any(len(v) < 3 for v in group.values()):
        st.warning('Please pick at least 3 movies for each person.')
    else:
        result = rec.recommend_for_group(group, choice, k=10)
        top = result.iloc[0]
        names = list(group)

        st.success(f"Tonight's pick: **{top['Movie']}**")
        st.write(f"Genres: {top['Genres']}")
        if top['Compromise'] != 'Nobody':
            st.caption(f"{top['Compromise']} is compromising a little on this one.")

        st.subheader('How well does it fit each person?')
        st.bar_chart(pd.Series({n: int(top[n]) for n in names}))

        st.subheader('Top 10 for your group')
        st.dataframe(result, hide_index=True)
        st.caption("Scores are 0-100: how well each movie fits each person's taste.")

with st.expander('How does this work?'):
    st.write(
        "1. Two movies are similar if people rate them alike and they share genres.\n"
        "2. Each person's taste = the movies they picked.\n"
        "3. We score every movie for every person, then combine the scores "
        "with the strategy you chose."
    )