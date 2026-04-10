import streamlit as st
import pickle
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(page_title="Movie Recommender", layout="wide")
st.title("🎬 Movie Recommender System")

# -----------------------------
# LOAD MOVIES DATA
# -----------------------------
movies = pickle.load(open('movies.pkl', 'rb'))

# -----------------------------
# CREATE SIMILARITY MATRIX
# (Instead of loading similarity.pkl)
# -----------------------------
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()

similarity = cosine_similarity(vectors)


# -----------------------------
# FETCH POSTER FUNCTION
# -----------------------------
@st.cache_data
def fetch_poster(movie_id):
    api_key = "2932daabe6190acc4983c388fd855812"  # ✅ Put your API key here

    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key=2932daabe6190acc4983c388fd855812"

    try:
        response = requests.get(url, timeout=10)
        data = response.json()

        if data.get("poster_path"):
            return "https://image.tmdb.org/t/p/w500" + data["poster_path"]
        else:
            return "https://via.placeholder.com/500x750?text=No+Image"
    except:
        return "https://via.placeholder.com/500x750?text=Error"


# -----------------------------
# RECOMMEND FUNCTION
# -----------------------------
def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []
    recommended_posters = []

    for i in movie_list:
        movie_id = movies.iloc[i[0]]['movie_id']
        title = movies.iloc[i[0]]['title']

        recommended_movies.append(title)
        recommended_posters.append(fetch_poster(movie_id))

    return recommended_movies, recommended_posters


# -----------------------------
# STREAMLIT UI
# -----------------------------
selected_movie_name = st.selectbox(
    "Select a movie",
    movies['title'].values
)

if st.button("Recommend Movies"):
    names, posters = recommend(selected_movie_name)

    cols = st.columns(5)
    for i in range(5):
        with cols[i]:
            st.text(names[i])
            st.image(posters[i])