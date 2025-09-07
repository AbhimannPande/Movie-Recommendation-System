import streamlit as st
from MovieRecommenderBackendFinal import recommend_movies, movies

# ================================
# Page Config
# ================================
st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

# ================================
# Custom CSS (HTML/CSS-like)
# ================================
st.markdown("""
<style>
body {
    background-color: #f5f5f5;
}
h1 {
    color: #4B0082;
    text-align: center;
}
.movie-card {
    background-color: #ffffff;
    border-radius: 10px;
    padding: 15px;
    margin: 10px 0;
    box-shadow: 2px 2px 10px #cccccc;
}
</style>
""", unsafe_allow_html=True)

# ================================
# Header
# ================================
st.markdown("<h1>🎬 Movie Recommendation System</h1>", unsafe_allow_html=True)

# ================================
# User Inputs
# ================================
# Liked movies multi-select
liked_movies = st.multiselect(
    "Select one or more movies you liked:",
    options=movies['title'].tolist()
)

# Minimum rating slider
min_rating = st.slider(
    "Minimum average rating:",
    min_value=0.0, max_value=5.0, value=3.0, step=0.1
)

# Preferred genre dropdown
genre_cols = movies.columns[5:24]
preferred_genre = st.selectbox(
    "Preferred genre (optional):",
    options=["None"] + genre_cols.tolist()
)
if preferred_genre == "None":
    preferred_genre = None

# Number of recommendations
top_n = st.slider(
    "Number of recommendations:",
    min_value=1, max_value=20, value=5
)

# ================================
# Recommend Button
# ================================
if st.button("Recommend Movies"):
    if not liked_movies:
        st.warning("Please select at least one movie you liked.")
    else:
        recommendations = recommend_movies(
            liked_movies=liked_movies,
            top_n=top_n,
            min_rating=min_rating,
            preferred_genre=preferred_genre
        )
        
        if not recommendations:
            st.info("No recommendations found with these filters.")
        else:
            st.success("✅ Recommended Movies:")
            for movie in recommendations:
                st.markdown(f"<div class='movie-card'>{movie}</div>", unsafe_allow_html=True)
