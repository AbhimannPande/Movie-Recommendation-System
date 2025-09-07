import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import os

# ================================
# Load Movies Data
# ================================
extract_dir = r"C:\Users\Asus\OneDrive\Desktop\Mini 2\ml-100k\ml-100k"
movies = pd.read_csv(os.path.join(extract_dir, "u.item"), sep="|", encoding="latin-1", header=None)

movies.columns = [
    "movieId", "title", "release_date", "video_release_date", "IMDb_URL",
    "unknown","Action","Adventure","Animation","Children","Comedy","Crime","Documentary",
    "Drama","Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi",
    "Thriller","War","Western"
]

# Use only genre columns for similarity
genre_columns = movies.columns[5:]
movie_features = movies[genre_columns]

# Scale features (0-1)
scaler = MinMaxScaler()
movie_features_scaled = scaler.fit_transform(movie_features)

# Compute cosine similarity
similarity_matrix = cosine_similarity(movie_features_scaled)
similarity_df = pd.DataFrame(similarity_matrix, index=movies['title'], columns=movies['title'])

# ================================
# Function to get recommendations
# ================================
def recommend_movies(movie_name, top_n=5):
    if movie_name not in similarity_df.columns:
        return ["Movie not found!"]
    scores = similarity_df[movie_name].sort_values(ascending=False)
    recommendations = scores.iloc[1:top_n+1].index.tolist()
    return recommendations
