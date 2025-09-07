import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import numpy as np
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

# Extract release year
movies["release_year"] = pd.to_numeric(movies["release_date"].str[-4:], errors='coerce')

# ================================
# Load Ratings Data
# ================================
ratings = pd.read_csv(os.path.join(extract_dir, "u.data"), sep="\t", header=None)
ratings.columns = ["userId", "movieId", "rating", "timestamp"]

# ================================
# Compute Popularity and Avg Rating
# ================================
movie_stats = ratings.groupby("movieId").agg(
    num_ratings=("rating", "count"),
    avg_rating=("rating", "mean")
).reset_index()

movies = movies.merge(movie_stats, on="movieId", how="left")
movies["num_ratings"] = movies["num_ratings"].fillna(0)
movies["avg_rating"] = movies["avg_rating"].fillna(0)
movies["release_year"] = movies["release_year"].fillna(movies["release_year"].median())

# ================================
# Feature Scaling
# ================================
genre_cols = movies.columns[5:24]  # genre columns
scaler = MinMaxScaler()
movies_scaled = movies.copy()
movies_scaled[genre_cols] = scaler.fit_transform(movies[genre_cols])
movies_scaled["avg_rating_norm"] = scaler.fit_transform(movies[["avg_rating"]])
movies_scaled["num_ratings_norm"] = scaler.fit_transform(movies[["num_ratings"]])
movies_scaled["year_norm"] = scaler.fit_transform(movies[["release_year"]])

# Cosine similarity matrix for genres
genre_features = movies_scaled[genre_cols]
genre_similarity = cosine_similarity(genre_features)
genre_sim_df = pd.DataFrame(genre_similarity, index=movies['title'], columns=movies['title'])

# ================================
# Recommendation Function
# ================================
def recommend_movies(
    liked_movies, 
    top_n=10, 
    min_rating=0, 
    preferred_genre=None
):
    """
    liked_movies: list of movies liked by the user
    top_n: number of recommendations
    min_rating: minimum average rating filter
    preferred_genre: optional genre to filter (string)
    """
    # Validate liked movies
    liked_movies = [movie for movie in liked_movies if movie in genre_sim_df.columns]
    if not liked_movies:
        return ["No valid liked movies found in dataset."]
    
    # Combine genre similarity for multiple liked movies
    sim_scores = genre_sim_df[liked_movies].mean(axis=1)
    
    # Weighted scoring
    movies_indexed = movies_scaled.set_index("title")
    weighted_score = sim_scores*0.6 + movies_indexed["avg_rating_norm"]*0.25 + movies_indexed["num_ratings_norm"]*0.15
    
    # Apply filters
    filtered_movies = movies_indexed.loc[weighted_score.index]  # <-- fixed with .loc
    if min_rating > 0:
        filtered_movies = filtered_movies[filtered_movies["avg_rating"] >= min_rating]
    
    if preferred_genre and preferred_genre in genre_cols:
        filtered_movies = filtered_movies[filtered_movies[preferred_genre] > 0]
    
    # Sort by weighted score
    recommendations = weighted_score.loc[filtered_movies.index].sort_values(ascending=False)
    
    # Exclude liked movies
    recommendations = recommendations.drop(liked_movies, errors='ignore')
    
    return recommendations.head(top_n).index.tolist()
