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

# Merge with movies
movies = movies.merge(movie_stats, on="movieId", how="left")

# Fill NaNs with 0
movies["num_ratings"] = movies["num_ratings"].fillna(0)
movies["avg_rating"] = movies["avg_rating"].fillna(0)

# ================================
# Genre-based similarity
# ================================
genre_columns = movies.columns[5:24]  # only genre columns
movie_features = movies[genre_columns]

# Scale features
scaler = MinMaxScaler()
movie_features_scaled = scaler.fit_transform(movie_features)

# Cosine similarity
similarity_matrix = cosine_similarity(movie_features_scaled)
similarity_df = pd.DataFrame(similarity_matrix, index=movies['title'], columns=movies['title'])

# ================================
# Weighted Recommendation Function
# ================================
def recommend_movies(movie_name, top_n=5):
    if movie_name not in similarity_df.columns:
        return ["Movie not found!"]
    
    # Base similarity scores
    sim_scores = similarity_df[movie_name].copy()
    
    # Weight by popularity & rating
    movies_copy = movies.set_index("title")
    
    # Normalize num_ratings and avg_rating to 0-1
    movies_copy["num_ratings_norm"] = (movies_copy["num_ratings"] - movies_copy["num_ratings"].min()) / (movies_copy["num_ratings"].max() - movies_copy["num_ratings"].min())
    movies_copy["avg_rating_norm"] = (movies_copy["avg_rating"] - movies_copy["avg_rating"].min()) / (movies_copy["avg_rating"].max() - movies_copy["avg_rating"].min())
    
    # Compute weighted score
    weighted_score = sim_scores * 0.7 + movies_copy["avg_rating_norm"] * 0.2 + movies_copy["num_ratings_norm"] * 0.1
    
    # Sort and return top N (excluding the selected movie itself)
    recommendations = weighted_score.sort_values(ascending=False).drop(movie_name).head(top_n).index.tolist()
    return recommendations
