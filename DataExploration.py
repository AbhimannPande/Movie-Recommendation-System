import pandas as pd
import matplotlib.pyplot as plt
import zipfile
import os

# ================================
# Path to your dataset
# ================================
zip_path = r"C:\Users\Asus\OneDrive\Desktop\Mini 2\ml-100k.zip\ml-100k.zip"
extract_dir = r"C:\Users\Asus\OneDrive\Desktop\Mini 2\ml-100k\ml-100k"

# ================================
# Unzip only if not already extracted
# ================================
if not os.path.exists(extract_dir):
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_dir)
    print("✅ Dataset extracted successfully!")

# ================================
# Load Movies Data (u.item)
# ================================
movies = pd.read_csv(os.path.join(extract_dir, "u.item"), sep="|", encoding="latin-1", header=None)

movies.columns = [
    "movieId", "title", "release_date", "video_release_date", "IMDb_URL",
    "unknown","Action","Adventure","Animation","Children","Comedy","Crime","Documentary",
    "Drama","Fantasy","Film-Noir","Horror","Musical","Mystery","Romance","Sci-Fi",
    "Thriller","War","Western"
]

print("🎬 Movies dataset loaded")
print("Shape:", movies.shape)
print(movies.head(), "\n")

# ================================
# Load Ratings Data (u.data)
# ================================
ratings = pd.read_csv(os.path.join(extract_dir, "u.data"), sep="\t", header=None)
ratings.columns = ["userId", "movieId", "rating", "timestamp"]

print("⭐ Ratings dataset loaded")
print("Shape:", ratings.shape)
print(ratings.head(), "\n")

# ================================
# Basic Exploration
# ================================
print("Unique users:", ratings["userId"].nunique())
print("Unique movies:", ratings["movieId"].nunique())
print("Average rating:", ratings["rating"].mean(), "\n")

# Merge ratings with movie titles
movie_ratings = pd.merge(ratings, movies[["movieId", "title"]], on="movieId")
print("Sample merged dataset:\n", movie_ratings.head(), "\n")

# ================================
# Top 10 Most Rated Movies
# ================================
top_movies = movie_ratings["title"].value_counts().head(10)
print("🎯 Top 10 Most Rated Movies:\n", top_movies, "\n")

# ================================
# Ratings Distribution
# ================================
print("📊 Ratings distribution:\n", ratings["rating"].value_counts().sort_index())

# ================================
# Create screenshots folder
# ================================
screenshot_dir = os.path.join(os.getcwd(), "screenshots")
if not os.path.exists(screenshot_dir):
    os.makedirs(screenshot_dir)
    print(f"📁 Created folder: {screenshot_dir}")

# ================================
# Visualization & Save Plots
# ================================
# Ratings histogram
plt.figure(figsize=(8,4))
ratings["rating"].hist(bins=5, rwidth=0.8)
plt.xlabel("Rating")
plt.ylabel("Frequency")
plt.title("Ratings Distribution")
plt.savefig(os.path.join(screenshot_dir, "ratings_distribution.png"))
plt.show()

# Top 10 most rated movies bar chart
plt.figure(figsize=(10,5))
top_movies.plot(kind="bar")
plt.ylabel("Number of Ratings")
plt.title("Top 10 Most Rated Movies")
plt.savefig(os.path.join(screenshot_dir, "top_10_movies.png"))
plt.show()

print("✅ All plots saved in 'screenshots' folder.")
