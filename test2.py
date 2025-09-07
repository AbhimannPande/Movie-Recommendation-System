from test import recommend_movies, movies

# Show basic info
print("🎬 Total Movies Loaded:", movies.shape[0])
print("🎬 Sample Movies:")
print(movies['title'].head(), "\n")

# Test recommendation for a popular movie
test_movie = "Toy Story (1995)"
print(f"🔹 Recommendations for '{test_movie}':")
recommended_movies = recommend_movies(test_movie, top_n=5)
for i, movie in enumerate(recommended_movies, 1):
    print(f"{i}. {movie}")

# Test recommendation for another movie
test_movie2 = "Fargo (1996)"
print(f"\n🔹 Recommendations for '{test_movie2}':")
recommended_movies2 = recommend_movies(test_movie2, top_n=5)
for i, movie in enumerate(recommended_movies2, 1):
    print(f"{i}. {movie}")

# Test with a movie not in dataset
test_movie3 = "Nonexistent Movie"
print(f"\n🔹 Recommendations for '{test_movie3}':")
recommended_movies3 = recommend_movies(test_movie3, top_n=5)
for i, movie in enumerate(recommended_movies3, 1):
    print(f"{i}. {movie}")
