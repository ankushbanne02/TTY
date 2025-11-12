import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ----------------------------
# Hardcoded Movie Data
# ----------------------------
movies_data = [
    {"title": "The Shawshank Redemption", "genre": "Drama", "director": "Frank Darabont",
     "cast": "Tim Robbins, Morgan Freeman", "description": "Two imprisoned men bond over a number of years."},
    
    {"title": "The Godfather", "genre": "Crime Drama", "director": "Francis Ford Coppola",
     "cast": "Marlon Brando, Al Pacino", "description": "The aging patriarch of an organized crime dynasty transfers control to his son."},
    
    {"title": "The Dark Knight", "genre": "Action Crime", "director": "Christopher Nolan",
     "cast": "Christian Bale, Heath Ledger", "description": "Batman faces the Joker in Gotham City."},
    
    {"title": "Pulp Fiction", "genre": "Crime Drama", "director": "Quentin Tarantino",
     "cast": "John Travolta, Samuel L. Jackson", "description": "The lives of two mob hitmen intertwine in Los Angeles."},
    
    {"title": "Forrest Gump", "genre": "Drama Romance", "director": "Robert Zemeckis",
     "cast": "Tom Hanks, Robin Wright", "description": "The life journey of Forrest Gump."},
    
    {"title": "Inception", "genre": "Action Sci-Fi", "director": "Christopher Nolan",
     "cast": "Leonardo DiCaprio, Joseph Gordon-Levitt", "description": "A thief steals corporate secrets through dream-sharing technology."},
    
    {"title": "Fight Club", "genre": "Drama Thriller", "director": "David Fincher",
     "cast": "Brad Pitt, Edward Norton", "description": "An insomniac office worker forms an underground fight club."},
    
    {"title": "The Matrix", "genre": "Action Sci-Fi", "director": "Lana Wachowski",
     "cast": "Keanu Reeves, Laurence Fishburne", "description": "A computer hacker learns about the true nature of reality."},
    
    {"title": "Goodfellas", "genre": "Crime Drama", "director": "Martin Scorsese",
     "cast": "Robert De Niro, Ray Liotta", "description": "The story of mobster Henry Hill and his life in the mob."},
    
    {"title": "Se7en", "genre": "Crime Thriller", "director": "David Fincher",
     "cast": "Brad Pitt, Morgan Freeman", "description": "Two detectives hunt a serial killer."}
]

# Convert to DataFrame
movies = pd.DataFrame(movies_data)

# ----------------------------
# Combine Features
# ----------------------------
movies['combined_features'] = movies['genre'] + ' ' + movies['director'] + ' ' + movies['cast'] + ' ' + movies['description']

# ----------------------------
# TF-IDF Vectorization
# ----------------------------
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['combined_features'])

# ----------------------------
# Compute Cosine Similarity
# ----------------------------
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# ----------------------------
# Recommendation Function (Top 3)
# ----------------------------
def recommend_movies(title, cosine_sim=cosine_sim):
    if title not in movies['title'].values:
        print("Movie not found in database.")
        return []
    
    idx = movies[movies['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:4]  # Top 3 similar movies
    movie_indices = [i[0] for i in sim_scores]
    recommended = movies['title'].iloc[movie_indices].tolist()
    return recommended

# ----------------------------
# Interactive User Input
# ----------------------------
while True:
    input_movie = input("\nEnter a movie title (or type 'exit' to quit): ")
    if input_movie.lower() == 'exit':
        print("Exiting recommendation system.")
        break

    recommended_movies = recommend_movies(input_movie)
    if recommended_movies:
        print(f"\nTop 3 recommendations for '{input_movie}':")
        for i, movie in enumerate(recommended_movies, 1):
            print(f"{i}. {movie}")
