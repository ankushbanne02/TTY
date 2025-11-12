import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


movies = pd.read_csv('unique_movies_dataset_1000.csv')

# Fill missing descriptions (if any)
movies['description'] = movies['description'].fillna('')


movies['combined_features'] = (
    movies['genre'] + ' ' + 
    movies['director'] + ' ' + 
    movies['cast'] + ' ' + 
    movies['description']
)


tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['combined_features'])

cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)


def recommend_movies(title, cosine_sim=cosine_sim):
    if title not in movies['title'].values:
        print("Movie not found in database.")
        return []
    
    idx = movies[movies['title'] == title].index[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:4]  # Top 3 similar movies
    
    recommendations = []
    for i, score in sim_scores:
        recommendations.append((movies.iloc[i]['title'], round(score, 3)))  # rounded for clarity
    return recommendations


while True:
    input_movie = input("\nEnter a movie title (or type 'exit' to quit): ")
    if input_movie.lower() == 'exit':
        print("Exiting recommendation system.")
        break

    recommended_movies = recommend_movies(input_movie)
    if recommended_movies:
        print(f"\nTop 3 recommendations for '{input_movie}':")
        for i, (movie, score) in enumerate(recommended_movies, 1):
            print(f"{i}. {movie}  (Similarity: {score})")
