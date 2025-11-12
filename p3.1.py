import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import numpy as np

# ------------------------
# Step 1: Load sample data
# ------------------------
movies = pd.DataFrame({
    'movie_id': [1, 2, 3, 4, 5],
    'title': ['Inception', 'Interstellar', 'The Dark Knight', 'Titanic', 'The Matrix'],
    'genres': ['Action Sci-Fi', 'Sci-Fi Drama', 'Action Crime', 'Romance Drama', 'Action Sci-Fi'],
    'description': [
        'A thief steals information by entering dreams.',
        'A team travels through a wormhole to save mankind.',
        'Batman faces Joker in Gotham.',
        'Two lovers on the ill-fated ship Titanic.',
        'A hacker discovers reality is a simulation.'
    ]
})

ratings = pd.DataFrame({
    'user_id': [1,1,1,2,2,3,3,4,4],
    'movie_id': [1,2,3,2,4,5,1,3,4],
    'rating': [5,4,5,5,3,4,4,5,2]
})


movies['combined'] = movies['genres'] + ' ' + movies['description']
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(movies['combined'])
content_sim = cosine_similarity(tfidf_matrix)


ratings_matrix = ratings.pivot_table(index='user_id', columns='movie_id', values='rating').fillna(0)


svd = TruncatedSVD(n_components=2, random_state=42)
latent_matrix = svd.fit_transform(ratings_matrix)
latent_features = svd.components_


predicted_ratings = np.dot(latent_matrix, latent_features)


predicted_ratings_df = pd.DataFrame(predicted_ratings, columns=ratings_matrix.columns, index=ratings_matrix.index)

def hybrid_recommend(user_id, movie_title, alpha=0.6):
    # Content-based part
    idx = movies[movies['title'] == movie_title].index[0]
    content_scores = content_sim[idx]

   
    collab_scores = predicted_ratings_df.loc[user_id].values

    # Combine both scores (normalize)
    collab_scores = np.interp(collab_scores, (collab_scores.min(), collab_scores.max()), (0, 1))
    hybrid_scores = alpha * content_scores + (1 - alpha) * collab_scores

    # Sort and recommend top movies
    movie_indices = hybrid_scores.argsort()[::-1]
    print(f"\nRecommended movies for User {user_id} based on '{movie_title}':")
    for i in movie_indices[1:4]:  # skip the same movie itself
        print(f"- {movies.iloc[i]['title']} (Score: {hybrid_scores[i]:.2f})")


hybrid_recommend(1, "Inception")
