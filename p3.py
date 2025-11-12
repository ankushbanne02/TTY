import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD


movies = pd.read_csv("movies_updated.csv")
ratings = pd.read_csv("ratings_updated.csv")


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


def hybrid_recommend(user_id, movie_title, alpha=0.6, top_n=3):
    """
    Print hybrid movie recommendations combining content and collaborative scores.
    """
    # Get movie index
    if movie_title not in movies['title'].values:
        print(f" Movie '{movie_title}' not found in dataset.")
        return

    idx = movies[movies['title'] == movie_title].index[0]
    content_scores = content_sim[idx]

    # Ensure user exists
    if user_id not in predicted_ratings_df.index:
        print(f" User ID {user_id} not found in ratings.")
        return

    # Align collaborative scores with all movies
    collab_scores_series = predicted_ratings_df.loc[user_id]
    collab_scores_aligned = np.zeros(len(movies))

    # Fill only known movie_ids
    for j, movie_id in enumerate(movies["movie_id"]):
        if movie_id in collab_scores_series.index:
            collab_scores_aligned[j] = collab_scores_series[movie_id]

    # Normalize both to 0–1
    collab_scores_aligned = np.interp(collab_scores_aligned, 
                                      (collab_scores_aligned.min(), collab_scores_aligned.max()), (0, 1))
    content_scores = np.interp(content_scores, 
                               (content_scores.min(), content_scores.max()), (0, 1))

    # Combine both
    hybrid_scores = alpha * content_scores + (1 - alpha) * collab_scores_aligned

    # Sort and display top N recommendations
    movie_indices = hybrid_scores.argsort()[::-1]

    print(f"\n Recommended movies for User {user_id} based on '{movie_title}':\n")
    count = 0
    for i in movie_indices:
        if movies.iloc[i]['title'] != movie_title:
            print(f" {movies.iloc[i]['title']}  (Hybrid Score: {hybrid_scores[i]:.3f})")
            count += 1
            if count == top_n:
                break



hybrid_recommend(user_id=1, movie_title="Inception", alpha=0.6, top_n=3)
