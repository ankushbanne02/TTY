import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity


ratings = pd.DataFrame({
    'user_id': [1,1,2,2,3,3,3,4,5],
    'product_id': [101,102,101,103,102,104,105,103,105],
    'rating': [5,4,4,5,3,4,5,2,4]
})

products = pd.DataFrame({
    'product_id': [101,102,103,104,105],
    'product_name': ['Laptop', 'Smartphone', 'Shoes', 'Watch', 'Headphones']
})

# ==========================================
# Step 2: Create User-Item Matrix
# ==========================================
ratings_matrix = ratings.pivot_table(
    index='user_id', columns='product_id', values='rating'
).fillna(0)

# ==========================================
# Step 3: Matrix Factorization using SVD
# ==========================================
svd = TruncatedSVD(n_components=2, random_state=42)
latent_matrix = svd.fit_transform(ratings_matrix)
latent_features = svd.components_

predicted_ratings = np.dot(latent_matrix, latent_features)

predicted_ratings_df = pd.DataFrame(
    predicted_ratings,
    columns=ratings_matrix.columns,
    index=ratings_matrix.index
)

# ==========================================
# Step 4: Generate Product Recommendations
# ==========================================
def recommend_products(user_id, top_n=3):
    if user_id not in predicted_ratings_df.index:
        print(f"❌ User {user_id} not found.")
        return
    
    user_predictions = predicted_ratings_df.loc[user_id]
    already_rated = ratings[ratings['user_id'] == user_id]['product_id'].tolist()
    
    recommendations = user_predictions.drop(already_rated).sort_values(ascending=False).head(top_n)
    
    print(f"\n🛍️ Top {top_n} product recommendations for User {user_id}:\n")
    for pid, score in recommendations.items():
        name = products[products['product_id'] == pid]['product_name'].values[0]
        print(f"⭐ {name}  (Predicted Rating: {score:.2f})")

# ==========================================
# Step 5: Example Output
# ==========================================
recommend_products(user_id=1)
