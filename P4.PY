import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD

# ==========================================
# Step 1: Load Dataset
# ==========================================
df = pd.read_csv('product_4.csv')

# Keep necessary columns (for both math and display)
df = df[['user_id', 'product_id', 'product_name', 'category', 'rating', 'price', 'discount']]

# ==========================================
# Step 2: Create richer "value_score"
# ==========================================
df["value_score"] = df["rating"] * (1 + df["discount"] / 100) / np.log1p(df["price"])

print("✅ Enriched dataset sample:")
print(df.head(), "\n")

# Remove duplicate (user_id, product_id) combinations
df = df.sort_values("value_score", ascending=False).drop_duplicates(subset=["user_id", "product_id"])

# ==========================================
# Step 3: Create User–Item Matrix
# ==========================================
ratings_matrix = df.pivot_table(
    index="user_id",
    columns="product_id",
    values="value_score"
).fillna(0)


svd = TruncatedSVD(n_components=10, n_iter=15, random_state=42)
latent_matrix = svd.fit_transform(ratings_matrix)
latent_features = svd.components_

# Predicted rating matrix
predicted_ratings = np.dot(latent_matrix, latent_features)

predicted_ratings_df = pd.DataFrame(
    predicted_ratings,
    columns=ratings_matrix.columns,
    index=ratings_matrix.index
)


def recommend_products(user_id, top_n=5):
    if user_id not in predicted_ratings_df.index:
        print(f"❌ User {user_id} not found.")
        return

    user_predictions = predicted_ratings_df.loc[user_id]
    already_rated = df[df["user_id"] == user_id]["product_id"].tolist()

    
    recommendations = user_predictions.drop(already_rated).sort_values(ascending=False)

    seen_names = set()
    top_recommendations = []

    
    for pid, score in recommendations.items():
        product = df[df["product_id"] == pid].iloc[0]
        name = product["product_name"]
        if name not in seen_names:
            seen_names.add(name)
            top_recommendations.append((name, score, product["category"], product["price"], product["discount"]))
        if len(top_recommendations) == top_n:
            break

   
    print(f"\n Top {top_n} unique product recommendations for User {user_id}:\n")
    for name, score, category, price, discount in top_recommendations:
        print(f" {name} | Category: {category} | Predicted Rating: {score:.2f} | Price: ₹{price} | Discount: {discount}%")


recommend_products(user_id=1)
