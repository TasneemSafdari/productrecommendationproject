import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(
    page_title="Product Recommendation System",
    layout="wide"
)

# -----------------------------------
# LOAD DATA
# -----------------------------------
products = pd.read_csv("products.csv")
ratings = pd.read_csv("ratings.csv")

# -----------------------------------
# TITLE
# -----------------------------------
st.title("🛍 Product Recommendation System")
st.write("Recommendation using Content-Based and Collaborative Filtering")

# -----------------------------------
# CONTENT-BASED FILTERING
# -----------------------------------

# Combine text features
products["combined_features"] = (
    products["category"] + " " + products["description"]
)

# Convert text into vectors
vectorizer = TfidfVectorizer(stop_words="english")

feature_vectors = vectorizer.fit_transform(
    products["combined_features"]
)

# Calculate similarity
similarity = cosine_similarity(feature_vectors)

# -----------------------------------
# RECOMMENDATION FUNCTION
# -----------------------------------
def recommend_products(product_name, top_n=5):

    # Check product exists
    if product_name not in products["product_name"].values:
        return pd.DataFrame()

    # Get product index
    index = products[
        products["product_name"] == product_name
    ].index[0]

    # Get similarity scores
    similarity_scores = list(enumerate(similarity[index]))

    # Sort products
    sorted_products = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    # Get top recommendations
    recommended_indices = [
        i[0] for i in sorted_products[1:top_n + 1]
    ]

    # Return recommended products
    return products.iloc[recommended_indices]

# -----------------------------------
# SIDEBAR
# -----------------------------------
st.sidebar.header("Search Product")

selected_product = st.sidebar.selectbox(
    "Choose a Product",
    products["product_name"].values
)

# -----------------------------------
# SELECTED PRODUCT DETAILS
# -----------------------------------
selected_data = products[
    products["product_name"] == selected_product
].iloc[0]

st.subheader("Selected Product")

col1, col2 = st.columns([1, 2])

with col1:
    st.image(selected_data["image_url"], width=200)

with col2:
    st.write(f"### {selected_data['product_name']}")
    st.write(f"**Category:** {selected_data['category']}")
    st.write(selected_data["description"])

# -----------------------------------
# RECOMMENDATIONS
# -----------------------------------
st.subheader("Recommended Products")

recommendations = recommend_products(selected_product)

if not recommendations.empty:

    cols = st.columns(len(recommendations))

    for idx, (_, row) in enumerate(recommendations.iterrows()):

        with cols[idx]:

            st.image(row["image_url"], width=150)

            st.write(f"**{row['product_name']}**")

            st.write(row["category"])

            st.caption(row["description"])

    # -----------------------------------
    # EXPORT TO CSV
    # -----------------------------------
    recommendations.to_csv(
        "recommendations.csv",
        index=False
    )

    with open("recommendations.csv", "rb") as file:

        st.download_button(
            label="⬇ Download Recommendations CSV",
            data=file,
            file_name="recommendations.csv",
            mime="text/csv"
        )

else:
    st.error("No recommendations found.")

# -----------------------------------
# COLLABORATIVE FILTERING
# -----------------------------------
st.subheader("Collaborative Filtering Analysis")

pivot_table = ratings.pivot_table(
    index="user_id",
    columns="product_id",
    values="rating"
).fillna(0)

st.write("### User-Product Rating Matrix")

st.dataframe(pivot_table)

# -----------------------------------
# FOOTER
# -----------------------------------
st.markdown("---")
st.caption("Built using Streamlit, Pandas, and Scikit-learn")