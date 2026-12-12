import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

# Assume `df_books` and `df_ratings` (or `books` and `ratings`) are already loaded
# from the starter cells. Align variable names if your notebook uses `ratings` / `books`.
ratings_df = ratings.copy()
books_df = books.copy()

# 1. Remove users with fewer than 200 ratings and books with fewer than 100 ratings
user_counts = ratings_df['user'].value_counts()
valid_users = user_counts[user_counts >= 200].index

book_counts = ratings_df['isbn'].value_counts()
valid_books = book_counts[book_counts >= 100].index

filtered_ratings = ratings_df[
    ratings_df['user'].isin(valid_users) & ratings_df['isbn'].isin(valid_books)
]

# Merge book titles and drop missing titles or duplicate user-book ratings
merged = pd.merge(
    filtered_ratings,
    books_df[['isbn', 'title']].drop_duplicates(subset=['isbn']),
    on='isbn',
    how='inner'
).dropna(subset=['title'])

merged = merged.drop_duplicates(subset=['user', 'title'])

# Ensure books with >= 100 ratings still hold after title deduplication
title_counts = merged['title'].value_counts()
merged = merged[merged['title'].isin(title_counts[title_counts >= 100].index)]

# 2. Build book-by-user matrix and sparse CSR matrix
book_user_matrix = merged.pivot(index='title', columns='user', values='rating').fillna(0)
book_user_sparse = csr_matrix(book_user_matrix.values)

# 3. Fit NearestNeighbors model
model_knn = NearestNeighbors(metric='cosine', algorithm='brute')
model_knn.fit(book_user_sparse)


def get_recommends(book=""):
    if book not in book_user_matrix.index:
        return [book, []]

    book_idx = book_user_matrix.index.get_loc(book)
    distances, indices = model_knn.kneighbors(
        book_user_matrix.iloc[book_idx, :].values.reshape(1, -1),
        n_neighbors=6
    )

    recommended_books = []
    for dist, idx in zip(distances[0], indices[0]):
        neighbor_title = book_user_matrix.index[idx]
        if neighbor_title != book:
            recommended_books.append([neighbor_title, float(dist)])

    # Keep top 5 neighbors ordered from farthest to closest as shown in the prompt example
    recommended_books = recommended_books[:5][::-1]

    return [book, recommended_books]