"""Recommend books using item-based cosine nearest neighbors."""

import argparse
from pathlib import Path

import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors


def build_model(books_path: Path, ratings_path: Path):
    if not books_path.exists():
        raise FileNotFoundError(f"Books dataset not found: {books_path}")
    if not ratings_path.exists():
        raise FileNotFoundError(f"Ratings dataset not found: {ratings_path}")

    ratings = pd.read_csv(ratings_path)
    books = pd.read_csv(books_path)
    if not {"isbn", "title"}.issubset(books.columns):
        raise ValueError("Books CSV must contain 'isbn' and 'title' columns.")
    if not {"user", "isbn", "rating"}.issubset(ratings.columns):
        raise ValueError("Ratings CSV must contain 'user', 'isbn', and 'rating' columns.")

    valid_users = ratings["user"].value_counts()
    valid_users = valid_users[valid_users >= 200].index
    valid_books = ratings["isbn"].value_counts()
    valid_books = valid_books[valid_books >= 100].index
    filtered = ratings[
        ratings["user"].isin(valid_users) & ratings["isbn"].isin(valid_books)
    ]

    merged = pd.merge(
        filtered,
        books[["isbn", "title"]].drop_duplicates(subset=["isbn"]),
        on="isbn",
        how="inner",
    ).dropna(subset=["title"])
    merged = merged.drop_duplicates(subset=["user", "title"])

    title_counts = merged["title"].value_counts()
    merged = merged[merged["title"].isin(title_counts[title_counts >= 100].index)]
    if merged.empty:
        raise ValueError("No books remain after applying the minimum-rating filters.")

    matrix = merged.pivot(index="title", columns="user", values="rating").fillna(0)
    model = NearestNeighbors(metric="cosine", algorithm="brute")
    model.fit(csr_matrix(matrix.values))
    return matrix, model


def get_recommends(book: str, matrix, model, count: int = 5):
    if book not in matrix.index:
        return [book, []]
    book_index = matrix.index.get_loc(book)
    distances, indices = model.kneighbors(
        matrix.iloc[book_index, :].values.reshape(1, -1),
        n_neighbors=min(count + 1, len(matrix)),
    )
    recommendations = []
    for distance, index in zip(distances[0], indices[0]):
        title = matrix.index[index]
        if title != book:
            recommendations.append([title, float(distance)])
    return [book, recommendations[:count]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--books", type=Path, default=Path("books.csv"))
    parser.add_argument("--ratings", type=Path, default=Path("ratings.csv"))
    parser.add_argument("--book", default="Where the Heart Is (Oprah's Book Club (Paperback))")
    parser.add_argument("--count", type=int, default=5)
    args = parser.parse_args()

    matrix, model = build_model(args.books, args.ratings)
    recommendations = get_recommends(args.book, matrix, model, args.count)
    print(recommendations)


if __name__ == "__main__":
    main()
