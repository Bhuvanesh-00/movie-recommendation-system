import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = pd.read_csv("movies.csv")

cv = CountVectorizer()
movie_matrix = cv.fit_transform(movies["genre"])

similarity = cosine_similarity(movie_matrix)

def recommend(movie_name):

    movie_name = movie_name.lower()

    movie_index = None

    for index, row in movies.iterrows():
        if row["title"].lower() == movie_name:
            movie_index = index
            break

    if movie_index is None:
        return []

    distances = list(enumerate(similarity[movie_index]))

    distances = sorted(
        distances,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for movie in distances[1:6]:
        recommendations.append(
            movies.iloc[movie[0]].title
        )

    return recommendations