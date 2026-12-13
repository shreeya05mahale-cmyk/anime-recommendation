# Anime recommendation
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import re

W_GENRE = 0.7
W_SYN = 2.0
W_RATING = 1.0
MIN_VOTES = 1000
ALLOWED_TYPES = ['TV', 'Movie', 'OVA', 'ONA']

# Step 1: Explore the dataset
# Load the dataset and print the first five rows
dataset = pd.read_csv('data/Anime_data.csv')
# print(dataset.head())
# print()
#
# Explore the dataset
# print(dataset.columns.tolist())
# print()
#
# print(dataset.shape)
# print()
#
# print(dataset.isna().sum())
# print()
#
# print(dataset.dtypes)
# #
# # print(dataset[dataset['Genre'].isna()].Title)
#
# Step 2: Data cleaning
# Drop rows with empty genres
dataset = dataset.dropna(subset=['Genre']).reset_index(drop=True)
dataset['ScoredBy'] = dataset['ScoredBy'].fillna(0)
dataset['Rating'] = dataset['Rating'].fillna(0)
dataset['Synopsis'] = dataset['Synopsis'].fillna('')
# # print(dataset.shape)
# #
# # print(dataset['Episodes'].dtype)
# # print(dataset['Genre'].dtype)
# #
# # print(dataset['Genre'].iloc[0])
#

import ast
dataset['Genre'] = dataset['Genre'].apply(ast.literal_eval)
# print(dataset['Genre'].dtype)
# print(dataset['Genre'].explode().value_counts())

moods = {
    "laugh": ["Comedy", "Parody", "Slice of Life"],
    "thrill": ["Action", "Adventure", "Super Power", "Martial Arts"],
    "dreamy": ["Fantasy", "Magic", "Supernatural","Isekai"],
    "exciting": ["Action", "Adventure", "Super Power", "Martial Arts"],
    "romantic": ["Romance", "Shoujo", "Josei", "Shounen Ai"],
    "heartwarming": ["Slice of Life", "Kids", "Comedy", "Drama"],
    "cry": ["Drama", "Romance", "Tragedy"],
    "mysterious": ["Mystery", "Psychological", "Thriller", "Police"]


}

# Step 3: TF-IDF matrix
from sklearn.feature_extraction.text import TfidfVectorizer
genre_tfidf = TfidfVectorizer(
    tokenizer=lambda x: x, #We already have separated the genres so each token is the word x itself
    preprocessor=lambda x: x, #No data cleaning is required
    token_pattern=None #We have already chosen our tokenizer so the class doesn't use its default method
)
genre_matrix = genre_tfidf.fit_transform(dataset['Genre'])

syn_tfidf = TfidfVectorizer(
    stop_words='english',
    max_df=0.5,
    min_df=2
)
syn_matrix = syn_tfidf.fit_transform(dataset['Synopsis'])

def find_matches(query):
    query = query.strip()
    matches = dataset.index[dataset['Title'].str.contains(query, case=False, regex=False)]
    return matches.tolist()

def base_name(title):
        name = re.split(r'[:\-!]', title)[0].lower()
        name = re.sub(r'\b(\d+(st|nd|rd|th)|second|third|final|new)?\s*season\b.*', '', name)
        name = re.sub(r'\b(season|part|cour)\s*\d+\b.*', '', name)
        name = re.sub(r'\s+\d+$', '', name)  # trailing number like "Hero Academia 2"
        name = name.strip()
        return name if len(name) >= 4 else title.lower()

def recommend(matches, n = 5):
    genre_scores = cosine_similarity(genre_matrix[matches], genre_matrix).mean(axis=0)
    syn_scores = cosine_similarity(syn_matrix[matches], syn_matrix).mean(axis=0)
    rating_scaled = dataset['Rating'].values / 10

    final = W_GENRE * genre_scores + W_SYN * syn_scores + W_RATING * rating_scaled
    final[(dataset['ScoredBy'] < MIN_VOTES).values] = -1
    final[~dataset['Type'].isin(ALLOWED_TYPES).values] = -1
    final[matches] = -1

    bases = {base_name(dataset['Title'].iloc[m]) for m in matches}
    # top = [i for i in scores.argsort()[::-1]
    #        if i != idx and base not in dataset['Title'].iloc[i].lower()][:n]
    # print(dataset['Title'].iloc[top])

    print()
    top, seen = [], set()
    for i in final.argsort()[::-1]:
        title = dataset['Title'].iloc[i]
        key = base_name(title)
        if key in seen or title.lower().startswith(tuple(bases)):
            continue
        seen.add(key)
        top.append(i)
        if len(top) == n:
            break
    return dataset['Title'].iloc[top].tolist()



print(recommend(find_matches('shingeki no kyojin')))

# # print((dataset[dataset['Title'] == 'Shingeki no Kyojin']).Title)

# print(dataset['Rating'].isna().sum())
# print(dataset[dataset['Rating'].isna()].Title)
# print(dataset['ScoredBy'].isna().sum())
# print(dataset[dataset['ScoredBy'].isna()].Title)
# print(dataset['Members'].isna().sum())
# print(dataset[dataset['Members'].isna()].Title)
#
# print(dataset['ScoredBy'].describe())
# print(dataset.shape)