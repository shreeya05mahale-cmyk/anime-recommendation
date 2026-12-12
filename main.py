# Anime recommendation
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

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

# Step 3: TF-IDF matrix
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(
    tokenizer=lambda x: x, #We already have separated the genres so each token is the word x itself
    preprocessor=lambda x: x, #No data cleaning is required
    token_pattern=None #We have already chosen our tokenizer so the class doesn't use its default method
)
matrix = tfidf.fit_transform(dataset['Genre'])
print(matrix.shape)

def recommend(title, n = 5):
    idx = dataset.index[dataset['Title'] == title][0]
    scores = cosine_similarity(matrix[idx], matrix).flatten()
    scores[(dataset['ScoredBy'] < 1000).values] = -1
    print(scores.shape)

    base = title.lower()
    # top = [i for i in scores.argsort()[::-1]
    #        if i != idx and base not in dataset['Title'].iloc[i].lower()][:n]
    # print(dataset['Title'].iloc[top])

    rating_scaled = dataset['Rating'].values / 10
    final = scores + 1.0 * rating_scaled

    print()
    top = [i for i in final.argsort()[::-1]
           if i != idx and not dataset['Title'].iloc[i].lower().startswith(base)][:n]
    print(dataset['Title'].iloc[top])

recommend('Junjou Romantica')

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