# Anime recommendation
import pandas as pd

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
#
# print(dataset[dataset['Genre'].isna()].Title)

# Step 2: Data cleaning
# Drop rows with empty genres
dataset = dataset.dropna(subset=['Genre']).reset_index(drop=True) #
print(dataset.shape)

print(dataset['Episodes'].dtype)
print(dataset['Genre'].dtype)

print(dataset['Genre'].iloc[0])

import ast
dataset['Genre'] = dataset['Genre'].apply(ast.literal_eval)
print(dataset['Genre'].dtype)
print(dataset['Genre'].explode().value_counts())