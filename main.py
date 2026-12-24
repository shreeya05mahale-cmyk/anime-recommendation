# """Anime recommender: name a show you liked, get shows with a similar story."""
# import ast
# import re
# from pathlib import Path
#
# import pandas as pd
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.metrics.pairwise import cosine_similarity
#
# # ---------- Settings ----------
# DATA_PATH = Path(__file__).parent / 'data' / 'Anime_data.csv'
#
# W_SYN = 2.0      # story similarity, the main signal
# W_RATING = 1.0
# W_GENRE = 0.3
# W_STUDIO = 0.3
#
# MIN_VOTES = 1000
# ALLOWED_TYPES = ['TV', 'Movie', 'OVA', 'ONA']
# BLOCKED_GENRES = {'Hentai'}
#
#
# # ---------- Load and clean ----------
# def to_list(value):
#     """Turn "['Action', 'Drama']" or "Action, Drama" into a real list."""
#     if pd.isna(value):
#         return []
#     try:
#         parsed = ast.literal_eval(value)
#         return parsed if isinstance(parsed, list) else [str(parsed)]
#     except (ValueError, SyntaxError):
#         return [part.strip() for part in value.split(',')]
#
#
# def load_data():
#     data = pd.read_csv(DATA_PATH)
#     data = data.dropna(subset=['Title', 'Genre'])
#     data['Synopsis'] = data['Synopsis'].fillna('')
#     data['Rating'] = data['Rating'].fillna(0)
#     data['ScoredBy'] = data['ScoredBy'].fillna(0)
#     data['Genre'] = data['Genre'].apply(to_list)
#     data['Studio'] = data['Studio'].apply(to_list)
#
#     allowed = data['Genre'].apply(lambda genres: not BLOCKED_GENRES & set(genres))
#     return data[allowed].reset_index(drop=True)
#
#
# dataset = load_data()
#
# # ---------- Turn text into numbers ----------
# # Genres are already lists, so the analyzer just passes them through
# genre_matrix = TfidfVectorizer(analyzer=lambda genres: genres).fit_transform(dataset['Genre'])
# syn_matrix = TfidfVectorizer(stop_words='english', max_df=0.5, min_df=2).fit_transform(dataset['Synopsis'])
#
#
# # ---------- Titles ----------
# def find_matches(query):
#     """Exact title if there is one, otherwise every title containing the query."""
#     query = query.strip().lower()
#     if not query:
#         return []
#     titles = dataset['Title'].str.lower()
#     exact = dataset.index[titles == query].tolist()
#     return exact or dataset.index[titles.str.contains(query, regex=False)].tolist()
#
#
# def base_name(title):
#     """Strip season numbers and subtitles: 'Mob Psycho 100 II' -> 'mob psycho'."""
#     name = re.split(r':\s| - ', title.lower())[0]
#     name = re.sub(r'\s*\(.*?\)', '', name)                                        # (2011), (TV)
#     name = re.sub(r'\s(\d+(st|nd|rd|th)|second|third|final|new)\s+season\b.*', '', name)
#     name = re.sub(r'\s(season|part|cour|movie)\b.*', '', name)
#     name = re.sub(r'\s(ii|iii|iv|v)$', '', name)
#     name = re.sub(r'\s\d+$', '', name)
#     name = re.sub(r'[^\w]+$', '', name)                                           # K-On!! -> k-on
#     return name or title.lower()
#
#
# def same_franchise(a, b):
#     """Compare two base names. One-word names must match exactly,
#     so 'monster' doesn't block 'monster musume'."""
#     short, long = sorted((a, b), key=len)
#     return short == long or (' ' in short and long.startswith(short + ' '))
#
#
# # ---------- Recommend ----------
# def recommend(index, n=5):
#     """Return the n best rows for the show at this row number."""
#     liked_studios = set(dataset['Studio'].iloc[index])
#     same_studio = dataset['Studio'].apply(lambda s: bool(liked_studios & set(s)))
#
#     scores = (
#         W_SYN * cosine_similarity(syn_matrix[index], syn_matrix).ravel()
#         + W_GENRE * cosine_similarity(genre_matrix[index], genre_matrix).ravel()
#         + W_RATING * dataset['Rating'] / 10
#         + W_STUDIO * same_studio
#     )
#     eligible = (dataset['ScoredBy'] >= MIN_VOTES) & dataset['Type'].isin(ALLOWED_TYPES)
#
#     picked, seen = [], [base_name(dataset['Title'].iloc[index])]
#     for i in scores[eligible].sort_values(ascending=False).index:
#         name = base_name(dataset['Title'].iloc[i])
#         if any(same_franchise(name, other) for other in seen):
#             continue
#         seen.append(name)
#         picked.append(i)
#         if len(picked) == n:
#             break
#     return dataset.loc[picked, ['Title', 'Genre', 'Rating']]
#
#
# # ---------- Ask the user ----------
# def choose_show():
#     while True:
#         matches = find_matches(input('\nWhat anime did you like? '))
#         if not matches:
#             print("Couldn't find that one. Try the Japanese title or a shorter search.")
#             continue
#         if len(matches) == 1:
#             return matches[0]
#
#         options = matches[:10]
#         for number, i in enumerate(options, start=1):
#             print(f"{number}. {dataset['Title'].iloc[i]}")
#         choice = input('Which one? (number, or Enter to search again) ').strip()
#         if choice in [str(k) for k in range(1, len(options) + 1)]:
#             return options[int(choice) - 1]
#
#
# def main():
#     index = choose_show()
#     print(f"\nBecause you liked {dataset['Title'].iloc[index]}:")
#     for _, show in recommend(index).iterrows():
#         print(f"- {show['Title']} ({show['Rating']}/10, {', '.join(show['Genre'])})")
#
#
# if __name__ == '__main__':
#     main()

"""Anime recommender: name a show you liked, get shows with a similar story."""
import ast
import re
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------- Settings ----------
DATA_PATH = Path(__file__).parent / 'data' / 'Anime_data.csv'

W_SYN = 2.0      # story similarity, the main signal
W_RATING = 1.0
W_GENRE = 0.3
W_STUDIO_MOVIE = 0.3    # film studios often have one clear style (Ghibli)
W_STUDIO_SERIES = 0.0   # big TV studios make everything, so no bonus

MIN_VOTES = 1000
ALLOWED_TYPES = ['TV', 'Movie', 'OVA', 'ONA']
BLOCKED_GENRES = {'Hentai'}


# ---------- Load and clean ----------
def to_list(value):
    """Turn "['Action', 'Drama']" or "Action, Drama" into a real list."""
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(value)
        return parsed if isinstance(parsed, list) else [str(parsed)]
    except (ValueError, SyntaxError):
        return [part.strip() for part in value.split(',')]


def load_data():
    data = pd.read_csv(DATA_PATH)
    data = data.dropna(subset=['Title', 'Genre'])
    data['Synopsis'] = data['Synopsis'].fillna('')
    data['Rating'] = data['Rating'].fillna(0)
    data['ScoredBy'] = data['ScoredBy'].fillna(0)
    data['Genre'] = data['Genre'].apply(to_list)
    data['Studio'] = data['Studio'].apply(to_list)

    # Some shows are listed more than once: keep the row with the most votes
    data = data.sort_values('ScoredBy', ascending=False).drop_duplicates(subset='Title')

    allowed = data['Genre'].apply(lambda genres: not BLOCKED_GENRES & set(genres))
    return data[allowed].reset_index(drop=True)


dataset = load_data()

# ---------- Turn text into numbers ----------
# Genres are already lists, so the analyzer just passes them through
genre_matrix = TfidfVectorizer(analyzer=lambda genres: genres).fit_transform(dataset['Genre'])
syn_matrix = TfidfVectorizer(stop_words='english', max_df=0.5, min_df=2).fit_transform(dataset['Synopsis'])


# ---------- Titles ----------
def base_name(title):
    """Strip season numbers and subtitles: 'Mob Psycho 100 II' -> 'mob psycho'."""
    name = re.split(r':\s| - ', title.lower())[0]
    name = re.sub(r'\s*\(.*?\)', '', name)                                        # (2011), (TV)
    name = re.sub(r'\s(\d+(st|nd|rd|th)|second|third|final|new)\s+season\b.*', '', name)
    name = re.sub(r'\s(season|part|cour|movie|recap|zoku)\b.*', '', name)
    name = re.sub(r'\s(ii|iii|iv|v)$', '', name)
    name = re.sub(r'\s\d+$', '', name)
    name = re.sub(r'[^\w]+$', '', name)                                           # K-On!! -> k-on
    return name or title.lower()


def find_matches(query):
    """Same name first, including remakes and seasons, otherwise partial matches.
    The dataset is sorted by votes, so the best-known version comes first."""
    query = query.strip().lower()
    if not query:
        return []
    same = dataset.index[dataset['Title'].apply(base_name) == base_name(query)].tolist()
    return same or dataset.index[dataset['Title'].str.lower().str.contains(query, regex=False)].tolist()


def same_franchise(a, b):
    """Compare two base names. One-word names must match exactly,
    so 'monster' doesn't block 'monster musume'."""
    short, long = sorted((a, b), key=len)
    return short == long or (' ' in short and long.startswith(short + ' '))


# ---------- Recommend ----------
def recommend(index, n=5):
    """Return the n best rows for the show at this row number."""
    is_movie = dataset['Type'].iloc[index] == 'Movie'
    w_studio = W_STUDIO_MOVIE if is_movie else W_STUDIO_SERIES
    liked_studios = set(dataset['Studio'].iloc[index])
    same_studio = dataset['Studio'].apply(lambda s: bool(liked_studios & set(s)))

    scores = (
        W_SYN * cosine_similarity(syn_matrix[index], syn_matrix).ravel()
        + W_GENRE * cosine_similarity(genre_matrix[index], genre_matrix).ravel()
        + W_RATING * dataset['Rating'] / 10
        + w_studio * same_studio
    )
    eligible = (dataset['ScoredBy'] >= MIN_VOTES) & dataset['Type'].isin(ALLOWED_TYPES)

    picked, seen = [], [base_name(dataset['Title'].iloc[index])]
    for i in scores[eligible].sort_values(ascending=False).index:
        name = base_name(dataset['Title'].iloc[i])
        if any(same_franchise(name, other) for other in seen):
            continue
        seen.append(name)
        picked.append(i)
        if len(picked) == n:
            break
    return dataset.loc[picked, ['Title', 'Genre', 'Rating']]


# ---------- Ask the user ----------
def choose_show():
    while True:
        matches = find_matches(input('\nWhat anime did you like? '))
        if not matches:
            print("Couldn't find that one. Try the Japanese title or a shorter search.")
            continue
        if len(matches) == 1:
            return matches[0]

        options = matches[:10]
        for number, i in enumerate(options, start=1):
            show = dataset.iloc[i]
            print(f"{number}. {show['Title']} ({show['Type']}, {show['Rating']}/10)")
        choice = input('Which one? (number, or Enter to search again) ').strip()
        if choice in [str(k) for k in range(1, len(options) + 1)]:
            return options[int(choice) - 1]


def main():
    index = choose_show()
    print(f"\nBecause you liked {dataset['Title'].iloc[index]}:")
    for _, show in recommend(index).iterrows():
        print(f"- {show['Title']} ({show['Rating']}/10, {', '.join(show['Genre'])})")


if __name__ == '__main__':
    main()
