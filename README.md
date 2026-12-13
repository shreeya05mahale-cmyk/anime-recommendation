# anime-recommendation
Find out what anime you should watch next! 🩷

## What the project does
It asks you three basic questions, what anime have you watched, what do you want to feel and how many episodes long. Based on your answers, the system gives you the closest match.

## Dataset
- Anime Database for Recommendation system by vishal mane. 
- Download it and place it at "data/Anime_csv". 
- Data is about 6 years old, so recent anime (roughly 2020 onward) aren't included.
- Rows with missing genres are removed.
- Genres included are Comedy, Action, Fantasy, Adventure, Drama, Sci-Fi, Kids, Music, Shounen, Romance, Slice of Life, School, Supernatural, Hentai, Magic, Historical, Mecha, Seinen, Ecchi, Sports, Shoujo, Mystery, Parody, Super Power, Military, Space, Demons, Horror, Dementia, Martial Arts, Harem, Game, Psychological, Police, Thriller, Samurai, Vampire, Cars, Shounen Ai, Josei, Shoujo Ai, Yaoi, Yuri          

## How it works
- Question 1: What anime have you watched? This helps the model find shows similar to this.
- Question 2: What do you want to feel? This helps the model find shows that have genre for the mood you want.
- Question 3: How many episodes? Self-explanatory. 
- It uses genre similarity (TF-IDF and cosine similarity)

## Future improvements 
- Sequel filter only matches titles that start with the watched show's name (e.g. Code Geass spin-offs can slip through). Plan: filter by franchise name before the colon.
- Input given by the user should match the rows in the CSV regardless of the case as long as it is present and consider all rows with the matching text.