import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer

df = pd.read_csv('imdb_top_1000.csv')
df.drop(['Poster_Link', 'Released_Year', 'Certificate', 'Runtime', 'IMDB_Rating', 'Overview', 'Meta_score', 'Star4', 'No_of_Votes', 'Gross'], inplace=True, axis=1)
for col in ['Director', 'Star1', 'Star2', 'Star3']:
    df[col] = df[col].str.replace(" ", "_")

df['Genre'] = df['Genre'].str.replace(' ', '')


director_encoder = MultiLabelBinarizer()
director_onehot_df = pd.DataFrame(director_encoder.fit_transform(df['Director']))

star_one_encoder = MultiLabelBinarizer()
star_one_onehot_df = pd.DataFrame(star_one_encoder.fit_transform(df['Star1']))

star_two_encoder = MultiLabelBinarizer()
star_two_onehot_df = pd.DataFrame(star_two_encoder.fit_transform(df['Star2']))

star_three_encoder = MultiLabelBinarizer()
star_three_onehot_df = pd.DataFrame(star_three_encoder.fit_transform(df['Star3']))


movieGenre = ['Action', 'Adventure', 'Animation', 'Biography', 'Comedy', 'Crime',
       'Drama', 'Family', 'Fantasy', 'Film-Noir', 'History', 'Horror',
       'Music', 'Musical', 'Mystery', 'Romance', 'Sci-Fi', 'Sport',
       'Thriller', 'War', 'Western']

allData = []
for i in df.index:
    rGenre = df["Genre"][i].split(",")
    allData.append(rGenre)

moviegenre_encoder = MultiLabelBinarizer()
moviegenre_onehot_df = pd.DataFrame(moviegenre_encoder.fit_transform(allData))

genre_w = 2.0
director_w = 1.2
star_one_w = 1.2
star_two_w = 1.1
star_three_w = 1.0


genres = moviegenre_onehot_df * genre_w
directors = director_onehot_df * director_w
starone = star_one_onehot_df * star_one_w
startwo = star_two_onehot_df * star_two_w
starthree = star_three_onehot_df * star_three_w

completeDf = np.hstack((genres.values,directors.values, starone.values, startwo.values ,starthree.values))


# n_n_g = NearestNeighbors(n_neighbors=25)
# n_n_g.fit(onehotDf.values.tolist())
# g_similarities = n_n_g.kneighbors([onehotDf.iloc[842].tolist(),], return_distance=False)
# nnDf = digit_df.iloc[g_similarities[0]]


n_n = NearestNeighbors(n_neighbors=6)
# print(df.iloc[842].tolist())
n_n.fit(completeDf)


target_index = int(input("Enter The Index of the Moive: "))

similarities = n_n.kneighbors([completeDf[target_index]], return_distance=False)

for s in similarities[0]:
    if s == target_index:
        print(f"\nYour Movie:\n{df.iloc[s]}")
    else:
        print(f"\nIndex({s}) Movie:\n{df.iloc[s]}")
