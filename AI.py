import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MultiLabelBinarizer


df = pd.read_csv('imdb_top_1000.csv')

df.drop(['Poster_Link', 'Released_Year', 'Certificate', 'Runtime', 'IMDB_Rating', 'Overview', 'Meta_score', 'Star4', 'No_of_Votes', 'Gross'], inplace=True, axis=1)

# Delete Spaces
df['Genre_List'] = df['Genre'].apply(lambda x: [g.strip() for g in x.split(',')])
mlb_genre = MultiLabelBinarizer()
genre_encoded = mlb_genre.fit_transform(df['Genre_List'])
genre_df = pd.DataFrame(genre_encoded, columns=mlb_genre.classes_)

# 3. آماده‌سازی کارگردان و ستاره‌ها (One-Hot Encoding واقعی)
# به جای LabelEncoder از این روش استفاده می‌کنیم تا فاصله ریاضی اشتباه نشود
df['Director_List'] = df['Director'].apply(lambda x: [x.replace(" ", "_")])
df['Stars_List'] = df[['Star1', 'Star2', 'Star3']].apply(lambda x: [s.replace(" ", "_") for s in x], axis=1)

# ترکیب ستاره‌ها و کارگردان در یک لیست بزرگ برای انکودینگ
df['All_People'] = df['Director_List'] + df['Stars_List']

mlb_people = MultiLabelBinarizer()
people_encoded = mlb_people.fit_transform(df['All_People'])
people_df = pd.DataFrame(people_encoded, columns=mlb_people.classes_)

# print(people_df)

# 4. ترکیب ویژگی‌ها با اعمال وزن (Weighting)
# فرض می‌کنیم می‌خواهیم ژانر وزن بیشتری داشته باشد تا دقت حفظ شود
# اما کارگردان و ستاره هم اثرگذار باشند.
W_GENRE = 2.0  # وزن ژانر
W_PEOPLE = 1.0 # وزن افراد (کارگردان و ستاره)

# ضرب کردن ستون‌ها در وزن‌های مربوطه
genre_weighted = genre_df * W_GENRE
people_weighted = people_df * W_PEOPLE

# ترکیب نهایی ماتریس ویژگی‌ها
final_features = np.hstack((genre_weighted.values, people_weighted.values))

# 5. اجرای سیستم پیشنهاددهنده (تک مرحله‌ای و دقیق‌تر)
# استفاده از cosine similarity برای داده‌های sparse بسیار بهتر است
model = NearestNeighbors(n_neighbors=6, metric='cosine')
model.fit(final_features)

# تست برای فیلم شماره 842
target_idx = 842
distances, indices = model.kneighbors([final_features[target_idx]], return_distance=True)

print(f"Recommended movies for '{df.iloc[target_idx]['Series_Title']}':\n")
for idx in indices[0]:
    if idx != target_idx: # حذف خود فیلم از لیست
        print(f"- {df.iloc[idx]['Series_Title']} | Genre: {df.iloc[idx]['Genre']} | Director: {df.iloc[idx]['Director']}")
