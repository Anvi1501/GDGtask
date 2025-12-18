import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("netflix_titles.csv")

print(df.head(10))
print(df.shape)
df.info()

print(df["show_id"].duplicated().any())
print(df["show_id"].duplicated().sum())
df = df.drop_duplicates(subset=["show_id"])

df = df.drop(columns=["description"])

print(df.isnull().sum())    #print missing values

df["country"] = df["country"].fillna("Unknown")

df["director"] = df["director"].fillna("No Director Listed")
df["duration_num"] = df["duration"].str.extract(r"(\d+)").astype(float)
#duration of movies
df["duration_minutes"] = np.where(
    df["type"] == "Movie",
    df["duration_num"],
    np.nan
)
#no. of seasons in case of series
df["seasons"] = np.where(
    df["type"] == "TV Show",
    df["duration_num"],
    np.nan
)
print("=======duration========")
df = df.drop(columns=["duration_num"])

df["Is_Recent"] = np.where(df["release_year"] >= 2015, 1, 0)  


plt.figure()
sns.countplot(x="type", data=df)
plt.title("Movies vs TV Shows on Netflix")
plt.xlabel("Type")
plt.ylabel("Count")
plt.show()


plt.figure()
plt.hist(df["release_year"], bins=40)
plt.title("Release Year Distribution")
plt.xlabel("Release Year")
plt.ylabel("Number of Titles")
plt.show()



top_countries = df["country"].value_counts().head(10)

plt.figure()
top_countries.plot(kind="bar")
plt.title("Top 10 Countries with Most Content")
plt.xlabel("Country")
plt.ylabel("Number of Titles")
plt.show()



plt.figure()
sns.boxplot(
    x="Is_Recent",
    y="duration_minutes",
    data=df[df["type"] == "Movie"]
)
plt.title("Movie Duration: Recent vs Old")
plt.xlabel("Is Recent (1 = Yes, 0 = No)")
plt.ylabel("Duration in Minutes")
plt.show()


num_df = df[["release_year", "duration_minutes", "seasons", "Is_Recent"]]

plt.figure(figsize=(8, 6))
sns.heatmap(num_df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()
