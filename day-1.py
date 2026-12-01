#!/usr/bin/env python
# coding: utf-8

# In[6]:


import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("C:\\Users\\Dell\\Downloads\\archive (1)\\UpdatedResumeDataSet.csv")

print("Dataset Shape:", df.shape)
print("\nDataset Information:")
print(df.info())
print("\nFirst Five Records:")
print(df.head())
sns.histplot(df["Category"])


# In[7]:


df["Resume_Length"] = df["Resume"].astype(str).apply(len)

plt.figure(figsize=(10, 6))

sns.boxplot(
    y=df["Resume_Length"],
    color="skyblue"
)

plt.title("Box Plot of Resume Length")
plt.ylabel("Resume Length (Characters)")
plt.show()


# In[8]:


fig, axes = plt.subplots(1, 2, figsize=(20, 7))

sns.countplot(
    data=df,
    y="Category",
    order=df["Category"].value_counts().index,
    ax=axes[0],
    palette="viridis"
)

axes[0].set_title("Resume Category Count")
axes[0].set_xlabel("Count")
axes[0].set_ylabel("Category")

sns.boxplot(
    y=df["Resume_Length"],
    ax=axes[1],
    color="orange"
)

axes[1].set_title("Resume Length Box Plot")
axes[1].set_ylabel("Length (Characters)")

plt.tight_layout()
plt.show()


# In[ ]:




