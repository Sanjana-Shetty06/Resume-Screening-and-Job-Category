#!/usr/bin/env python
# coding: utf-8

# # step 1# import data set

# In[4]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import re

sns.set_style("whitegrid")

# Load dataset
df = pd.read_csv("C:\\Users\\Dell\\Downloads\\archive (1)\\UpdatedResumeDataSet.csv")

print(df.shape)
df.head()


# In[ ]:





# ## Step 1 – Understand the project
# 
# | Question | Answer |
# |---|---|
# | Target | **Category** – the job category of the resume |
# | Task | **Classification** – the answer is a category (Data Science, HR, Java Developer, etc.) |
# | Features (clues) | Resume text, skills, education, experience, qualifications |
# | Measures | **Accuracy**, Precision, Recall and F1-score |
# | User | An HR company selecting suitable candidates for different job roles |

# # step 2# missing values

# In[5]:


print("\n missing values\n", df.isnull().sum())


# # Duplicate rows"

# In[6]:


print("\nDuplicate rows",df.duplicated().sum())


# In[7]:


sns.histplot(df["Category"],bins=40,kde=True)

plt.show()


# # boxplot

# In[8]:


sns.boxplot(data=df, x="Category", y=df.groupby("Category").cumcount())
plt.title("Resume Distribution by Job Category")
plt.xticks(rotation=90)
plt.show()

print(df.groupby("Category").size())


# In[9]:


sns.countplot(data=df, y="Category")
plt.title("Resume Count: Different Job Categories")
plt.show()

print(df.groupby("Category").size())


# # scatterplot

# In[10]:


sns.scatterplot(
    data=df,
    x=df.groupby("Category").cumcount(),
    y=df.groupby("Category").cumcount(),
    hue="Category",
    alpha=0.7
)

plt.title("Resume Distribution by Job Category")
plt.xlabel("Resume Index")
plt.ylabel("Resume Index")
plt.show()


# # countplot

# In[11]:


sns.countplot(data=df, x="Category")

plt.title("Resume Count by Job Category")
plt.xlabel("Job Category")
plt.ylabel("Number of Resumes")
plt.xticks(rotation=90)
plt.show()


# # # Correlation heatmap

# In[12]:


# Display dataset size
print("Number of Rows:", df.shape[0])
print("Number of Columns:", df.shape[1])

# Display column names
print("Column Names:", df.columns.tolist())


# # Step 3 – Understand the dataset

# In[13]:


df.info()


df.describe(include="all")


# In[14]:


print("Missing Values:")
print(df.isnull().sum())

# Check duplicate rows
print("Duplicate Rows:", df.duplicated().sum())

# Display target categories
print("Job Categories:")
print(df["Category"].value_counts())


# # Step 4 – Project dataset details
# 

# In[15]:


print("Project: Resume Screening and Job Category Classifier")
print("Source: Updated Resume Dataset - Kaggle")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])
print("Target Column: Category")
print("Target Values:", df["Category"].unique())
print("Input Column: Resume")


# # Step 5 – Exploratory Data Analysis (EDA)

# In[16]:


plt.figure(figsize=(12, 6))

df["Category"].value_counts().plot(
    kind="bar",
    color="skyblue"
)

plt.title("Number of Resumes by Job Category")
plt.xlabel("Job Category")
plt.ylabel("Number of Resumes")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()


# # Chart 2: Job category distribution

# In[17]:


# Pie chart
plt.figure(figsize=(9, 9))

df["Category"].value_counts().plot(
    kind="pie",
    autopct="%1.1f%%"
)

plt.title("Job Category Distribution")
plt.ylabel("")
plt.show()


# # Chart 3: Top job categories

# In[18]:


# Top 10 job categories
top_categories = df["Category"].value_counts().head(10)

plt.figure(figsize=(10, 5))
sns.barplot(
    x=top_categories.values,
    y=top_categories.index
)

plt.title("Top 10 Job Categories")
plt.xlabel("Number of Resumes")
plt.ylabel("Category")
plt.show()


# # Step 6 – Clean the resume text

# In[19]:


# Remove rows with missing values
df = df.dropna(subset=["Category", "Resume"]).copy()

# Remove extra spaces from category names
df["Category"] = df["Category"].astype(str).str.strip()

# Remove duplicate records
df = df.drop_duplicates(subset=["Category", "Resume"]).copy()

# Reset index
df = df.reset_index(drop=True)

# Check dataset after cleaning
print("Rows after cleaning:", df.shape[0])
print("Columns after cleaning:", df.shape[1])
print("Missing values:\n", df.isnull().sum())
print("Duplicate rows:", df.duplicated(subset=["Category", "Resume"]).sum())


# # Step 7 – Resume length analysis

# In[20]:


# Calculate resume length
df["Resume_Length"] = df["Resume"].apply(len)

# Display resume length details
print(df["Resume_Length"].describe())


# In[21]:


import re

# Clean resume text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"\S+@\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# Apply cleaning
df["clean_text"] = df["Resume"].apply(clean_text)

# Display cleaned data
df[["clean_text", "Category"]].head()


# # Step 8– Split the dataset into training and testing

# In[22]:


# Import train_test_split
from sklearn.model_selection import train_test_split

# Define input and target
X = df["clean_text"]
y = df["Category"]

# Split dataset into training and testing
X_train_text, X_test_text, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Display split sizes
print("Training Data:", X_train_text.shape[0])
print("Testing Data:", X_test_text.shape[0])


# # step 9 – Apply TF-IDF vectorization
# 

# In[23]:


# Import TF-IDF
from sklearn.feature_extraction.text import TfidfVectorizer

# Create TF-IDF vectorizer
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2)
)

# Fit and transform training data
X_train = tfidf.fit_transform(X_train_text)

# Transform testing data
X_test = tfidf.transform(X_test_text)

# Display shape
print("Training TF-IDF Shape:", X_train.shape)
print("Testing TF-IDF Shape:", X_test.shape)


# # step 10 tarin

# In[24]:


# Import Logistic Regression
from sklearn.linear_model import LogisticRegression

# Create model
lr_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

# Train model
lr_model.fit(X_train, y_train)

# Predict test data
lr_pred = lr_model.predict(X_test)

print("Logistic Regression Model Trained Successfully")


# # step 11 train KNN model

# In[25]:


# Import KNN
from sklearn.neighbors import KNeighborsClassifier

# Create KNN model
knn_model = KNeighborsClassifier(
    n_neighbors=5,
    metric="cosine",
    algorithm="brute"
)

# Train model
knn_model.fit(X_train, y_train)

# Predict test data
knn_pred = knn_model.predict(X_test)

print("KNN Model Trained Successfully")


# #  step 12 evaluation

# In[26]:


# Import evaluation metrics
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
# Logistic Regression evaluation
print("LOGISTIC REGRESSION RESULTS")

print("Accuracy:",
      accuracy_score(y_test, lr_pred))

print("Precision:",
      precision_score(y_test, lr_pred, average="weighted", zero_division=0))

print("Recall:",
      recall_score(y_test, lr_pred, average="weighted", zero_division=0))

print("F1 Score:",
      f1_score(y_test, lr_pred, average="weighted", zero_division=0))

print("\nClassification Report:")
print(classification_report(y_test, lr_pred, zero_division=0))
# KNN evaluation
print("KNN RESULTS")

print("Accuracy:",
      accuracy_score(y_test, knn_pred))

print("Precision:",
      precision_score(y_test, knn_pred, average="weighted", zero_division=0))

print("Recall:",
      recall_score(y_test, knn_pred, average="weighted", zero_division=0))

print("F1 Score:",
      f1_score(y_test, knn_pred, average="weighted", zero_division=0))

print("\nClassification Report:")
print(classification_report(y_test, knn_pred, zero_division=0))


# In[33]:


# Train Logistic Regression Model

from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(max_iter=1000)

lr_model.fit(X_train, y_train)

lr_pred = lr_model.predict(X_test)


# # Confusion matrix for Logistic Regression

# In[35]:


# Confusion Matrix for Logistic Regression

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

labels = lr_model.classes_

cm = confusion_matrix(
    y_test,
    lr_pred,
    labels=labels
)

plt.figure(figsize=(15, 12))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=labels,
    yticklabels=labels
)

plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()


# # svm

# In[36]:


# Import SVM
from sklearn.svm import LinearSVC

# Create SVM model
svm_model = LinearSVC(random_state=42)

# Train SVM
svm_model.fit(X_train, y_train)

# Predict
svm_pred = svm_model.predict(X_test)

# Create model comparison table
comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "KNN",
        "SVM"
    ],

    "Accuracy": [
        accuracy_score(y_test, lr_pred),
        accuracy_score(y_test, knn_pred),
        accuracy_score(y_test, svm_pred)
    ],

    "Precision": [
        precision_score(y_test, lr_pred, average="weighted", zero_division=0),
        precision_score(y_test, knn_pred, average="weighted", zero_division=0),
        precision_score(y_test, svm_pred, average="weighted", zero_division=0)
    ],

    "Recall": [
        recall_score(y_test, lr_pred, average="weighted", zero_division=0),
        recall_score(y_test, knn_pred, average="weighted", zero_division=0),
        recall_score(y_test, svm_pred, average="weighted", zero_division=0)
    ]
})

# Display results in percentage
comparison[["Accuracy", "Precision", "Recall"]] = (
    comparison[["Accuracy", "Precision", "Recall"]] * 100
).round(2)

print(comparison)


# In[37]:


# Chart 1: Resume Category Distribution

plt.figure(figsize=(10, 5))

df["Category"].value_counts().plot(
    kind="bar",
    color="teal"
)

plt.title("Resume Distribution by Job Category")
plt.xlabel("Job Category")
plt.ylabel("Number of Resumes")
plt.xticks(rotation=90)
plt.tight_layout()

plt.savefig("chart1_category_distribution.png", dpi=300)
plt.show()


# # Model 1 – Logistic Regression
# 

# In[48]:


# Model 1: Logistic Regression

# Import libraries
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Select input and target
X = df["clean_text"]
y = df["Category"]

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF Vectorization
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

x_train = tfidf.fit_transform(x_train)
x_test = tfidf.transform(x_test)

# Create model
lr_model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

# Train model
lr_model.fit(x_train, y_train)

# Predict test data
lr_pred = lr_model.predict(x_test)

# Evaluate model
print("LOGISTIC REGRESSION RESULTS")

print("Accuracy:",
      accuracy_score(y_test, lr_pred) * 100, "%")

print("Precision:",
      precision_score(y_test, lr_pred,
                      average="weighted", zero_division=0) * 100, "%")

print("Recall:",
      recall_score(y_test, lr_pred,
                   average="weighted", zero_division=0) * 100, "%")

print("F1 Score:",
      f1_score(y_test, lr_pred,
               average="weighted", zero_division=0) * 100, "%")

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, lr_pred, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    lr_pred,
    labels=lr_model.classes_
)

plt.figure(figsize=(15, 12))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=lr_model.classes_,
    yticklabels=lr_model.classes_
)

plt.title("Logistic Regression Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()


# In[ ]:





# # Model 2 – KNN
# 

# In[46]:


# Model 2: KNN

# Import library
from sklearn.neighbors import KNeighborsClassifier

# Create KNN model
knn_model = KNeighborsClassifier(
    n_neighbors=5,
    metric="cosine",
    algorithm="brute"
)

# Train model
knn_model.fit(X_train, y_train)

# Predict test data
knn_pred = knn_model.predict(X_test)

# Evaluate model
print("KNN RESULTS")

print("Accuracy:",
      accuracy_score(y_test, knn_pred) * 100, "%")

print("Precision:",
      precision_score(y_test, knn_pred,
                      average="weighted", zero_division=0) * 100, "%")

print("Recall:",
      recall_score(y_test, knn_pred,
                   average="weighted", zero_division=0) * 100, "%")

print("F1 Score:",
      f1_score(y_test, knn_pred,
               average="weighted", zero_division=0) * 100, "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, knn_pred, zero_division=0))


# # Model 3 – SVM
# 

# In[ ]:


# Model 2: K-Nearest Neighbors (KNN)

# Import libraries
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Split data
X = df["clean_text"]
y = df["label"]

x_train, x_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# TF-IDF Vectorization
tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000
)

x_train = tfidf.fit_transform(x_train)
x_test = tfidf.transform(x_test)

# Create model
knn_model = KNeighborsClassifier(
    n_neighbors=5
)

# Train model
knn_model.fit(x_train, y_train)

# Predict test data
knn_pred = knn_model.predict(x_test)

# Evaluate model
print("KNN RESULTS")

print("Accuracy:",
      accuracy_score(y_test, knn_pred) * 100, "%")

print("Precision:",
      precision_score(y_test, knn_pred,
                      average="weighted", zero_division=0) * 100, "%")

print("Recall:",
      recall_score(y_test, knn_pred,
                   average="weighted", zero_division=0) * 100, "%")

print("F1 Score:",
      f1_score(y_test, knn_pred,
               average="weighted", zero_division=0) * 100, "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, knn_pred, zero_division=0))

# Confusion Matrix
cm = confusion_matrix(
    y_test,
    knn_pred,
    labels=knn_model.classes_
)

plt.figure(figsize=(15, 12))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=knn_model.classes_,
    yticklabels=knn_model.classes_
)

plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.xticks(rotation=90)
plt.yticks(rotation=0)

plt.tight_layout()
plt.show()


# In[99]:


# Model 3: SVM

# Import library
from sklearn.svm import LinearSVC

# Create SVM model
svm_model = LinearSVC(random_state=42)

# Train model
svm_model.fit(X_train, y_train)

# Predict test data
svm_pred = svm_model.predict(X_test)

# Evaluate model
print("SVM RESULTS")

print("Accuracy:",
      accuracy_score(y_test, svm_pred) * 100, "%")

print("Precision:",
      precision_score(y_test, svm_pred,
                      average="weighted", zero_division=0) * 100, "%")

print("Recall:",
      recall_score(y_test, svm_pred,
                   average="weighted", zero_division=0) * 100, "%")

print("F1 Score:",
      f1_score(y_test, svm_pred,
               average="weighted", zero_division=0) * 100, "%")

# Classification report
print("\nClassification Report:")
print(classification_report(y_test, svm_pred, zero_division=0))


# In[33]:


from sklearn.feature_extraction.text import CountVectorizer


for category in df["Category"].unique():

    cv = CountVectorizer(stop_words="english", max_features=8)

    cv.fit(df.loc[df["Category"] == category, "Resume"])

    print(f"{category:25s}: {', '.join(cv.get_feature_names_out())}")


# # text clean

# In[32]:


import re


df = df.drop_duplicates(subset="Resume")

def clean_text(text):
    text = str(text).lower()


    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"\S+@\S+", " ", text)

 
    text = re.sub(r"[^a-z\s]", " ", text)

 
    text = re.sub(r"\s+", " ", text).strip()

    return text

df["clean_text"] = df["Resume"].apply(clean_text)


df[["Resume", "clean_text", "Category"]].head()


# # Separate features and target

# In[36]:


from sklearn.model_selection import train_test_split

x = df["clean_text"]
y = df["Category"] 

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Resumes:", len(x_train))
print("Testing Resumes:", len(x_test))


# # Convert resume text into numerical features using TF-IDF Vectorization

# In[100]:


from sklearn.feature_extraction.text import TfidfVectorizer


tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=10000,
    ngram_range=(1, 2)
)


x_train_vect = tfidf.fit_transform(x_train)
x_test_vect = tfidf.transform(x_test)


print("Each sentence is now a row of",
      x_train_vect.shape[1], "numbers")

print("Training shape:", x_train_vect.shape)
print("Testing shape:", x_test_vect.shape)


# # Import machine learning models and evaluation metrics for resume classification

# In[39]:


from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# In[41]:


models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": LinearSVC()
}


# In[42]:


results = []


for name, model in models.items():

    model.fit(x_train_vect, y_train)

    pred = model.predict(x_test_vect)

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, average="macro", zero_division=0),
        "Recall": recall_score(y_test, pred, average="macro", zero_division=0),
        "F1": f1_score(y_test, pred, average="macro", zero_division=0)
    })


results = pd.DataFrame(results)


results = results.round(3).sort_values("F1", ascending=False)


results


# # Evaluate the best model and display its classification performance

# In[43]:


from sklearn.metrics import classification_report, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

best_name = results.iloc[0]["Model"]
best_model = models[best_name]

pred = best_model.predict(x_test_vect)

print("Best Model:", best_name)

print(classification_report(y_test, pred, zero_division=0))


# # Visualize the confusion matrix to evaluate the best model's prediction performance

# In[101]:


import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

# Create confusion matrix
fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    pred,
    ax=ax,
    cmap="Blues",
    xticks_rotation=45
)

# Add title
plt.title(f"Confusion Matrix - {best_name}")

plt.tight_layout()
plt.show()


# # Compare training and testing F1 scores to check model performance and overfitting

# In[102]:


from sklearn.metrics import f1_score


train_pred = best_model.predict(x_train_vect)


print("Train F1:", round(
    f1_score(y_train, train_pred, average="macro"), 3
))

print("Test F1:", round(
    f1_score(y_test, pred, average="macro"), 3
))


# # Predict and classify new resumes based on their skills and job categories

# In[46]:


new = [
    "Experienced Python developer with machine learning and data science skills",
    "Java developer skilled in Spring Boot and database management",
    "HR professional with recruitment employee management and training skills",
    "Web developer skilled in HTML CSS JavaScript and Bootstrap"
]

new_vect = tfidf.transform([clean_text(s) for s in new])

new_pred = best_model.predict(new_vect)

for resume, p in zip(new, new_pred):
    print(f"{p:25s} <- {resume}")


# # Compare training and testing F1 scores to evaluate model performance and overfitting

# In[105]:


# Calculate training F1 score
train_pred = best_model.predict(x_train_vect)

print("Train F1:", round(
    f1_score(y_train, train_pred, average="macro"), 3
))

# Calculate testing F1 score
print("Test F1:", round(
    f1_score(y_test, pred, average="macro"), 3
))


# In[ ]:




