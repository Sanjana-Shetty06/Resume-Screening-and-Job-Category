# 📄 Resume Screening and Job Category Classifier

## 📌 Project Overview

The Resume Screening and Job Category Classifier is a Machine Learning project that predicts the suitable job category based on the resume text provided by the user.

This project uses Natural Language Processing (NLP) techniques to clean resume text and TF-IDF Vectorization to convert text into numerical features. A trained Machine Learning model is used to predict the job category.

The application is developed using Streamlit, which provides a simple and user-friendly web interface.

## 🎯 Objectives

- To analyze and process resume text.
- To clean resume data using Regex.
- To convert text into numerical features using TF-IDF.
- To predict suitable job categories using Machine Learning.
- To develop a simple and interactive Streamlit application.

## 🛠️ Technologies Used

- Python
- Machine Learning
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Regex
- Streamlit
- Joblib

## 📂 Project Structure

```text
Resume-Screening-and-Job-Category/
│
├── app/
│   ├── app.py
│   ├── resume_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── README.md
└── requirements.txt
```

## ⚙️ Features

- Simple and user-friendly interface.
- Resume text input.
- Resume text cleaning.
- TF-IDF text vectorization.
- Job category prediction.
- Instant prediction output.
- Streamlit-based web application.

## 🧠 Working Process

1. The user enters resume details in the text area.
2. The application cleans the resume text using Regex.
3. The cleaned text is converted into numerical features using the TF-IDF vectorizer.
4. The trained Machine Learning model predicts the job category.
5. The predicted category is displayed on the screen.

## 🚀 Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/Resume-Screening-and-Job-Category.git
```

### Step 2: Navigate to the Project Folder

```bash
cd Resume-Screening-and-Job-Category
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

```bash
cd app
streamlit run app.py
```

The application will open in your web browser.

## 📊 Application Usage

1. Open the Resume Screening application.
2. Paste your resume details into the "Your Resume" text area.
3. Click the "Predict Job Category" button.
4. View the predicted job category.

## 📌 Example Input

```text
Name: John

Skills:
Python, Machine Learning, Data Science,
SQL, Pandas, NumPy

Education:
Bachelor of Computer Applications

Experience:
Worked on Machine Learning projects
and data analysis.
```

## 📌 Example Output

```text
Predicted Job Category: 💼 Data Science
```

*Note: The output depends on the trained Machine Learning model.*

## 📁 Dataset

Dataset: Updated Resume Dataset

Source: Kaggle

https://www.kaggle.com/datasets/jillanisofttech/updated-resume-dataset

## 🔮 Future Enhancements

- Add PDF resume upload functionality.
- Extract resume text automatically from PDF files.
- Display important skills from resumes.
- Add job description matching.
- Improve prediction accuracy.
- Develop a more advanced resume screening interface.

## 👨‍💻 Project Information

**Project Title:** Resume Screening and Job Category Classifier

**Domain:** Artificial Intelligence and Machine Learning

**Application:** Streamlit Web Application

**Language:** Python

## 📜 Conclusion

The Resume Screening and Job Category Classifier is a Machine Learning application that simplifies resume screening by predicting suitable job categories from resume text. It uses Regex, TF-IDF Vectorization, and a trained Machine Learning model to provide predictions through a simple Streamlit interface.
