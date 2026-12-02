# Project 22: Resume Screening and Job Category Classifier

## 1. Problem Statement

Recruiters receive a large number of resumes for different job positions, making manual resume screening a time-consuming and repetitive process. Identifying the correct job category and extracting relevant skills from each resume can be difficult and inefficient.

The proposed project aims to develop a **Resume Screening and Job Category Classification System** using Machine Learning and Natural Language Processing (NLP).

The system will automatically read uploaded resumes in PDF format, extract their text, clean and process the content, and predict the most suitable job category, such as Data Science, HR, Java Developer, Python Developer, Web Developer, DevOps Engineer, etc.

It will also identify important skills from the resume and display the predicted job category through a simple Streamlit web application.

## 2. Project Objectives

- Automatically extract text from PDF resumes.
- Clean resume text using regular expressions.
- Remove URLs, unnecessary symbols, special characters, and stopwords.
- Convert text into numerical features using TF-IDF.
- Train machine learning models for multi-class classification.
- Predict the job category of an uploaded resume.
- Extract and display important skills from resumes.
- Develop a user-friendly web application using Streamlit.
- Evaluate model performance using accuracy, precision, recall, and F1-score.

## 3. Proposed Solution

**Upload Resume (PDF)**

**Text Extraction**

PyPDF2

**Text Cleaning and Preprocessing**

Regex, stopword removal, normalization

**Feature Extraction**

TF-IDF Vectorization

**Machine Learning Classification**

Logistic Regression / KNN

**Prediction Results**

- Predicted job category
- Extracted top skills
- Classification confidence (if supported)

## 4. Dataset

**Dataset****:** Updated Resume Dataset

**Source****:**

The dataset contains resume text and corresponding job categories.

Example categories:

- Data Science
- HR
- Java Developer
- Python Developer
- Web Designing
- DevOps Engineer
- Testing
- Business Analyst
- Sales
- Database

## 5. Tools and Technologies

| Technology | Purpose |
| --- | --- |
| Python | Programming language |
| Pandas, NumPy | Data processing |
| Matplotlib, Seaborn | Data visualization |
| Regex | Text cleaning |
| NLTK | NLP preprocessing |
| Scikit-learn | Machine learning |
| TF-IDF | Feature extraction |
| Logistic Regression | Classification |
| KNN | Classification |
| PyPDF2 | PDF text extraction |
| Streamlit | Web application |
| Joblib | Model saving and loading |

## 6. Seven-Day Project Plan

| Day | Milestone | Tasks |
| --- | --- | --- |
| Day 1 | Dataset collection | Download dataset, understand columns and structure |
| Day 2 | EDA | Analyze category counts, missing values and class distribution |
| Day 3 | Text preprocessing | Clean text, remove URLs, symbols and stopwords |
| Day 4 | Model training | TF-IDF, train Logistic Regression and KNN |
| Day 5 | Web application | Build Streamlit app with PDF upload and prediction |
| Day 6 | Testing and evaluation | Evaluate accuracy, extract top skills, fix errors |
| Day 7 | Final submission | Prepare report, GitHub repository and project demo |

## 7. Expected Output

**Resume Screening System – Sample Output**

**candidate****\_****resume.pdf**

Uploaded successfully

(Uploaded)

---

**Predicted Job Category**

# Data Science

**Top Extracted Skills**

(Python) (Machine Learning) (SQL) (Pandas) (TensorFlow) (Data Analysis)

Illustrative output, not an actual model prediction.

## 8. Expected Project Deliverables

1. Cleaned and processed resume dataset.
2. Exploratory Data Analysis (EDA) report.
3. Trained machine learning classification model.
4. Saved TF-IDF vectorizer and trained model.
5. PDF resume upload functionality.
6. Streamlit-based resume screening application.
7. Project documentation and final report.
8. GitHub repository with source code.
9. Working project demonstration.

## 9. Stretch Goal – Resume and Job Description Matching

Develop an additional feature that compares an uploaded resume with a given job description.

- Extract text from the resume.
- Accept a job description as input.
- Convert both texts into TF-IDF vectors.
- Calculate cosine similarity.
- Display a similarity score.
- Identify matching and missing skills.

**Example****:**

**Resume–Job Description Matching**

# 82%

Illustrative similarity score

- Matching skills: Python, SQL, Machine Learning
- Missing skills: Power BI, Tableau

_Note: Similarity scores measure textual similarity, not the probability that a candidate is qualified._

## 10. Final Project Outcome

The final application will provide an automated resume screening solution that reduces manual screening effort, identifies relevant skills, and classifies resumes into suitable job categories using Natural Language Processing and Machine Learning.

**Project Title for Submission****:** AI-Based Resume Screening and Job Category Classification Using Machine Learning.

**Recommendation****:** Use Logistic Regression with TF-IDF as your primary model and KNN as a comparison model. Evaluate both using macro F1-score as well as accuracy, especially if the resume categories are imbalanced.
