# Resume Screening Using Machine Learning

## Overview

This project uses Natural Language Processing (NLP) and machine learning classification algorithms to automatically categorize resumes into different job roles. The system analyzes resume text, skills, education, and experience to predict the most suitable job category.

## Project Objective

To build an intelligent resume screening system that helps HR teams automatically classify and organize resumes, reducing manual screening effort and improving recruitment efficiency.

## Machine Learning Type

**Natural Language Processing (NLP) + Supervised Learning Classification**

## Algorithms Used

- Naive Bayes Classifier
- Logistic Regression
- Support Vector Machine (SVM)
- Random Forest Classifier

## Dataset Features

- Resume Text
- Skills
- Experience
- Education
- Job Category (Target Variable)

## Project Workflow

1. Load the resume dataset
2. Clean and preprocess text data
3. Remove special characters and unnecessary words
4. Convert text data into numerical features using TF-IDF Vectorization
5. Split dataset into training and testing sets
6. Train multiple machine learning classification models
7. Predict resume categories
8. Evaluate model performance

## NLP Techniques Used

- Text Cleaning
- Lowercasing
- Stopword Removal
- TF-IDF Vectorization
- Text Feature Extraction

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Joblib

## Machine Learning Models

### Naive Bayes

Used as a baseline NLP classification model because it performs well with text-based problems.

### Logistic Regression

A strong linear classification algorithm for high-dimensional text features.

### Support Vector Machine

Effective for separating text categories using TF-IDF features.

### Random Forest

An ensemble learning algorithm used for improving prediction performance.

## Project Structure

```
Project_5_Resume_Screening_ML
│
├── data/
│   └── resume_data.csv
│
├── charts/
│   ├── category_distribution.png
│   ├── model_comparison.png
│   └── confusion_matrix.png
│
├── reports/
│   └── resume_screening_report.txt
│
├── models/
│   └── best_model.pkl
│
├── generate_dataset.py
├── main.py
├── README.md
└── requirements.txt
```

## Output

- Resume category prediction
- Text preprocessing pipeline
- TF-IDF feature extraction
- Model performance comparison
- Confusion matrix visualization
- Saved trained classification model
- Automated performance report

## Skills Learned

- Natural Language Processing
- Text Data Cleaning
- Feature Extraction using TF-IDF
- Classification Modeling
- Model Evaluation
- HR Analytics
- Machine Learning Workflow

## Future Improvements

- Train on a larger real-world resume dataset.
- Use advanced NLP models like BERT.
- Build a resume ranking system.
- Deploy as an HR recruitment web application.
- Add keyword matching and skill extraction.

## Conclusion

This project demonstrates an end-to-end NLP-based machine learning pipeline for resume classification. It combines text preprocessing, feature extraction, classification algorithms, and evaluation techniques to automate resume screening in HR applications.
