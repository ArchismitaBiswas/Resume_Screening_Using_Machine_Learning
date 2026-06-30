import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import re

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import MultinomialNB

from sklearn.linear_model import LogisticRegression

from sklearn.svm import SVC

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


df = pd.read_csv("data/resume_data.csv")


print("\n===== RESUME SCREENING USING ML =====\n")


print(df.head())


print("\nDataset Shape:")
print(df.shape)


print("\nMissing Values:")
print(df.isnull().sum())


# Remove missing values

df = df.dropna()


def clean_text(text):

    text = text.lower()

    text = re.sub(
        r'[^a-zA-Z]',
        ' ',
        text
    )

    text = re.sub(
        r'\s+',
        ' ',
        text
    )

    return text



df["Clean Resume"] = df["Resume Text"].apply(clean_text)


plt.figure(figsize=(8,5))


df["Job Category"].value_counts().plot(
    kind="bar"
)


plt.title(
    "Resume Category Distribution"
)


plt.xlabel(
    "Job Category"
)


plt.ylabel(
    "Number of Resumes"
)


plt.xticks(rotation=45)


plt.savefig(
    "charts/category_distribution.png"
)


plt.show()



tfidf = TfidfVectorizer(
    stop_words="english",
    max_features=3000
)


X = tfidf.fit_transform(
    df["Clean Resume"]
)



y = df["Job Category"]



print("\nTF-IDF Shape:")
print(X.shape)



X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42

)


nb = MultinomialNB()


lr = LogisticRegression(
    max_iter=1000
)


svm = SVC(
    kernel="linear"
)


rf = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)


nb.fit(
    X_train,
    y_train
)


lr.fit(
    X_train,
    y_train
)


svm.fit(
    X_train,
    y_train
)


rf.fit(
    X_train,
    y_train
)

nb_pred = nb.predict(
    X_test
)


lr_pred = lr.predict(
    X_test
)


svm_pred = svm.predict(
    X_test
)


rf_pred = rf.predict(
    X_test
)


def evaluate(name, prediction):


    accuracy = accuracy_score(
        y_test,
        prediction
    )


    precision = precision_score(
        y_test,
        prediction,
        average="weighted"
    )


    recall = recall_score(
        y_test,
        prediction,
        average="weighted"
    )


    f1 = f1_score(
        y_test,
        prediction,
        average="weighted"
    )


    print("\n",name)

    print(
        "Accuracy:",
        round(accuracy,3)
    )

    print(
        "Precision:",
        round(precision,3)
    )

    print(
        "Recall:",
        round(recall,3)
    )

    print(
        "F1 Score:",
        round(f1,3)
    )


    return accuracy


nb_acc = evaluate(
    "Naive Bayes",
    nb_pred
)


lr_acc = evaluate(
    "Logistic Regression",
    lr_pred
)


svm_acc = evaluate(
    "Support Vector Machine",
    svm_pred
)


rf_acc = evaluate(
    "Random Forest",
    rf_pred
)



comparison = pd.DataFrame({

    "Model":[
        "Naive Bayes",
        "Logistic Regression",
        "SVM",
        "Random Forest"
    ],


    "Accuracy":[
        nb_acc,
        lr_acc,
        svm_acc,
        rf_acc
    ]

})


print("\nMODEL COMPARISON")

print(comparison)



plt.figure(figsize=(8,5))


plt.bar(
    comparison["Model"],
    comparison["Accuracy"]
)


plt.title(
    "Model Accuracy Comparison"
)


plt.ylabel(
    "Accuracy"
)


plt.xticks(
    rotation=20
)


plt.savefig(
    "charts/model_comparison.png"
)


plt.show()



best_model = rf


best_prediction = rf_pred



cm = confusion_matrix(
    y_test,
    best_prediction
)



display = ConfusionMatrixDisplay(
    confusion_matrix=cm
)


display.plot()


plt.title(
    "Confusion Matrix"
)


plt.savefig(
    "charts/confusion_matrix.png"
)


plt.show()



joblib.dump(

    best_model,

    "models/resume_classifier.pkl"

)


joblib.dump(

    tfidf,

    "models/tfidf_vectorizer.pkl"

)



best_accuracy = max(

    nb_acc,

    lr_acc,

    svm_acc,

    rf_acc

)



with open(

    "reports/resume_screening_report.txt",

    "w",

    encoding="utf-8"

) as report:


    report.write(
        "RESUME SCREENING ML REPORT\n\n"
    )


    report.write(
        f"Dataset Size: {len(df)}\n\n"
    )


    report.write(
        "MODEL PERFORMANCE\n\n"
    )


    report.write(
        comparison.to_string()
    )


    report.write(
        "\n\nBest Accuracy: "
    )


    report.write(
        str(round(best_accuracy,3))
    )



print(
    "\nProject Completed Successfully!"
)