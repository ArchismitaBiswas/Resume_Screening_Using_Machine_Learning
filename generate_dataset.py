import pandas as pd
import random


categories = {

"Data Science":
[
"python machine learning pandas numpy tensorflow statistics data analysis",
"python sql machine learning deep learning data visualization"
],

"Web Development":
[
"html css javascript react node frontend backend web development",
"javascript react angular html css api development"
],

"Software Engineering":
[
"java python c++ algorithms software development programming",
"java python github software engineering databases"
],

"Marketing":
[
"digital marketing seo social media advertising content marketing",
"marketing sales branding communication strategy"
],

"Finance":
[
"finance accounting banking investment excel financial analysis",
"accounting finance risk management economics"
]

}


education = [
"Bachelor Degree",
"Master Degree",
"B.Tech",
"MBA"
]


rows=[]


for i in range(3000):

    category=random.choice(
        list(categories.keys())
    )

    resume=random.choice(
        categories[category]
    )

    skills=resume

    experience=random.randint(
        0,
        10
    )

    edu=random.choice(
        education
    )


    rows.append(
        [
            resume,
            skills,
            experience,
            edu,
            category
        ]
    )


df=pd.DataFrame(
    rows,
    columns=[
        "Resume Text",
        "Skills",
        "Experience",
        "Education",
        "Job Category"
    ]
)


df.to_csv(
    "data/resume_data.csv",
    index=False
)


print("Resume dataset generated successfully!")