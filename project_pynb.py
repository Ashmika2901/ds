import pandas as pd
import numpy as np

np.random.seed(42)
n = 1000

# Generate realistic features
study_hours = np.round(np.random.normal(3, 1, n), 1)
study_hours = np.clip(study_hours, 1, 6)

attendance = np.random.randint(60, 100, n)

math = (study_hours * 10 + attendance * 0.5 + np.random.randint(0, 20, n)).astype(int)
science = (study_hours * 9 + attendance * 0.6 + np.random.randint(0, 20, n)).astype(int)
english = (study_hours * 8 + attendance * 0.7 + np.random.randint(0, 20, n)).astype(int)

# Clip marks between 35 and 100
math = np.clip(math, 35, 100)
science = np.clip(science, 35, 100)
english = np.clip(english, 35, 100)

# Other features
assignments = np.clip((study_hours * 12 + np.random.randint(20, 40, n)), 40, 100)
coaching = np.where(study_hours > 3.5, "Yes", "No")
stress = np.where(study_hours < 2, "High",
         np.where(study_hours < 4, "Medium", "Low"))

# Create DataFrame
df = pd.DataFrame({
    "Student_ID": range(1, n+1),
    "Study_Hours": study_hours,
    "Attendance": attendance,
    "Math": math,
    "Science": science,
    "English": english,
    "Assignments": assignments,
    "Coaching": coaching,
    "Stress": stress
})

# Percentage
df["Percentage"] = (df["Math"] + df["Science"] + df["English"]) / 3

# Classification
def classify(p):
    if p >= 75:
        return "Distinction"
    elif p >= 50:
        return "Pass"
    else:
        return "Fail"

df["Result"] = df["Percentage"].apply(classify)

df.to_csv("student_exam_data.csv", index=False)

df.head()

import seaborn as sns
import matplotlib.pyplot as plt

sns.set(style="whitegrid")

sns.countplot(x="Result", data=df)
plt.title("Distribution of Student Results")
plt.xlabel("Result Category")
plt.ylabel("Number of Students")
plt.show()

sns.scatterplot(x="Study_Hours", y="Percentage", hue="Result", data=df)
plt.title("Impact of Study Hours on Performance")
plt.show()

sns.boxplot(x="Result", y="Attendance", data=df)
plt.title("Attendance vs Result")
plt.show()

plt.figure(figsize=(8,6))
sns.heatmap(df.corr(numeric_only=True), annot=True)
plt.title("Feature Correlation Heatmap")
plt.show()

sns.boxplot(x="Stress", y="Percentage", data=df)
plt.title("Stress Level vs Performance")
plt.show()

