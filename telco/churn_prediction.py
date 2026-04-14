import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
data = pd.read_csv("Telco-Customer-Churn.csv")
data.head()
data.isnull().sum()
data.drop("customerID", axis=1, inplace=True)
data['Churn'] = data['Churn'].map({'Yes':1,'No':0})
sns.countplot(x='Churn', data=data)
plt.show()
sns.boxplot(x='Churn', y='MonthlyCharges', data=data)
plt.show()
data = pd.get_dummies(data, drop_first=True)
X = data.drop('Churn', axis=1)
y = data['Churn']
from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test,y_pred)
print("Accuracy:",accuracy)
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test,y_pred)
sns.heatmap(cm, annot=True)
plt.show()

