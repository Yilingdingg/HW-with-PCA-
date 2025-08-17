import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import preprocessing
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

data = pd.read_csv('titanic.csv')
# print(data.head())
# print(data.info())

data = data.drop(columns = ['Cabin'])
print(data.info())

data['Age'] = data['Age'].fillna(data['Age'].mean())
data['Embarked'] = data['Embarked'].fillna(data['Embarked'].value_counts().idxmax())


label_encoder = preprocessing.LabelEncoder()
data['Sex'] = label_encoder.fit_transform(data['Sex'])
data['Ticket'] = label_encoder.fit_transform(data['Ticket'])
data['Embarked'] = label_encoder.fit_transform(data['Embarked'])
data['Age'] = label_encoder.fit_transform(data['Age'])
data['Fare'] = label_encoder.fit_transform(data['Fare'])
data['Name'] = label_encoder.fit_transform(data['Name'])

y = data['Survived']
x = data[['Ticket','Sex','Embarked', 'Age','Fare']]

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.4, random_state = 42)

model = LogisticRegression().fit(x_train, y_train)

y_predict = model.predict(x_test)

#confusion matrix

matrix = confusion_matrix(y_test, y_predict)
sns.heatmap(matrix, annot = True, fmt = 'd')

# with PCA

from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier 

scaler = MinMaxScaler()
scaler.fit(data)
scaled_data = scaler.transform(data)
print(scaled_data)

pca = PCA(n_components = 2)
pca.fit(scaled_data)
new_data = pca.transform(scaled_data)
print(new_data)
print(scaled_data.shape)
print(new_data.shape)

# scatter plot survived dead

plt.figure(figsize = (10,10))
plt.scatter(new_data[:,0], new_data[:,1], c = data.Survived)
plt.title('Titanic scatter plot')
plt.show()

x2 = new_data
y2 = data.Survived

x_train2, x_test2, y_train2, y_test2 = train_test_split(x2, y2, test_size = 0.2, random_state = 40)

model2 = RandomForestClassifier(n_estimators = 100).fit(x_train2, y_train2)

y_predict2 = model2.predict(x_test2)

matrix2 = confusion_matrix(y_test2, y_predict2)
sns.heatmap(matrix2, annot = True, fmt = 'd')

plt.title('Confusion Matrix with PCA')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print(classification_report(y_test2, y_predict2))

plt.title('Confusion matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print(classification_report(y_test,y_predict))