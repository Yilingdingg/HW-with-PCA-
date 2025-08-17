import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
from sklearn import preprocessing

bc_data = load_breast_cancer()
print(bc_data.keys())

df_data = pd.DataFrame(bc_data.data)
df_data.columns = bc_data.feature_names
print(df_data.info())
print(df_data.head())

#Standardize data

scaler = MinMaxScaler()
scaler.fit(df_data)
scaled_data = scaler.transform(df_data)
print(scaled_data)

pca =  PCA(n_components = 2)
pca.fit(scaled_data)
new_data = pca.transform(scaled_data)
print(new_data)
print(scaled_data.shape)
print(new_data.shape)

#scatter plot

plt.figure(figsize = (10,10))
plt.scatter(new_data[:,0],new_data[:,1], c = bc_data.target)
plt.show()

x = new_data
y = bc_data.target

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2, random_state = 40)

model = DecisionTreeClassifier(criterion = 'entropy', random_state = 2)
model.fit(x_train, y_train)
y_predict = model.predict(x_test)

matrix = confusion_matrix(y_test, y_predict)
sns.heatmap(matrix, annot = True, fmt = 'd')

plt.title('Confusion Matrix with PCA')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print(classification_report(y_test, y_predict))

# without PCA

data = df_data.astype(int)
print(data.info())

x2 = data
y2 = bc_data.target

x_train2, x_test2, y_train2, y_test2 = train_test_split(x2, y2, test_size = 0.2, random_state = 40)

model2 = DecisionTreeClassifier(criterion = 'entropy', random_state = 2)
model2.fit(x_train2, y_train2)
y_predict2 = model2.predict(x_test2)

matrix2 = confusion_matrix(y_test2, y_predict2)
sns.heatmap(matrix2, annot = True, fmt = 'd')

plt.title('Confusion Matrix without PCA')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

print(classification_report(y_test2,y_predict2))
