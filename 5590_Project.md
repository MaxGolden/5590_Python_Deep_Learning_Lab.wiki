# Welcome to Josiah Conely & Hongkun Jin 5590 Project Wiki page

Hongkun Jin / ClassID: 14 / TeamID: 6 <br>
Josiah Conely / ClassID: 09 / TeamID: 6 <br>
---
## Project

* Code Link: <br>
[Project_Code](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/tree/master/Project/Max_v) <br>

---
## 1. Introduction / Objective

* Based on the dataset from Kaggle, we will use the tools of machine learning and deep learning to train a model for detecting credit card fraud.

* We will then show the results of the various methodologies side by side to learn more about why each model was either strong or weak.

* Given that the Data fields in the data set are obscured for anonymity, we will have to rely entirely on our analysis to identify the features that predict fraud. With the exception of time, amount and class, all other data is essentially labeled only by its column number.

## 2. Motivation

* It is important that credit card companies are able to recognize fraudulent credit card transactions so that customers are not charged for items that they did not purchase.

* We hope to be able to apply multiple methodologies from this class to find the best model for detecting credit card fraud. 

## 3. System architecture and Technical Stack

### System architecture

Database: Dataset from Kaggle <br>
Dataset EDA <br>
Algorithms and Tools of Machine Learning and Deep Learning: <br>
Naïve Bayes, KNN, SVM, Decision Tree, RandomForest, Keras TensorFlow <br>
Models comparison <br>
Create a balanced test dataset for testing the model performance. Plot Confusion matrix for them. <br>
Original Dataset: 284,807 transactions and only 500 Frauds <br>
70% of the dataset will be used as a training dataset. <br>
The 30% of `Fraud` data (around 184) and also get 184 samples from `Normal`, combine them as a balanced dataset for testing.

### Technical Stack
Python 3 <br>
Numpy <br>
Scipy <br>
Scikit-learn <br>
Matplotlib <br>
Keras + TensorFlow <br>
![1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Project/Documentation/tech_stack.png)

## 4. Dataset preset and EDA

### 4.1 Dataset read

Use pandas read dataset .csv
```python
all_data = pd.read_csv("./creditcard.csv")
```

* Dataset Head (First 5 rows)
```
   Time        V1        V2        V3  ...       V27       V28  Amount  Class
0   0.0 -1.359807 -0.072781  2.536347  ...  0.133558 -0.021053  149.62      0
1   0.0  1.191857  0.266151  0.166480  ... -0.008983  0.014724    2.69      0
2   1.0 -1.358354 -1.340163  1.773209  ... -0.055353 -0.059752  378.66      0
3   1.0 -0.966272 -0.185226  1.792993  ...  0.062723  0.061458  123.50      0
4   2.0 -1.158233  0.877737  1.548718  ...  0.219422  0.215153   69.99      0
[5 rows x 31 columns]
```

* Dataset Describe
```
                Time            V1  ...         Amount          Class
count  284807.000000  2.848070e+05  ...  284807.000000  284807.000000
mean    94813.859575  1.165980e-15  ...      88.349619       0.001727
std     47488.145955  1.958696e+00  ...     250.120109       0.041527
min         0.000000 -5.640751e+01  ...       0.000000       0.000000
25%     54201.500000 -9.203734e-01  ...       5.600000       0.000000
50%     84692.000000  1.810880e-02  ...      22.000000       0.000000
75%    139320.500000  1.315642e+00  ...      77.165000       0.000000
max    172792.000000  2.454930e+00  ...   25691.160000       1.000000
[8 rows x 31 columns]
```

* Data Info
```
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 284807 entries, 0 to 284806
Data columns (total 31 columns):
Time      284807 non-null float64
V1        284807 non-null float64
V2        284807 non-null float64
V3        284807 non-null float64
...
V25       284807 non-null float64
V26       284807 non-null float64
V27       284807 non-null float64
V28       284807 non-null float64
Amount    284807 non-null float64
Class     284807 non-null int64
dtypes: float64(30), int64(1)
```
As we can see that there are 31 columns in the dataset and it has 30 columns of features and 1 column of `Class`.

### 4.2 Null Value Check
```
print(all_data.isnull().sum())
```
And there is no null value in the dataset.
```
Time      0
V1        0
V2        0
V3        0
V4        0
V5        0
V6        0
V7        0
V8        0
V9        0
V10       0
V11       0
V12       0
V13       0
V14       0
V15       0
V16       0
V17       0
V18       0
V19       0
V20       0
V21       0
V22       0
V23       0
V24       0
V25       0
V26       0
V27       0
V28       0
Amount    0
Class     0
dtype: int64
```
So, we dont have to deal with NULL value for the dataset.

### 4.3 Get Numeric Data

From the Info of dataset from above, we know that all the values in the columns are numbers(float64 and int64), there is no other format data we need to transform to number.

### 4.4 Dataset Class Distribution 
```
print(all_data['Class'].value_counts(dropna='False'))
```
And <br>
```
0    284315
1       492
Name: Class, dtype: int64
```
We already know that this dataset is unblanced, and we will create balance dataset for testing the models from Deep learning and Machine Learning. See 4.?

### 4.5 Correlation I

From the results above, there are 30 columns in the dataset, and we are not sure if they are all related to the `Class`. So, we gonna check the correlation for each column and decide which columns we will keep in the dataset.

* `Time` Column
Code:
```python
f, (time_1, time_2) = plt.subplots(2, 1, sharex=True, figsize=(12, 8))
time_1.scatter(all_data.Time[all_data.Class == 1], all_data.Amount[all_data.Class == 1])
time_1.set_title('Fraud')
time_2.scatter(all_data.Time[all_data.Class == 0], all_data.Amount[all_data.Class == 0])
time_2.set_title('Normal')
plt.ylabel('Amount')
plt.xlabel('Time')
plt.show()
```
The result <br>
![2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Project/Documentation/time_corre.png)
As we can see, the time data show nothing relate to the class. So, we gonna drop this column in dataset.

* PCA 28 columns
In this part, we will deal with the 28 columns which are generated by PCA in order to protect the customers' privacy.

Code:
```python
" deal with the PCA 28 features"
pca_f = all_data.ix[:, 1:15].columns
plt.figure(figsize=(16, 7*14))
g_pca = gridspec.GridSpec(7, 2)
for k, idx in enumerate(all_data[pca_f]):
    ax = plt.subplot(g_pca[k])
    sns.distplot(all_data[idx][all_data.Class == 1], bins=40)
    sns.distplot(all_data[idx][all_data.Class == 0], bins=40)
    ax.set_title('PCA Feature: ' + str(idx))
plt.show()
pca_f1 = all_data.ix[:, 15:29].columns
plt.figure(figsize=(16, 7*14))
g_pca = gridspec.GridSpec(7, 2)
for k, idx in enumerate(all_data[pca_f1]):
    ax = plt.subplot(g_pca[k])
    sns.distplot(all_data[idx][all_data.Class == 1], bins=40)
    sns.distplot(all_data[idx][all_data.Class == 0], bins=40)
    ax.set_title('PCA Feature: ' + str(idx))
plt.show()
```
The results:
![3](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Project/Documentation/pca_1-14.png)
![4](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Project/Documentation/pca_15-28.png)

From the screenshots above, the 'V28','V27','V26','V25','V24','V23','V22','V20','V15','V13' and 'V8' do not show too much correlation. So we also gonna drop these features.

### 4.6 Correlation Check II

We already plotted the correlation for these columns in the dataset. However we still want to make sure the correlation by using another method:
Code:
```python
corr = all_data.corr()
print(corr['Class'].sort_values(ascending=False)[:30], '\n')
```
Result:
```
Class     1.000000
V11       0.154876
V4        0.133447
V2        0.091289
V21       0.040413
V19       0.034783
V20       0.020090
V8        0.019875
V27       0.017580
V28       0.009536
Amount    0.005632
V26       0.004455
V25       0.003308
V22       0.000805
V23      -0.002685
V15      -0.004223
V13      -0.004570
V24      -0.007221
Time     -0.012323
V6       -0.043643
V5       -0.094974
V9       -0.097733
V1       -0.101347
V18      -0.111485
V7       -0.187257
V3       -0.192961
V16      -0.196539
V10      -0.216883
V12      -0.260593
V14      -0.302544
Name: Class, dtype: float64 
```
From the result, we use abusolte value `0.03` as our threshold. Then we still will drop 'V28', 'V27', 'V26', 'V25', 'V24', 'V23', 'V22', 'V20', 'V15', 'V13' and 'V8' from last correlation method, and we aslo have to drop `time` and `amount`, these two columns value not show too much correlation. <br>

Then:
```python
all_data = all_data.drop(['Time', 'Amount', 'V28', 'V27', 'V26', 'V25', 'V24', 'V23', 'V22', 'V20', 'V15', 'V13', 'V8'],
                         axis=1)
```

### 4.7 Build training dataset
* Create dataframes of only Fraud and Normal transactions.
```python
all_data['Class'] = all_data['Class'].map({1: 0, 0: 1})
Normal = all_data[all_data.Class == 1]
Fraud = all_data[all_data.Class == 0]
```

* Set training X equal to 70% of the fraudulent data.
```python
X_train = Fraud.sample(frac=0.7)
```
* Add the other 70% data of normal into X_train
```python
X_train = pd.concat([X_train, Normal_sam], axis=0)
```
* We build a new balanced dataset as our test dataset based on rest of data.

```python
new_bal_f = Fraud.loc[~Fraud.index.isin(X_train.index)]
num_new_bal = len(new_bal_f)
new_nor = Normal.loc[~Normal.index.isin(Normal_sam.index)]
New_bal = pd.concat([new_bal_f, new_nor.sample(n=num_new_bal, random_state=1)], axis=0)
New_bal = shuffle(New_bal)
```

* Training dataset and balanced dataset
```python
X_train = X_train.drop(['Class'], axis=1)
y_train = X_train.Class

X_new_bal = New_bal.drop(['Class'], axis=1)
y_new_bal = New_bal.Class

class_names = np.array(['Fraud', 'Normal'])
```
Now we have the training dataset and test dataset, the next step will be models building and testing. 😃 

## 5. Overall architecture
### 5.1 Machine Learning Methods

In this section, we will build the machine learning methods based on the courses we learned from this class. And we also add more methods as comparisons. <br>
And we only show the method and code in this part, the result table the screenshot will show in the 7th section - `performance comparison`. 


#### 1) Naive Bayes 
From Sklearn to import `GaussianNB`, and fit training data in the model. <br>
Code:
```python
start_time = time.time()
from sklearn.naive_bayes import GaussianNB
GNB = GaussianNB()
model_GNB = GNB.fit(X_train, y_train)
print("\n----------GNB----------")
print('Accuracy of Naive Bayes GaussianNB on training set: {:.2f}'.format(GNB.score(X_train, y_train)))
# Evaluate the model on testing part
print('Accuracy of Naive Bayes GaussianNB on test set: {:.2f}'.format(GNB.score(X_new_bal, y_new_bal)))

'Confusion Matrix'
y_pred1 = GNB.predict(X_new_bal)
# Plot non-normalized confusion matrix
plot_confusion_matrix(y_new_bal, y_pred1, classes=class_names,
                      title='Confusion matrix, without normalization')
plt.show()
```

We used Gaussian Naive Bayes from Sklearn to train the dataset and test the model on the balanced test dataset. The plot will show in section 7.

#### 2) SVM
Same options as the Naive Bayes: <br>
Code:
```python
start_time_svm = time.time()
from sklearn.svm import SVC
svm = SVC(kernel='rbf', gamma='scale')
svm.fit(X_train, y_train)
print("\n----------SVM----------")
print('Accuracy of SVM classifier on training set: {:.2f}'.format(svm.score(X_train, y_train)))
# test data set acc
print('Accuracy of SVM classifier on test set: {:.2f}'.format(svm.score(X_new_bal, y_new_bal)))

'Confusion Matrix'
y_pred1 = svm.predict(X_new_bal)
# Plot non-normalized confusion matrix
plot_confusion_matrix(y_new_bal, y_pred1, classes=class_names,
                      title='Confusion matrix, without normalization')
print("Time consuming of SVM is: ", time.time() - start_time_svm)
plt.show()
```

The result will show in section 7.

#### 3) KNN

Code:
```python
start_time_knn = time.time()
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=2)
knn.fit(X_train, y_train)
print("\n----------KNN----------")
print('Accuracy of KNN classifier on training set: {:.2f}'.format(knn.score(X_train, y_train)))
# test data set acc
print('Accuracy of KNN classifier on test set: {:.2f}'.format(knn.score(X_new_bal, y_new_bal)))
'Confusion Matrix'
y_pred_knn = knn.predict(X_new_bal)
# Plot non-normalized confusion matrix
plot_confusion_matrix(y_new_bal, y_pred_knn, classes=class_names,
                      title='KNN Confusion matrix')
print("Time consuming of KNN is: ", time.time() - start_time_knn)
plt.show()
```

#### 4) Decision Tree

```python
start_time_DT = time.time()
clf = tree.DecisionTreeClassifier()
clf.fit(X_train, y_train)
print("\n----------DT----------")
print('Accuracy of DT classifier on training set: {:.2f}'.format(clf.score(X_train, y_train)))
# test data set acc
print('Accuracy of DT classifier on test set: {:.2f}'.format(clf.score(X_new_bal, y_new_bal)))
'Confusion Matrix'
y_pred_dt = clf.predict(X_new_bal)
# Plot non-normalized confusion matrix
plot_confusion_matrix(y_new_bal, y_pred_dt, classes=class_names,
                      title='DT Confusion matrix')
print("Time consuming of DT is: ", time.time() - start_time_DT)
plt.show()
```
#### 5) Random Forest

```python
start_time_RF = time.time()
from sklearn.ensemble import RandomForestClassifier
rfc = RandomForestClassifier(n_estimators=10)
rfc.fit(X_train, y_train)

print("\n----------RF----------")
print('Accuracy of RF classifier on training set: {:.2f}'.format(rfc.score(X_train, y_train)))
# test data set acc
print('Accuracy of RF classifier on test set: {:.2f}'.format(rfc.score(X_new_bal, y_new_bal)))
'Confusion Matrix'
y_pred_rf = rfc.predict(X_new_bal)
# Plot non-normalized confusion matrix
plot_confusion_matrix(y_new_bal, y_pred_rf, classes=class_names,
                      title='RF Confusion matrix')
print("Time consuming of DT is: ", time.time() - start_time_RF)
plt.show()
```

#### 6) Extra Trees
```python
start_time_ET = time.time()
from sklearn.ensemble import ExtraTreesClassifier
etc = ExtraTreesClassifier(n_estimators=10)
etc.fit(X_train, y_train)

print("\n----------ET----------")
print('Accuracy of ET classifier on training set: {:.2f}'.format(etc.score(X_train, y_train)))
# test data set acc
print('Accuracy of ET classifier on test set: {:.2f}'.format(etc.score(X_new_bal, y_new_bal)))
'Confusion Matrix'
y_pred_et = etc.predict(X_new_bal)
# Plot non-normalized confusion matrix
plot_confusion_matrix(y_new_bal, y_pred_et, classes=class_names,
                      title='Confusion matrix, without normalization')
print("Time consuming of DT is: ", time.time() - start_time_ET)
plt.show()
```

#### 7) Logistic Regression

```python
start_time_LR = time.time()
from sklearn.linear_model import LogisticRegression
LR = LogisticRegression(solver='lbfgs')
LR.fit(X_train, y_train)

print("\n----------LR----------")
print('Accuracy of LR classifier on training set: {:.2f}'.format(LR.score(X_train, y_train)))
# test data set acc
print('Accuracy of LR classifier on test set: {:.2f}'.format(LR.score(X_new_bal, y_new_bal)))
'Confusion Matrix'
y_pred_LR = LR.predict(X_new_bal)
# Plot non-normalized confusion matrix
plot_confusion_matrix(y_new_bal, y_pred_LR, classes=class_names,
                      title='Confusion matrix, without normalization')
print("Time consuming of DT is: ", time.time() - start_time_LR)
plt.show()
```

### 6.1 Deep Learning Methods

#### 1) Keras Sequential

In this part, based on the dataset, we used the Keras Sequential to build a neural network for training the dataset. <br>

Code:
```python
start_time_DL = time.time()
epochs = 15
batch_size = 64
model = Sequential()  # create model
model.add(Dense(20, input_dim=17, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(10, activation='relu'))
model.add(Dropout(0.2))
model.add(Dense(1, activation='sigmoid'))  # output layer

model.compile(loss='binary_crossentropy', optimizer="adam", metrics=["accuracy"])

hist = model.fit(X_train, y_train,
                 epochs=epochs,
                 batch_size=batch_size,
                 validation_data=(X_new_bal, y_new_bal))

print("Time consuming of Keras is: ", time.time() - start_time_DL)
```
## 7. Evaluation and Results

* The confusion Matrix Screenshots:
![3](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Project/Documentation/cm1.png)
![4](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Project/Documentation/cm2.png)


* Then, we put all the results, even confusion matrix, from models above into a table for comparison. <br>

The table: <br>
![5](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Project/Documentation/table1.png)

##### Based on the table, we can see that the Keras model (Deep Learning) has the best performance. However, it takes too much time to build the model - 161.947 seconds. And the Naive Bayes just performed a little bit lower than the Keras, but it's time-consuming is only 0.370 seconds. So, we would like to take Naive Bayes as the real best model for Credit Card Fraud Detector. 

* ROC curve

![6](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Project/Documentation/roc.png)

From the ROC curve, we can see the Keras performed the best, but like what we mentioned above, it's time-consuming is too huge. That's why we take Naive Bayes as the best model here.

## 8. Challenges faced

The dataset from Kaggle is totally unbalanced, and we have to generate a balanced dataset for testing the model. That was a real challenge for us. So, we split the fraud and normal data. And choose random 70 percent of them as the training dataset. Then, the rest of the fraud data size was only 148. So, we selected random 148 data from the rest of normal data, and combine them together as our test dataset. Because of the training dataset is not balanced, the performance for detecting normal in test dataset is pretty good for each model. Of course, it is more important to have better performance in detecting fraud dataset.

## 9. Future work

In the future, the model parameter should be optimal and may get more accurate results for the fraud detector.

### References
> 1. https://medium.com/the-theory-of-everything/understanding-activation-functions-in-neural-networks-9491262884e0
> 2. https://towardsdatascience.com/lstm-by-example-using-tensorflow-feb0c1968537 
> 3. https://medium.com/@erikhallstrm/hello-world-rnn-83cd7105b767 
> 4. https://towardsdatascience.com/exploring-activation-functions-for-neural-networks-73498da59b02 
> 5. https://medium.com/lingvo-masino/introduction-to-recurrent-neural-network-d77a3fe2c56c 

### Thank you
---
`Edited by Josiah Conely & Hongkun Jin (Max)`


