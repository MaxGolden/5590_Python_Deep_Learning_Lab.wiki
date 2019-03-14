# Welcome to Josiah Conely & Hongkun Jin LAB2 Wiki page

Hongkun Jin / ClassID: 14 / TeamID: unknown <br>
Josiah Conely / ClassID: 09 / TeamID: unknown 

---
## Lab2

* Code Link: <br>
[Lab2_Hongkun_Code](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/tree/master/Lab2/Lab2_HongkunJin/Source) <br>
[Lab2_Josiah_Code](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/tree/master/Lab2/Lab%202_Josiah) <br>

* YouTube Link:<br> [Hongkun_Video](https://youtu.be/pu6lX4abdgw) <br> [Josiah_Video](https://youtube.com/watch?v=5t_R_SKmI5M)


## Section 1. Lab question 1 and 4 - Hongkun Jin

### Question 1. Pick any dataset from the dataset sheet in the class sheet or online which includes both numeric and non-numeric features 
> a. Perform exploratory data analysis on the data set (like Handling null values, removing the features not correlated to the target class, encoding the categorical features, ...) <br>
> b. Apply the three classification algorithms Naïve Baye’s, SVM and KNN on the chosen data set and report which classifier gives better result. <br>

The dataset I picked for this question is `Car Evaluation Data Set` from `UC Irvine Machine Learning Repository`<btr>

Dataset Link: http://archive.ics.uci.edu/ml/datasets/Car+Evaluation <br>

It has six features: 
```
   buying    -  v-high, high, med, low
   maint     -  v-high, high, med, low
   doors     -  2, 3, 4, 5-more
   persons   -  2, 4, more
   lug_boot  -   small, med, big
   safety    -   low, med, high
```
And target: 
```
   class values - unacc, acc, good, vgood

   class      N          N[%]
   -----------------------------
   unacc     1210     (70.023 %) 
   acc        384     (22.222 %) 
   good        69     ( 3.993 %) 
   v-good      65     ( 3.762 %) 
```
#### a. Perform EDA on the dataset:

* NULL values
```python
dataset = pd.read_csv('car.txt', sep=",", header=None)
dataset.columns = ["buying", "maint", "doors", "persons", "lugBoot", "safety", "classValue"]
print(dataset.isnull().sum())
```
The result:<br>
```
dtypes: object(7)
memory usage: 94.6+ KB
buying        0
maint         0
doors         0
persons       0
lugBoot       0
safety        0
classValue    0
dtype: int64
```
So, there is non-null value in the dataset need to be handle.

* encoding the categorical features
There is all object type data in dataset, even for doors and person, which are already numbers in dataset.<br>
So, I transform them into numeric features. <br>
Based on the dataset features, I assign the number to them like:<br>

number 0,1,2,3 to `low`, `med`, `high`, `v-high` in feature `buying` <br>
number 0,1,2,3 to `low`, `med`, `high`, `v-high` in feature `maint` <br>
number 6 to `5-more` in feature `doors` <br>
number 6 to `more` in feature `persons` <br>
number 0,1,2 to `small`, `med`, `big` in feature `lug_boot` <br>
number 0,1,2 to `low`, `med`, `high` in feature `safety` <br>
And target<br>
number 0,1,2,3 to `unacc`, `acc`, `good`, `vgood` in feature `class value` <br>

The python code:
```python
Num_dataset = dataset
Num_dataset['numBuying'] = dataset['buying'].str.replace('low', '0')
Num_dataset['numBuying'] = Num_dataset['numBuying'].str.replace('vhigh', '3')
Num_dataset['numBuying'] = Num_dataset['numBuying'].str.replace('med', '1')
Num_dataset['numBuying'] = Num_dataset['numBuying'].str.replace('high', '2').astype(int)

Num_dataset['numMaint'] = dataset['maint'].str.replace('low', '0')
Num_dataset['numMaint'] = Num_dataset['numMaint'].str.replace('med', '1')
Num_dataset['numMaint'] = Num_dataset['numMaint'].str.replace('vhigh', '3')
Num_dataset['numMaint'] = Num_dataset['numMaint'].str.replace('high', '2').astype(int)

Num_dataset['numDoors'] = dataset['doors'].str.replace('more', '').astype(int)
Num_dataset['numPersons'] = dataset['persons'].str.replace('more', '6').astype(int)

Num_dataset['numLugBoot'] = dataset['lugBoot'].str.replace('big', '2')
Num_dataset['numLugBoot'] = Num_dataset['numLugBoot'].str.replace('med', '1')
Num_dataset['numLugBoot'] = Num_dataset['numLugBoot'].str.replace('small', '0').astype(int)

Num_dataset['numSafety'] = dataset['safety'].str.replace('high', '2')
Num_dataset['numSafety'] = Num_dataset['numSafety'].str.replace('med', '1')
Num_dataset['numSafety'] = Num_dataset['numSafety'].str.replace('low', '0').astype(int)

Num_dataset['numValue'] = dataset['classValue'].str.replace('unacc', '0')
Num_dataset['numValue'] = Num_dataset['numValue'].str.replace('vgood', '3')
Num_dataset['numValue'] = Num_dataset['numValue'].str.replace('acc', '1')
Num_dataset['numValue'] = Num_dataset['numValue'].str.replace('good', '2').astype(int)
```
Then, the numeric data is ready!

* removing the features not correlated to the target class<br>
In this part, I calculated the correlation betweem each feature and target.(numeric data)<br>

##### corerlation method 1: Analyze by pivoting features
```python
buy_corr = Num_dataset[['buying', 'numValue']].groupby(['buying'], as_index=False).mean().sort_values(by='numValue', ascending=False)
maint_corr = Num_dataset[["maint", "numValue"]].groupby(['maint'], as_index=False).mean().sort_values(by='numValue', ascending=False)
door_corr = Num_dataset[["doors", "numValue"]].groupby(['doors'], as_index=False).mean().sort_values(by='numValue', ascending=False)
person_corr = Num_dataset[["persons", "numValue"]].groupby(['persons'], as_index=False).mean().sort_values(by='numValue', ascending=False)
boot_corr = Num_dataset[["lugBoot", "numValue"]].groupby(['lugBoot'], as_index=False).mean().sort_values(by='numValue', ascending=False)
safe_corr = Num_dataset[["safety", "numValue"]].groupby(['safety'], as_index=False).mean().sort_values(by='numValue', ascending=False)
```
and results:
```
 ===BUY===
   buying  numValue
1    low  0.689815
2    med  0.553241
0   high  0.250000
3  vhigh  0.166667 
===maint===
    maint  numValue
1    low  0.606481
2    med  0.553241
0   high  0.333333
3  vhigh  0.166667 
===door===
    doors  numValue
2      4  0.458333
3  5more  0.458333
1      3  0.416667
0      2  0.326389 
===person===
   persons  numValue
1       4  0.625000
2    more  0.619792
0       2  0.000000 
===boot===
   lugBoot  numValue
0     big  0.541667
1     med  0.447917
2   small  0.255208 
===safe===
   safety  numValue
0   high  0.796875
2    med  0.447917
1    low  0.000000
```
##### So, from the results of Analyze by pivoting features, We observe significant correlation (>0.5) among `buying`=`low` and `numValue`=1, `maint`=`low` and `numValue`=1, `persons`=4 and `numValue`=1, `lugBoot`=`big` and `numValue`=0 and `safety`=`high` and `numValue`=0. So, we keep these feature in our model. Only the feature `doors` still need to be decideded.

##### Then I calculated the relationship between the features with target by using `sns` plot:
```python
g = sns.FacetGrid(Num_dataset, col='classValue')
g.map(plt.hist, 'numBuying')
plt.show()
g = sns.FacetGrid(Num_dataset, col='classValue')
g.map(plt.hist, 'numMaint')
plt.show()
g = sns.FacetGrid(Num_dataset, col='classValue')
g.map(plt.hist, 'numDoors')
plt.show()
g = sns.FacetGrid(Num_dataset, col='classValue')
g.map(plt.hist, 'numPersons')
plt.show()
g = sns.FacetGrid(Num_dataset, col='classValue')
g.map(plt.hist, 'numLugBoot')
plt.show()
g = sns.FacetGrid(Num_dataset, col='classValue')
g.map(plt.hist, 'numSafety')
plt.show()
```
And the results:

![buying1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/buying1.png)
![buying1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/maint1.png)
![buying1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/doors.png)
![buying1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/person1.png)
![buying1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/lugboot2.png)
![buying1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/safety1.png)

##### It obvious that these features have correlations with target value, even the `doors`. so, I also keep the feature `doors` in my model.

#### b. Apply the three classification algorithms Naïve Baye’s, SVM and KNN on the chosen data set and report which classifier gives better result. <br>

##### Preset and split as train dataset and test dataset:
```python
data_train = Num_dataset.drop(["buying", "maint", "doors", "persons", "lugBoot", "safety", "classValue"], axis=1)
x = data_train.drop("numValue", axis=1)
y = dataset.classValue

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=.33)
```

* Naïve Baye’s
```python
# NB
from sklearn.naive_bayes import GaussianNB
GNB = GaussianNB()
GNB.fit(X_train, y_train)
print("\n----------GNB----------")
print('Accuracy of Naive Bayes GaussianNB on training set: {:.2f}'.format(GNB.score(X_train, y_train)))
print('Accuracy of Naive Bayes GaussianNB on test set: {:.2f}'.format(GNB.score(X_test, y_test)))
```
* SVM
```python
# SVM
from sklearn.svm import SVC
svm = SVC(kernel='rbf')
svm.fit(X_train, y_train)
print("\n----------SVM----------")
print('Accuracy of SVM classifier on training set: {:.2f}'.format(svm.score(X_train, y_train)))
print('Accuracy of SVM classifier on test set: {:.2f}'.format(svm.score(X_test, y_test)))
```

* KNN
```python
# KNN
from sklearn.neighbors import KNeighborsClassifier
knn = KNeighborsClassifier(n_neighbors=2)
knn.fit(X_train, y_train)
print("\n----------KNN----------")
print('Accuracy of KNN classifier on training set: {:.2f}'.format(knn.score(X_train, y_train)))
print('Accuracy of KNN classifier on test set: {:.2f}'.format(knn.score(X_test, y_test)))
```
##### And the results for all three classification algorithms:
![123123123](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/knn_svm_GNB.png)

##### From the result, we can see that the `SVM model` is the best with highest accuracy for both training dataset and testing dataset!

### Question 4 Create Multiple Regression by choosing a dataset of your choice (again before evaluating, clean the data set with the EDA learned in the class). Evaluate the model using RMSE and R2 and also report if you saw any improvement before and after the EDA.

##### The dataset I choose in this part is `sklearn.datasets.load_diabetes`. <br> The Link:https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html#sklearn.datasets.load_diabetes <br>

#### Preset:
```python
import numpy as np
import pandas as pd
from sklearn.datasets import load_diabetes
import matplotlib.pyplot as plt

diabetes = load_diabetes()
dataset = pd.DataFrame(data=np.c_[diabetes['data'], diabetes['target']],
                     columns=diabetes['feature_names'] + ['target'])
x = dataset.drop(['target'], axis=1)
y = np.log(dataset.target)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(x, y, random_state=42, test_size=.33)
```

#### 1. Evaluate the model using RMSE and R2 without EDA.
```python
from sklearn import linear_model
lr1 = linear_model.LinearRegression()
model = lr1.fit(X_train, y_train)

print('r2 is: ', model.score(X_test, y_test))
prediction = model.predict(X_test)
from sklearn.metrics import mean_squared_error
print('rmse: ', mean_squared_error(y_test, prediction))
```
And the result:

![asdasd](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/withoutEDA.png)


#### 2. Evaluate the model using RMSE and R2 with EDA.

* NULL value
```python
dataset.info()
```
The result:
```
RangeIndex: 442 entries, 0 to 441
Data columns (total 11 columns):
age       442 non-null float64
sex       442 non-null float64
bmi       442 non-null float64
bp        442 non-null float64
s1        442 non-null float64
s2        442 non-null float64
s3        442 non-null float64
s4        442 non-null float64
s5        442 non-null float64
s6        442 non-null float64
target    442 non-null float64
dtypes: float64(11)
memory usage: 38.1 KB
```
So, there is no null value.

* encoding the categorical features
From the result above, we do not have to encode any data in this dataset to numeric.

* removing the features not correlated to the target class<br>

##### The first five features are the most positively correlated with `target` and the next five are the most negatively correlated.
```python
corr = dataset.corr()
print(corr['target'].sort_values(ascending=False)[:6], '\n')
print(corr['target'].sort_values(ascending=False)[-6:])
```
The results:
```
target    1.000000
bmi       0.586450
s5        0.565883
bp        0.441484
s4        0.430453
s6        0.382483
Name: target, dtype: float64 

s6     0.382483
s1     0.212022
age    0.187889
s2     0.174054
sex    0.043062
s3    -0.394789
Name: target, dtype: float64
```

Based on this result, the festures `bmi`, `s5`, `bp`, `s4`, `s6`, `s3` should be considered more (cause their socre is more than 0.3)

##### Pivot table for the for the `s1`, `age`, `s2`, `sex`. Because we are still thinking whether keep them in to the model

```python
quality_pivot = dataset.pivot_table(index='s1', values='target', aggfunc=np.median)
quality_pivot.plot(kind='bar', color='blue')
plt.show()
quality_pivot = dataset.pivot_table(index='age', values='target', aggfunc=np.median)
quality_pivot.plot(kind='bar', color='blue')
plt.show()
quality_pivot = dataset.pivot_table(index='s2', values='target', aggfunc=np.median)
quality_pivot.plot(kind='bar', color='blue')
plt.show()
quality_pivot = dataset.pivot_table(index='sex', values='target', aggfunc=np.median)
quality_pivot.plot(kind='bar', color='blue')
plt.show()
```
And results:<br>
##### s1 <br>
![a2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/s1.png)
##### age <br>
![a2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/age.png)
##### s2 <br>
![a2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/s2.png)
##### sex <br>
![a2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/sex.png)

From the plots, these festures are nor correlated with `target`, so we should take them out of the dataset.

##### Train the model again and recalculate the R2 and RMSE

Only one line code change:
```pthon
x = dataset.drop(['target', 's1', 's2', 'age', 'sex'], axis=1)
```
The result:
![withEda](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab2_HongkunJin/Documentation/withEDA.png)

##### Finally, compare the r2 and rmse between model and the model with EDA. We can see the model with EDA( r2=0.5576 rmse=0.1321) is better than the model without EDA( r2=0.4804 rmse=0.1537)


## Section 2. Lab question 2 and 3 - Josiah Conely

### Lab2 Part 2 <br>
https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab%202_Josiah/Lab%202%20part%202.py

#### 2. Choose any dataset of your choice. Apply K-means on the dataset and visualize the clusters using matplotlib or seaborn.

For this, I used the used two columns of a database to find 

* 2.a Report which K is the best using the elbow method. <br>This code creates a list of Distortion scores so that they can be displayed.<br>

![1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab%202_Josiah/images/Capture%202.JPG)
This list was used to generate this chart: From this chart it seems that the best K for Kmeans is 3:<br>

![1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab%202_Josiah/images/Lab%202%20Part%202%20Elbow%20Chart.png)


* 2.b Evaluate with silhouette score or other scores relevant for unsupervised approaches (before                          applying clustering clean the data set with the EDA learned in the class)

To clean the data, I remove any row from the data base that contains an element that is more than three standard deviations outside the mean of the column<br>
 
![2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab%202_Josiah/images/Capture%201.JPG)

This Figure shows the data before it was cleaned:<br>
 
![2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab%202_Josiah/images/Lab%202%20part%202%20precleaned%20data.png)

After the outliers are removed: The difference is only a slight change <br>

![2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab%202_Josiah/images/Lab%202%20part%202%20after%20cleaned%20data.png)

### Lab 2 Part 3
Code at :<br> https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab%202_Josiah/Lab%202%20Part%203.py

#### 3. Write a program in which take an Input file, use the simple approach below to summarize a text file:

Read the data from a file<br>
Tokenize the text into words and apply lemmatization technique on each word.<br>
1.	Open text file<br>
2.	Create wtokens of words <br>
3.	I then created a filter that only selects words that are not articles or punctuation <br>
4.	I then lemmatize the words and convert to .lower <br>

![3](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab%202_Josiah/images/Lab%202%20part2%201.JPG)
 

5.	Find all the trigrams for the words.<br>
6.	Extract the top 10 of the most repeated trigrams based on their count.<br>
a.	For this step I found that all the trigrams either occurred once or twice but never more<br>
b.	Because there were more than 10 tri-grams that occurred twice, so I just picked the first 10 <br>
7.	Go through the text in the file Find all the sentences with the most repeated tri-grams <br>

![3](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab%202_Josiah/images/Lab%202%20part%203%202.JPG)

8.	Extract those sentences and concatenate <br>
a.	For this I searched through all the sentences and tested if it contained all of the words in the top ten trigrams <br>
 
![3](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab%202_Josiah/images/Lab%202%20part%203%203.JPG)

9.	Print the concatenated result <br>

The result was: <br> https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab2/Lab%202_Josiah/OutPut.txt



### References
* 1. https://github.com/stratospark/food-101-keras
* 2. https://github.com/matterport/Mask_RCNN
* 3. http://blog.stratospark.com/deep-learning-applied-food-classification-deep-learning-keras.html

### Thank you
---
`Edited by Josiah Conely & Hongkun Jin (Max)`