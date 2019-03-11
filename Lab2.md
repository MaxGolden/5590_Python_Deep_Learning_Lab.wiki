# Welcome to Josiah Conely & Hongkun Jin LAB2 Wiki page

Hongkun Jin / ClassID: 20 / TeamID: unknown <br>
Josiah Conely / ClassID: 09 / TeamID: unknown 

---
## Lab2

* Code Link: <br>
[Lab2_Hongkun_Code](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/tree/master/Lab1) <br>
[Lab2_Josiah_Code](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/tree/lab-5) <br>

* YouTube Link: [LAB1_Video](https://youtu.be/vz-jhgpinnE)


## Section 1. Lab question 1 and 4 - Hongkun Jin

### Question 1. Pick any dataset from the dataset sheet in the class sheet or online which includes both numeric and non-numeric features 
> a. Perform exploratory data analysis on the data set (like Handling null values, removing the features not correlated to the target class, encoding the categorical features, ...) <br>
> b. Apply the three classification algorithms Naïve Baye’s, SVM and KNN on the chosen data set and report which classifier gives better result. <br>

The dataset I picked is `Car Evaluation Data Set` from `UC Irvine Machine Learning Repository`<btr>

Dataset Link: http://archive.ics.uci.edu/ml/datasets/Car+Evaluation <br>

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
And there is non-null value in the dataset.

* removing the features not correlated to the target class, 



* encoding the categorical features


```
   class      N          N[%]
   -----------------------------
   unacc     1210     (70.023 %) 
   acc        384     (22.222 %) 
   good        69     ( 3.993 %) 
   v-good      65     ( 3.762 %) 
```

## Section 2. Lab question 2 and 3 - Josiah Conely









### References
* 1. https://github.com/stratospark/food-101-keras
* 2. https://github.com/matterport/Mask_RCNN
* 3. http://blog.stratospark.com/deep-learning-applied-food-classification-deep-learning-keras.html

### Thank you
---
`Edited by Josiah Conely & Hongkun Jin (Max)`