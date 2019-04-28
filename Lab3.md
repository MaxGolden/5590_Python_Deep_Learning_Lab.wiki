# Welcome to Josiah Conely & Hongkun Jin LAB3 Wiki page

Hongkun Jin / ClassID: 14 / TeamID: unknown <br>
Josiah Conely / ClassID: 09 / TeamID: unknown 

---
## Lab3

* Code Link: <br>
[Lab3_Hongkun_Code](ht_HongkunJin/Source) <br>
[Lab3_Josiah_Code](https:b%202_Josiah) <br>

* YouTube Link:<br> [Hongkun_Video](httpXdgw) <br> [Josiah_Video](httpKmI5M)


## Section 1. Lab question 1,2,3 - `Hongkun Jin`

### Question 1. Build a Sequential model using keras to implement Linear Regression with any data set of your choice except the datasets being discussed in the class or used before <br>
a. Show the graph on TensorBoard <br>
b. Plot the loss and then change the below parameter and report your view of how the result changes in each case <br>
> a.learning rate <br>
> b.batch size <br>
> c.optimizer <br>
> d.activation function <br>

#### Preset

* Dataset source

The dataset I used for this part is `diamonds.csv` from `Kaggle`. The Link is https://www.kaggle.com/shivam2503/diamonds

##### Context
This classic dataset contains the prices and other attributes (11 columns) of almost 54,000 diamonds. <br>

* Dataset handling
##### Dataset info
![1](asdasdasd)

Code:
```python
# load dataset
dataset = pd.read_csv("diamonds_q1.csv")
# Wrangling the non-numeric Features
le = LabelEncoder()
dataset['enc_cut'] = le.fit_transform(dataset['cut'].astype('str'))
dataset['enc_color'] = le.fit_transform(dataset['color'].astype('str'))
dataset['enc_clarity'] = le.fit_transform(dataset['clarity'].astype('str'))
all_data = dataset.drop(['Unnamed: 0', 'price', 'cut', 'color', 'clarity'], axis=1)
# all_train_data.info()
all_price = dataset['price']
X_train, X_test, Y_train, Y_test = train_test_split(all_data, all_price,
                                                    test_size=0.30, random_state=87)
```
##### There was 3 colums of non-numeric columns ('cut', 'color', 'clarity'), I transformed them to numeric. Then prepare the training data and test data by using `train_test_split` for model training.


* Model training
Code for model:
```python
model = Sequential()
model.add(Dense(50, input_dim=9, activation=activation_function))
model.add(Dropout(0.1))
model.add(Dense(20, activation=activation_function))
model.add(Dense(10, activation=activation_function))
model.add(Dense(1, input_dim=9, activation="relu"))  # output layer
model.compile(loss='mean_squared_error', optimizer='Adamax', metrics=[metrics.mae])
```
##### The parameter of learning rate and epochs etc will show below in question a and b.

Code for saving model `history`
```python
model_ori = open('<model_name>.pckl', 'wb')
pickle.dump(hist.history, model_ori)
model_ori.close()
```

#### a. Show the graph on TensorBoard <br>

Code:
```python
tensorboard = TensorBoard(log_dir='./q1_3_logs', histogram_freq=0,
                          write_graph=True, write_images=False)

hist = model.fit(X_train, Y_train,
                 epochs=epochs,
                 batch_size=batch_size,
                 validation_data=(X_test, Y_test),
                 callbacks=[tensorboard])
```
Here I will show the model with parameter like this:
```
epochs = 20
learning_rate = 0.005
batch_size = 64
optimizer = 'Adamax'
activation_function = 'linear'
```
##### The result:
Training data loss and mae <br>
![2](asdqweqwe)
Test data loss and mae <br>
![3](cvfgjd)

#### b. Plot the loss and change the parameter <br>
* Model 1:
##### parameter set
```
epochs = 20
learning_rate = 0.005
batch_size = 64
optimizer = 'Adamax'
activation_function = 'linear'
```

* Model 2:
##### parameter set
```
epochs = 20
learning_rate = 0.001
batch_size = 32
optimizer = 'adam'
activation_function = 'relu'
```
* Load 2 models and plot
Code for loading history and plot:
```python
f = open('model_q1_3.pckl', 'rb')
history1 = pickle.load(f)
f.close()
f1 = open('model_q1_2.pckl', 'rb')
history2 = pickle.load(f1)
f1.close()
# mae
plt.plot(history1['val_mean_absolute_error'])
plt.plot(history2['val_mean_absolute_error'])
plt.title('model mae')
plt.ylabel('MAE')
plt.xlabel('epoch')
plt.legend(['model_1', 'model_2'], loc='upper left')
plt.show()
# acc
plt.plot(history1['val_loss'])
plt.plot(history2['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['model_1', 'model_2'], loc='upper left')
plt.show()
```
The result: <br>
Mae: <br>
![4](gewt)

LOSS <br>

![5](ryydfh)

##### We can see that the loss and mae in model 2 always lower than the model 1. So parameter set of model 2 are better and improve the performance.

### 2. Implement Logistic Regression on following dataset <br> https://www.kaggle.com/ronitf/heart-disease-uci <br>

#### Preset:










### References
* 1. https://github.com/stratospark/food-101-keras
* 2. https://github.com/matterport/Mask_RCNN
* 3. http://blog.stratospark.com/deep-learning-applied-food-classification-deep-learning-keras.html

### Thank you
---
`Edited by Josiah Conely & Hongkun Jin (Max)`

