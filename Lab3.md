# Welcome to Josiah Conely & Hongkun Jin LAB3 Wiki page

Hongkun Jin / ClassID: 14 / TeamID: unknown <br>
Josiah Conely / ClassID: 09 / TeamID: unknown 

---
## Lab3

* Code Link: <br>
[Lab3_Hongkun_Code](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/tree/master/Lab3/Lab3_Hongkun/Documentation) <br>
[Lab3_Josiah_Code](https:b%202_Josiah) <br>

* YouTube Link:<br> [Hongkun_Video](https://youtu.be/7vH1rvwFdv0) <br> [Josiah_Video](httpKmI5M)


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
![1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab3/Lab3_Hongkun/Documentation/q1-1-dataset_info.png)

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
![2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab3/Lab3_Hongkun/Documentation/q1_train_tb.png)
Test data loss and mae <br>
![3](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab3/Lab3_Hongkun/Documentation/q1_test_tb.png)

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
![4](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab3/Lab3_Hongkun/Documentation/q1_mae.png)

LOSS <br>

![5](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab3/Lab3_Hongkun/Documentation/q1_loss.png)

##### We can see that the loss and mae in model 2 always lower than the model 1. So parameter set of model 2 are better and improve the performance.

### 2. Implement Logistic Regression on following dataset <br> https://www.kaggle.com/ronitf/heart-disease-uci <br>

#### a. Normalize the data before feeding it to the model
* Read dataset
```python
dataset = pd.read_csv("heart_q2.csv")
```
##### Data describe
![1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab3/Lab3_Hongkun/Documentation/q2_describe1.png)

* Normalize dataset columns to 0.0-1.0
```python
dataset = dataset.astype('float32')
dataset['age'] = dataset['age'] / max(dataset['age'])
dataset['cp'] = dataset['cp'] / max(dataset['cp'])
dataset['trestbps'] = dataset['trestbps'] / max(dataset['trestbps'])
dataset['chol'] = dataset['chol'] / max(dataset['chol'])
dataset['fbs'] = dataset['fbs'] / max(dataset['fbs'])
dataset['restecg'] = dataset['restecg'] / max(dataset['restecg'])
dataset['thalach'] = dataset['thalach'] / max(dataset['thalach'])
dataset['exang'] = dataset['exang'] / max(dataset['exang'])
dataset['oldpeak'] = dataset['oldpeak'] / max(dataset['oldpeak'])
dataset['slope'] = dataset['slope'] / max(dataset['slope'])
dataset['ca'] = dataset['ca'] / max(dataset['ca'])
dataset['thal'] = dataset['thal'] / max(dataset['thal'])
```
##### Normalize all the data columns to 0-1.
##### new data describe
![2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab3/Lab3_Hongkun/Documentation/q2_des2.png)

* Training and test data
Code:
```python
all_data = dataset.drop(['target'], axis=1)
all_target = dataset['target']
X_train, X_test, Y_train, Y_test = train_test_split(all_data, all_target,
                                                    test_size=0.30, random_state=87)
```

#### b. Show the Loss on TensorBoard
* Model set
```python
np.random.seed(123)
model = Sequential()  # create model
model.add(Dense(20, input_dim=13, activation='relu'))  # hidden layer
model.add(Dense(10, activation='relu'))  # hidden layer
model.add(Dense(1, activation='sigmoid'))  # output layer
epochs = 60
learning_rate = 0.001
decay_rate = learning_rate / epochs
momentum = 0.8
sgd = SGD(lr=learning_rate, momentum=momentum, decay=decay_rate, nesterov=False)
model.compile(loss='binary_crossentropy', optimizer=sgd, metrics=["accuracy"])
```
* Tensorboard code

Same as question 1, add the code:
```python
tensorboard = TensorBoard(log_dir='./q2_logs', histogram_freq=0,
                          write_graph=True, write_images=False)

hist = model.fit(X_train, Y_train,
                 epochs=epochs,
                 batch_size=2,
                 validation_data=(X_test, Y_test))
```

##### Result:

![3](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab3/Lab3_Hongkun/Documentation/q2_val_loss.png)

##### From the image above, the test data acc is around 0.78 after 40 epochs. And loss increase after 40 epochs also. So, the model training maybe overfitted when the epochs over 40.

#### c. Change three hyperparameters and report how the accuracy changes

* hyperparameters before:
```
learning_rate = 0.001
decay_rate = learning_rate / epochs
momentum = 0.8
sgd = SGD(lr=learning_rate, momentum=momentum, decay=decay_rate, nesterov=False)
optimizer=sgd
```
* change hyperparameters to:
```
learning_rate = 0.0005
optimizer='adam'
```
* Result change:
![4](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab3/Lab3_Hongkun/Documentation/q2_acc.png)

We can see that the new model is slightly better than the former model.

### 3. Implement the image classification with CNN model on any one of the following datasets <br>
> https://www.kaggle.com/slothkong/10-monkey-species <br>
> https://www.kaggle.com/prasunroy/natural-images <br>

#### Preset

* Dataset
The dataset I used is `10-monkey-species`.

* Paths and label
```python
# Set paths
training_dir = Path('./q3/training/')
val_dir = Path('./q3/validation/')
labels = Path('./q3/monkey_labels.txt')
# label info
cols = ['Label', 'Latin_Name', 'Common_Name', 'Train_Images', 'Val_Images']
labels_pd = pd.read_csv("./q3/monkey_labels.txt", names=cols, skiprows=1)
```
* Data generator
Code:
```python
# Training generator
train_datagen = ImageDataGenerator(rescale=1./255)
train_generator = train_datagen.flow_from_directory(training_dir,
                                                    target_size=(image_height, image_width),
                                                    batch_size=batch_size,
                                                    seed=seed,
                                                    shuffle=True,
                                                    class_mode='categorical')

# Val generator
test_datagen = ImageDataGenerator(rescale=1./255)
test_generator = test_datagen.flow_from_directory(val_dir,
                                                  target_size=(image_height, image_width),
                                                  batch_size=batch_size,
                                                  seed=seed,
                                                  shuffle=False,
                                                  class_mode='categorical')
train_num = train_generator.samples
val_num = test_generator.samples
```

##### I used the `ImageDataGenerator` to generate the training data and test data. Resize the data image to 150x150x3. Batch_size is 32.

* Model creating
Code:
```python
model = Sequential()
model.add(Conv2D(32, (3, 3), input_shape=(150, 150, 3), padding='same', activation='relu'))
model.add(Dropout(0.2))
model.add(Conv2D(32, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Conv2D(64, (3, 3), padding='same', activation='relu'))
model.add(Dropout(0.2))
model.add(Conv2D(64, (3, 3), activation='relu', padding='same'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Flatten())
model.add(Dense(512, activation='relu'))
model.add(Dropout(0.4))
model.add(Dense(10, activation='softmax'))
```
##### CNN model layers.

* Compile model
```python
epochs = 30
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
```

* Fit the model
```python
hist = model.fit_generator(train_generator,
                           steps_per_epoch=train_num // batch_size,
                           validation_data=test_generator,
                           validation_steps=val_num // batch_size,
                           epochs=epochs,
                           verbose=1,
                           callbacks=[tensorboard])
```

* Result based on tensorboard:

##### Training data acc and loss

![1](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab3/Lab3_Hongkun/Documentation/q3_train.png)

##### Test data acc and loss

![2](https://github.com/MaxGolden/5590_Python_Deep_Learning_Lab/blob/master/Lab3/Lab3_Hongkun/Documentation/q3_test.png)

##### From the training data, the acc is near to 1 and loss near to 0, which is good. But from the image of val_data acc and loss, after 11 epochs, the loss starts to increase and acc decrease. So, the model training is overfitted after 11 steps.


* END of Hongkun Jin lab section

## Section 2. Lab question 4,5,6 - `Josiah Conely`


* ------------


### References
> 1. https://medium.com/the-theory-of-everything/understanding-activation-functions-in-neural-networks-9491262884e0
> 2. https://towardsdatascience.com/lstm-by-example-using-tensorflow-feb0c1968537 
> 3. https://medium.com/@erikhallstrm/hello-world-rnn-83cd7105b767 
> 4. https://towardsdatascience.com/exploring-activation-functions-for-neural-networks-73498da59b02 
> 5. https://medium.com/lingvo-masino/introduction-to-recurrent-neural-network-d77a3fe2c56c 

### Thank you
---
`Edited by Josiah Conely & Hongkun Jin (Max)`

