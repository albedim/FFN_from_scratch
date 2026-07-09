import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from model import NeuralNetwork


data = pd.read_csv('train.csv')
# convert dataframe to numpy array for faster computation
data = np.array(data)
# m = number of samples, n = number of columns (label + pixels)
m, n = data.shape
# shuffle dataset to avoid learning order bias
np.random.shuffle(data)


# first 1000 samples used as development/validation set
data_dev = data[0:1000].T
# labels for dev set
Y_dev = data_dev[0]
# pixel values for dev set (1 to 784)
X_dev = data_dev[1:n]
# normalize pixel values from [0, 255] to [0, 1]
X_dev = X_dev / 255.


# remaining data used for training
data_train = data[1000:m].T
# training labels
Y_train = data_train[0]
# training images (784 pixels per image)
X_train = data_train[1:n]
# normalize training inputs
X_train = X_train / 255.
# number of training examples
_, m_train = X_train.shape


nn = NeuralNetwork()
# train the model
nn.gradient_descent(X_train, Y_train, 0.10, 1000)


def test_prediction(index, model):
    # select single image (784, 1)
    current_image = X_train[:, index, None]
    # call prediction method from our class
    prediction = model.make_predictions(current_image)
    # true label
    label = Y_train[index]
    print("Prediction: ", prediction)
    print("Label: ", label)
    # reshape into 28x28 image for visualization
    current_image = current_image.reshape((28, 28)) * 255
    # display image
    plt.gray()
    plt.imshow(current_image, interpolation='nearest')
    plt.show()


test_prediction(0, nn)
test_prediction(1, nn)
test_prediction(2, nn)
test_prediction(3, nn)