# Backpropagation implementation using MNIST's Dataset
## Why did I choose MNSIT's Handwritten digit recognition dataset ?
It was very interesting to predict handwritten digits from picture. This dataset had data in form of .npy already where training datasets shape was (600000,28,28) so it was very convinient for me to use this data as I was not needed to download pictures and use openCV to take data from each and every pixel. Also the data was already in grayscale so 1 more plus point.
Btw I downloaded this dataset from kaggle from MNIST

##  What is the paper actually asserting works better, and why?
Before this paper was published, it was difficult to say that machines are even learning (They are anyways not really learning its just we are setting some mathematical terms in such a way that they feel like they are learning (My opinion)) in neural networks.

Before when calculations were made from input to hidden layers and hidden layers to output layer, if the result is wrong, there was nothing we could do to change the parameters of weights and biases to make it correct.

Here this paper helps in the mathematical part of how we can traverse back the layers and change the values of neurons and parameters to set to make correct.

## What is the core architecture of this program?
It's very simple, there are three layers - Input layer, hidden layer and output layer

Input layer will have 784 inputs values (Image size = 28 x 28)
Hidden layer have 128 neurons/values
Output layer have 10 values (Prediction is between 0 - 9)

The weights and biases are initialised randomly first.
The when moving forward curr_layer(Single node) = Activation function((summation of product of values of previous nodes and weights) + biases(b))

Note: **In my program I have used tanh function as activation function, not sigmoid because it gives better accuracy**

And the main concept of this paper, while moving backwards it adjusts the weights as per gradient descent of cost function (Cost function is MSE)

## Results
The MNSIT data also had test data along with results so Accuracy was calculated along with that data
It came to be around 85% which can be improved by increasing epochs



