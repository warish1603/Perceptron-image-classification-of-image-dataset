import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

class BinaryPerceptron:
    
    def __init__(self,n_inputs,alpha=0.1):
        #creating an numpy array of weights with same number of inputs 
        self.weights = np.random.uniform(-0.01, 0.01, n_inputs)
        #using uniform random initialization
        #can use weights as random values as well

        self.bias = 0.1
        self.alpha = alpha


    def net_input(self,x):
        return np.dot(x,self.weights) + self.bias

    def predict(self,x):
        #my x will be a numpy array
        #x = np.array(x,dtype= Image)
        net_input = self.net_input(x)
        return 1 if net_input >=0 else 0
    
    def apply_learning_rule(self, x,y):
        #x being my image numpy arrays and y being my numpy labels
        
        y_hat = self.predict(x)
        error = y-y_hat
        self.weights += self.alpha * error * x
        self.bias += self.alpha * error


class MultiClassPerceptron:
    #use 10 binary perceptrons for 10 classifications with a method predict that outputs either 0-9, 
    #where each number corresponds to a asimpson character
    #utilising binary perceptron class within this class
    #class with greatest net input is the predicted class

    def __init__(self,n_inputs,classes = 10,alpha=0.1):
        #
        self.classes = classes
        #list of my 10 binary perceptrons
        self.perceptrons = [BinaryPerceptron(n_inputs,alpha) for _ in range(classes)]

    def predict(self,x):
        scores = [p.net_input(x) for p in self.perceptrons]

        #outputs = [p.predict(x) for p in self.perceptrons]
        #return np.argmax(outputs)
        return scores.index(max(scores)) and np.argmax(scores)


    #learning rule for multiclass perceptron
    #     
    
    