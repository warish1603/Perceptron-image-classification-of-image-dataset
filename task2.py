import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


def create_binary_labels(y,target_class):
    binary_labels = np.where(y == target_class, 1, 0)
    return binary_labels
#it will return numpy array of 1s and 0s where e.g homer = 1 and the rest = 0


def character_index(label):
    if label == "bart_simpson":
        return 0
    elif label == "charles_montgomery_burns":
        return 1
    elif label == "homer_simpson":
        return 2
    elif label == "krusty_the_clown":
        return 3
    elif label == "lisa_simpson":
        return 4
    elif label == "marge_simpson":
        return 5
    elif label == "millhouse_van_houten":
        return 6
    elif label == "moe_szyslak":
        return 7
    elif label == "ned_flanders":
        return 8
    elif label == "principal_skinner":
        return 9

class BinaryPerceptron:
    
    def __init__(self,n_inputs,alpha=0.1):

        #n_input = x.shape[1]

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

    def train_perceptron( self,x, y, x_v, y_v, epochs = 10, validation_acc_thresh = 0.95,error_thresh = 0.01, stopping_criterion = "epochs"):
    

        validation_accuracies = []
        train_errors = []
        predictions_list = []
        correct = 0
        predictions = 0
        #error = 0

        if stopping_criterion != 'epochs' and epochs is not None:
            max_epochs = epochs
        else:
            max_epochs = epochs if epochs is not None else np.inf

        epoch = 0
        while True:
            error = 0

            #image_label = np.array(list(zip(x,y)))
                
            for x_i,y_i in zip(x,y):
                error = (y_i - self.predict(x_i))
                #determine the error
                train_errors.append(error)

                if error !=0:
                    self.apply_learning_rule(x_i,y_i)

            #shuffle images 
            indices = np.random.permutation(len(x))
            x = x[indices]
            y = y[indices]
            #image_label = np.random.shuffle(image_label)

            # validating after each epoch 

            for i in range(len(x_v)):
                x_i = x_v[i]
                y_i = y_v[i]

                if self.predict(x_i) == y_i:
                    correct +=1
                
                predictions_list.append(self.predict(x_i))
                predictions +=1   

            validation_accuracy = correct/predictions

            print(f"Epoch: {epoch+1}, Validation Accuracy: {validation_accuracy}")
            validation_accuracies.append(validation_accuracy)   

            epoch +=1  



            final_weight = self.weights
            final_bias = self.bias

            print(final_weight)
            print(final_bias)

            # Check stopping criteria
            if stopping_criterion == 'epochs' and epoch >= max_epochs:
                break
            elif stopping_criterion == 'val accuracy' and validation_acc_thresh is not None and validation_accuracy >= validation_acc_thresh:
                break
            elif stopping_criterion == 'error_threshold' and error <= error_thresh:
                break
            elif epoch >= (max_epochs if max_epochs is not None else 10000):  # Safety break
                break

            return final_weight, final_bias, np.mean(validation_accuracies)    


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
    

    def train_multiperceptrons(self,x, y, x_v, y_v, epochs = None, validation_acc_thresh = None, error_thresh = None, stopping_criterion = None, classes = 10):

        perceptrons = []
        
        
        validation_accuracy = 0
        #predictions = 0
        #predictions_list = []
        validation_accuracies = []
        
        char_classes = ["bart_simpson", "charles_montgomery_burns", "homer_simpson", "krusty_the_clown", "lisa_simpson", "marge_simpson", "millhouse_van_houten", "moe_szyslak", "ned_flanders", "principal_skinner"]
        epoch_count = 0
        

        max_epochs = epochs if epochs is not None else 1000


        #p = MultiClassPerceptron(x.shape[1], classes=classes)
        #p.perceptrons = alist of my 10 perceptrons 

        while True:

            percep_error = 0
            percep_errors = []

            #objective is train each perceptron in the list for each epoch 
            for i, perceptron in enumerate(self.perceptrons):
                binary_y = create_binary_labels(y,char_classes[i])
                for x_i,y_i in zip(x,binary_y):
                    #error = y_i - self.predict(x_i)
                    percep_error = (y_i - perceptron.predict(x_i))**2
                    percep_errors.append(percep_error)

                    #train_errors.append(error)
                    if percep_error !=0:
                        perceptron.apply_learning_rule(x_i,y_i)

                        
                
            #shuffle images 
            indices = np.random.permutation(len(x))
            x = x[indices]
            y = y[indices]

            epoch_count +=1
            #error = error + percep_error

            one_epoch_error = np.mean(percep_errors)

            if stopping_criterion == "error threshold":
                print(f"Epoch: {epoch_count}, One Epoch Error: {one_epoch_error}")

            #validate after every 10 epochs
            if (epoch_count % 10) == 0:
                correct = 0
                for i in range(len(x_v)):
                    x_i = x_v[i]

                    y_i = character_index(y_v[i])

                    if self.predict(x_i) == y_i:
                        correct +=1

                    #predictions_list.append(self.predict(x_i))
                   

                validation_accuracy = correct/len(x_v)

                for i in range(10):
                    x_i = x_v[i]
                    true_label = y_v[i]
                    predicted_label = self.predict(x_i)
                    print(f"Sample {i}: True: {true_label}, Predicted: {predicted_label}")

                #print after every 10 epochs
                print(f"Epoch: {epoch_count}, Validation Accuracy: {validation_accuracy}")
                validation_accuracies.append(validation_accuracy)


            #stopping criterias and dat
            if stopping_criterion == 'epochs' and epoch_count >= max_epochs:
                break
            elif stopping_criterion == 'validation accuracy' and validation_acc_thresh is not None and validation_accuracy >= validation_acc_thresh:
                print(f"Stopping training as validation accuracy {validation_accuracy} has reached the threshold of {validation_acc_thresh}.")
                break
            elif stopping_criterion == 'error threshold' and one_epoch_error <= error_thresh:
                break
            elif epoch_count >= (max_epochs if max_epochs is not None else 10000):  # Safety break
                break

        ### print final weigth for each perceptron
        #for perceptron in self.perceptrons:
        #    #final_weight = perceptron.weights
        #    final_bias = perceptron.bias
        #
        #    print(f"Perceptron for class {char_classes[self.perceptrons.index(perceptron)]}:")
        #    print("final weight: TOO LARGE TO PRINT")
        #    #print(final_weight)
        #    print("final bias:")
        #    print(final_bias)    

        #return [perceptron.weights for perceptron in self.perceptrons], [perceptron.bias for perceptron in self.perceptrons], (np.mean(validation_accuracies)*100)

    #learning rule for multiclass perceptron
    #     
    
    