import task2
import numpy as np

"""Implement a perceptron training loop
for greyscale images """

#you can use a fixed number of epochs

def train_perceptron( x, y, x_v, y_v, epochs = 10, validation_acc_thresh = 0.95,error_thresh = 0.01, stopping_criterion = "epochs"):
    

    p = task2.BinaryPerceptron(x.shape[1],alpha=0.1)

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
            error = (y_i - p.predict(x_i))
            #determine the error
            train_errors.append(error)

            if error !=0:
                p.apply_learning_rule(x_i,y_i)

        #shuffle images 
        indices = np.random.permutation(len(x))
        x = x[indices]
        y = y[indices]
        #image_label = np.random.shuffle(image_label)

        # validating after each epoch 

        for i in range(len(x_v)):
            x_i = x_v[i]
            y_i = y_v[i]

            if p.predict(x_i) == y_i:
                correct +=1
            
            predictions_list.append(p.predict(x_i))
            predictions +=1   

        validation_accuracy = correct/predictions

        print(f"Epoch: {epoch+1}, Validation Accuracy: {validation_accuracy}")
        validation_accuracies.append(validation_accuracy)   

        epoch +=1  



        final_weight = p.weights
        final_bias = p.bias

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


"""Implement a multiclass perceptron training loop
for greyscale images """

#you can use a fixed number of epochs

#corresponding indexes to characters
bart_simpson = 0
charles_montgomery_burns = 1
homer_simpson = 2
krusty_the_clown = 3
lisa_simpson = 4
marge_simpson = 5
millhouse_van_houten = 6
moe_szyslak = 7
ned_flanders = 8
principal_skinner = 9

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
    


def create_binary_labels(y,target_class):
    binary_labels = np.where(y == target_class, 1, 0)
    return binary_labels
#it will return numpy array of 1s and 0s where e.g homer = 1 and the rest = 0


def train_multiperceptrons(self,x, y, x_v, y_v,classes = 10, epochs = 10, validation_acc_thresh = 0.95,error_thresh = 0.01, stopping_criterion = "epochs"):

    perceptrons = []
    error = 0
    epoch_count = 0
    correct = 0
    predictions = 0
    predictions_list = []
    validation_accuracies = []
    train_errors = []
    char_classes = ["bart_simpson", "charles_montgomery_burns", "homer_simpson", "krusty_the_clown", "lisa_simpson", "marge_simpson", "millhouse_van_houten", "moe_szyslak", "ned_flanders", "principal_skinner"]


    if stopping_criterion != 'epochs' and epochs is not None:
        max_epochs = epochs
    else:
        max_epochs = epochs if epochs is not None else np.inf


    p = task2.MultiClassPerceptron(x.shape[1], classes=classes)
    #p.perceptrons = alist of my 10 perceptrons 

    while True:

        #objective is train each perceptron in the list for each epoch 
        for i, perceptron in enumerate(p.perceptrons):
            binary_y = create_binary_labels(y,char_classes[i])
            for x_i,y_i in zip(x,binary_y):
                error = y_i - self.predict(x_i)
                train_errors.append(error)
                if error !=0:
                    perceptron.apply_learning_rule(x_i,y_i)
            
            #shuffle images 
            indices = np.random.permutation(len(x))
            x = x[indices]
            y = y[indices]

            epoch_count +=1


        #validate after every 10 epochs
        if epoch_count % 10 == 0:
            for i in range(len(x_v)):
                x_i = x_v[i]

                label_index = np(character_index(y_v))
                y_i = label_index[i]

                if p.predict(x_i) == y_i:
                    correct +=1
                
                predictions_list.append(p.predict(x_i))
                predictions +=1   

            validation_accuracy = correct/predictions

            print(f"Epoch: {epoch_count}, Validation Accuracy: {validation_accuracy}")
            validation_accuracies.append(validation_accuracy)

        ### print final weigth for each perceptron
        for perceptron in p.perceptrons:
            final_weight = perceptron.weights
            final_bias = perceptron.bias

            print(final_weight)
            print(final_bias)    

        #stopping criterias and dat
        if stopping_criterion == 'epochs' and epoch >= max_epochs:
            break
        elif stopping_criterion == 'val accuracy' and validation_acc_thresh is not None and validation_accuracy >= validation_acc_thresh:
            break
        elif stopping_criterion == 'error_threshold' and error <= error_thresh:
            break
        elif epoch >= (max_epochs if max_epochs is not None else 10000):  # Safety break
            break

    return [perceptron.weights for perceptron in p.perceptrons], [perceptron.bias for perceptron in p.perceptrons], np.mean(validation_accuracies)
            

    

    epoch = 0
    while True:
        error = 0

        #image_label = np.array(list(zip(x,y)))
            
        for x_i,y_1 in zip(x,y):
            error = (y_1 - p.predict(x_i))
            #determine the error
            train_errors.append(error)

            if error !=0:
                p.apply_learning_rule(x_i,y_1)

        #shuffle images 
        indices = np.random.permutation(len(x))
        x = x[indices]
        y = y[indices]
        #image_label = np.random.shuffle(image_label)

        # validating after each epoch 

        for i in range(len(x_v)):
            x_i = x_v[i]
            y_i = y_v[i]

            if p.predict(x_i) == y_i:
                correct +=1
            
            predictions_list.append(p.predict(x_i))
            predictions +=1   

        validation_accuracy = correct/predictions

        print(f"Epoch: {epoch+1}, Validation Accuracy: {validation_accuracy}")
        validation_accuracies.append(validation_accuracy)   

        epoch +=1  



        final_weight = p.weights
        final_bias = p.bias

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
    



if __name__ == "__main__":

    x = np.load('greytrain_images.npy')
    y = np.load('greytrain_labels.npy')

    x_v = np.load('greyvalidate_images.npy')
    y_v = np.load('greyvalidate_labels.npy')

    print(train_perceptron(x,y,x_v,y_v,epochs=10,stopping_criterion='epochs'))


