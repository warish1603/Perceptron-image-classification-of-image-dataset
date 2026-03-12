
from task2 import BinaryPerceptron
from task2 import MultiClassPerceptron
from task2 import create_binary_labels
import numpy as np
from task4 import normalize
from task4 import standardize
from sklearn.metrics import confusion_matrix
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.cm as cm
import matplotlib.pyplot as plt


## evaluating my final models 

def final_model(model,alpha,feature_norm,initialisation_func,x,x_v,x_t):
    
    #setting optimum feature normalization strategy
    x = feature_norm(x)
    x_v = feature_norm(x_v)
    x_t = feature_norm(x_t)

    #setting optimum initialisation
    for perceptron in model.perceptrons:
        
        perceptron.alpha = alpha
        perceptron.weights = initialisation_func()
        #print(perceptron.weights)
        perceptron.bias = 0.0

    #setting optimum alpha
    #model.alpha = alpha    

    return model,x,x_v,x_t  

def gaussian_init(x):
    return np.random.normal(0.0,0.1,x)

def uniform_init(x):
    return np.random.uniform(-0.01,0.01,x)

def zero_init(x):
    return np.zeros(x)    

def prediction_list(model,x,y):
    char_classes = ["bart_simpson", "charles_montgomery_burns", "homer_simpson", "krusty_the_clown", "lisa_simpson", "marge_simpson", "millhouse_van_houten", "moe_szyslak", "ned_flanders", "principal_skinner"]
        
    y_pred = []
    for x_i,y_i in zip(x,y):
        yp = model.predict(x_i)
        yp_label = char_classes[yp]
        y_pred.append(yp_label)

    return y_pred    

#evaluation function
def evaluation(model,x,y):
    #i want to do evaluation of each class and then of the entire model

    char_classes = ["bart_simpson", "charles_montgomery_burns", "homer_simpson", "krusty_the_clown", "lisa_simpson", "marge_simpson", "millhouse_van_houten", "moe_szyslak", "ned_flanders", "principal_skinner"]

    for i, perceptron in enumerate(model.perceptrons):
        binary_y = create_binary_labels(y,char_classes[i])

        print(f"Evaluation of class: {char_classes[i]}")
        print(f"Accuracy: {perceptron.accuracy(x,binary_y)}")
        print(f"Precision: {perceptron.precision(x,binary_y)}")
        print(f"Recall: {perceptron.recall(x,binary_y)}")
        print(f"F1 Score: {perceptron.f1_score(x,binary_y)}")
        print("")
        print("")

    print("Overall evaluation") 
    print(f"Accuracy: {model.accuracy(x,y)}")
    print(f"Precision: {model.precision(x,y)}")
    print(f"Recall: {model.recall(x,y)}")
    print(f"F1 Score: {model.f1_score(x,y)}")
    print("")
    print("")

    ##visualise confusion matrix

    y_pred = prediction_list(model,x,y)
    matrix = confusion_matrix(y,y_pred)

    labels = np.unique(y)

    chart = ConfusionMatrixDisplay(confusion_matrix = matrix,display_labels = labels)

    chart.plot(cmap = cm.Blues)
    plt.title("Confusion Matrix")
    plt.show()


if __name__ == "__main__":

    print("Beginning...")
    
    #training data
    x = np.load('greytrain_images.npy')


    xr = np.load('rgbtrain_images.npy')


    y = np.load('greytrain_labels.npy')
    yr = np.load('rgbtrain_labels.npy')

    #validation data
    x_v = np.load('greyvalidate_images.npy')


    xr_v = np.load('rgbvalidate_images.npy')

    
    y_v = np.load('greyvalidate_labels.npy')
    yr_v = np.load('rgbvalidate_labels.npy')

    #test data
    x_t = np.load('greytest_images.npy')


    xr_t = np.load('rgbtest_images.npy')


    y_t = np.load('greytest_labels.npy')
    yr_t = np.load('rgbtest_labels.npy')

    print("Loading done...")


    model_grey = MultiClassPerceptron(x.shape[1])
    model_rgb = MultiClassPerceptron(xr.shape[1])

    print("Models creatd...")

    #creating final model with optimum prameters
    model_grey,x,x_v,x_t = final_model(model_grey,0.1,standardize,lambda: zero_init(x.shape[1]),x,x_v,x_t)
    model_rgb,xr,xr_v,xr_t = final_model(model_rgb,0.1,standardize,lambda: uniform_init(xr.shape[1]),xr,xr_v,xr_t)

    print("Models updated with optimum params...")

    #train each model
    print("Model for greyscale with 68% val thresh training beginning...")

    model_grey.train_multiperceptrons(x,y,x_v,y_v,epochs = 110, stopping_criterion = "epochs")

    print("Model for rgb with 80% val thresh training beginning...")
    model_rgb.train_multiperceptrons(xr,yr,xr_v,yr_v,epochs = 110, stopping_criterion = "epochs")

    print("Training done...")



    #evaluate for validation dataset
    print("Evaluation of the greyscale model using validation data")
    print("----------------------------------------------------------------------------------")
    evaluation(model_grey,x_v,y_v)

    print("")
    print("Evaluation of the greyscale model using test data")
    print("----------------------------------------------------------------------------------")
    evaluation(model_grey,x_t,y_t)

    print("")
    print("Evaluation of the rgb model using validation data")
    print("----------------------------------------------------------------------------------")
    evaluation(model_rgb,xr_v,yr_v)

    print("")
    print("Evaluation of the rgb model using test data")
    print("----------------------------------------------------------------------------------")
    evaluation(model_rgb,xr_t,yr_t)
