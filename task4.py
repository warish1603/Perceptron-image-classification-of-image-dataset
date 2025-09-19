#training my two models

from locale import normalize
from task2 import BinaryPerceptron
from task2 import MultiClassPerceptron
import numpy as np



def normalize(image):
    return image/255.0

def standardize(images):
    mean = np.mean(images, axis=0)
    std = np.std(images, axis=0)

    #for zero div error
    std = np.where(std == 0, 1.0,std)

    #for empty val error
    mean = np.nan_to_num(mean, nan=0.0)
    std = np.nan_to_num(std, nan=1.0)

    standardized_images = (images - mean) / std  # Adding a small value to avoid division by zero
    return standardized_images

#hyperparameter tuning 

#tuning learning rate (alpha)
def hyperparameter_tuning(model,x,y,x_v,y_v):
    alphas = [0.01, 0.05, 0.1,0.2, 0.5]

    n_inputs = x.shape[1]
    initialisation = [np.zeros(n_inputs),np.random.uniform(-0.01, 0.01, n_inputs), np.random.normal(0.0,0.1, n_inputs)]
    init_index = ["zero initialization", "uniform random initialization", "gaussian initialization"]
    feature_norm = [None, normalize, standardize]
    norm_names = ["None", "normalized", "standardized"]

    #loop through alphas
    for f in feature_norm:
        for i in range(len(initialisation)):
            for alpha in alphas:
                #
                x_temp = f(x.copy()) if f is not None else x.copy()
                x_v_temp = f(x_v.copy()) if f is not None else x_v.copy()

                for perceptron in model.perceptrons:
                    perceptron.weights = initialisation[i]

                model.alpha = alpha
                model.train_multiperceptrons(x_temp,y,x_v_temp,y_v,stopping_criterion ='epochs' ,epochs = 200)
                print(f"Alpha: {alpha}, Normalisation: {norm_names[feature_norm.index(f)]}, Initialisation: {init_index[i]}, Validation Accuracy: {model.mean_validation_acc}")

if __name__ == "__main__":

    x = np.load('greytrain_images.npy')
    x = x.reshape(x.shape[0],-1)

    xr = np.load('rgbtrain_images.npy')
    xr = xr.reshape(xr.shape[0],-1)

    y = np.load('greytrain_labels.npy')
    yr = np.load('rgbtrain_labels.npy')

    x_v = np.load('greyvalidate_images.npy')
    x_v = x_v.reshape(x_v.shape[0], -1)

    xr_v = np.load('rgbvalidate_images.npy')
    xr_v = xr_v.reshape(xr_v.shape[0], -1)
    
    y_v = np.load('greyvalidate_labels.npy')
    yr_v = np.load('rgbvalidate_labels.npy')

    model_grey = MultiClassPerceptron(x.shape[1],10,alpha=0.1)
    model_rgb = MultiClassPerceptron(xr.shape[1],10,alpha=0.1)

    print("Hyperparameter tuning for the GREYSCALE images MODEL")
    print("---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------")
    print("")
    hyperparameter_tuning(model_grey,x,y,x_v,y_v)
    print("")
    print("---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------")
    print("")
    print("Hyperparameter tuning for the RGB images MODEL")
    print("---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------")
    print("")
    hyperparameter_tuning(model_rgb,xr,yr,xr_v,yr_v)