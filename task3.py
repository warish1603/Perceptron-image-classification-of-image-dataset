from task2 import BinaryPerceptron
from task2 import MultiClassPerceptron
import numpy as np


"""Implement a multiclass perceptron training loop
for greyscale images """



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

if __name__ == "__main__":

    x = np.load('greytrain_images.npy')
    y = np.load('greytrain_labels.npy')

    x_v = np.load('greyvalidate_images.npy')
    y_v = np.load('greyvalidate_labels.npy')

    model_m = MultiClassPerceptron(x.shape[1],10,alpha=0.1)
    model_m.train_multiperceptrons(x,y,x_v,y_v,stopping_criterion ='validation accuracy' ,validation_acc_thresh = 0.7)




