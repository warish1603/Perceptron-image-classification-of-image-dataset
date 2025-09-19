import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt


#utilising pathlib to handle file path to Simpson dataset 

#functions to read images from dataset
def read_simpson_dataset(directory):
    #
    imagepaths = []
    images = []
    labels = []

    for folder in directory.iterdir():
        if folder.is_dir():
            label = folder.name
            for img_path in folder.iterdir():
                if img_path.suffix in ['.jpg']:
                    imagepaths.append(img_path)

                    image_array = np.array(Image.open(img_path))
                    images.append(image_array)

                    labels.append(label)

    #convert my lists to numpy arrays
    images = np.array(images)
    labels = np.array(labels)

    return images,labels


#function for creating the validating set by taking 1000 images from the training set
def create_validationset(images,labels):
    #
    validation_images = images[:1000]
    validation_labels = labels[:1000]

    images = images[1000:]
    labels = labels[1000:]

    return validation_images, validation_labels


#function for saving numpy arrays in our directory
def save_numpy_arrays(ndarray,filename):
    np.save(f'{filename}.npy', ndarray)

 


#function for displaying first 3 GREYSCALE images of each dataset
def display_bw_image(image,label):
    plt.imshow(image,cmap='gray')
    plt.title(f"Label: {label}", fontsize=14, fontweight='bold')
    plt.show()
    plt.savefig(f'image_{label}.png')  
    plt.close()


#function for displaying first 3 RGB images of each dataset
def display_image(image,label):
    plt.imshow(image)
    plt.title(f"Label: {label}", fontsize=14, fontweight='bold')
    plt.show()
    plt.savefig(f'image_{label}.png')  
    plt.close()


#function for flattening image vectors
def flatten(image):
    return image.reshape(image.shape[0], -1)



#function for normalizing the images
def normalize(image):
    return image/255.0



if __name__ == "__main__":


    #directory paths
    simpson_greyscale_train_directory = Path("simpsons-mnist-master/simpsons-mnist-master/dataset/grayscale/train")
    simpson_greyscale_test_directory = Path("simpsons-mnist-master/simpsons-mnist-master/dataset/grayscale/test")
    simpson_rgb_train_directory = Path("simpsons-mnist-master/simpsons-mnist-master/dataset/rgb/train")
    simpson_rgb_test_directory = Path("simpsons-mnist-master/simpsons-mnist-master/dataset/rgb/test")

    #loading our datasets
    greytrain_images, greytrain_labels = read_simpson_dataset(simpson_greyscale_train_directory)
    greytest_images, greytest_labels = read_simpson_dataset(simpson_greyscale_test_directory)
    rgbtrain_images, rgbtrain_labels = read_simpson_dataset(simpson_rgb_train_directory)
    rgbtest_images, rgbtest_labels = read_simpson_dataset(simpson_rgb_test_directory)

    #creating validation sets
    greyvalidate_images, greyvalidate_labels = create_validationset(greytrain_images, greytrain_labels)
    rgbvalidate_images, rgbvalidate_labels = create_validationset(rgbtrain_images, rgbtrain_labels)


    print("Greyscale training data and labels shape")
    print(greytrain_images.shape , greytrain_labels.shape)

    print("Greyscale testing data and labels shape")
    print(greytest_images.shape , greytest_labels.shape)

    print("Greyscale validating data and labels shape")
    print(greyvalidate_images.shape, greyvalidate_labels.shape)

    print("RGB training data and labels shape")
    print(rgbtrain_images.shape , rgbtrain_labels.shape)

    print("RGB testing data and labels shape")
    print(rgbtest_images.shape , rgbtest_labels.shape)

    print("RGB validating data and labels shape")
    print(rgbvalidate_images.shape, rgbvalidate_labels.shape)

    #displaying first 3 images 
    for i in range(5000,5003):
        display_image(rgbtrain_images[i], rgbtrain_labels[i])

    for i in range(6000,6003):
        display_bw_image(greytrain_images[i], greytrain_labels[i])    


    #flattening image vectors 
    greytrain_images = flatten(greytrain_images)
    greyvalidate_images = flatten(greyvalidate_images)
    greytest_images = flatten(greytest_images)

    print(greytrain_images.shape)

    rgbtrain_images = flatten(rgbtrain_images)
    rgbvalidate_images = flatten(rgbvalidate_images)
    rgbtest_images = flatten(rgbtest_images)

    print(rgbvalidate_images.shape)

    """"
    #normalize images 
    greytrain_images = normalize(greytrain_images)
    greyvalidate_images = normalize(greyvalidate_images)
    greytest_images = normalize(greytest_images)

    rgbtrain_images = normalize(rgbtrain_images)
    rgbvalidate_images = normalize(rgbvalidate_images)
    rgbtest_images = normalize(rgbtest_images)
    """

    #arrays = [greytrain_images, greytrain_labels, greytest_images, greytest_labels, greyvalidate_images, greyvalidate_labels,   
    #           rgbtrain_images, rgbtrain_labels, rgbtest_images, rgbtest_labels, rgbvalidate_images, rgbvalidate_labels]

    save_numpy_arrays(greytrain_images,'greytrain_images')
    save_numpy_arrays(greytrain_labels,'greytrain_labels')
    save_numpy_arrays(greytest_images,'greytest_images')
    save_numpy_arrays(greytest_labels,'greytest_labels')
    save_numpy_arrays(greyvalidate_images,'greyvalidate_images')
    save_numpy_arrays(greyvalidate_labels,'greyvalidate_labels')
    save_numpy_arrays(rgbtrain_images,'rgbtrain_images')
    save_numpy_arrays(rgbtrain_labels,'rgbtrain_labels')
    save_numpy_arrays(rgbtest_images,'rgbtest_images')
    save_numpy_arrays(rgbtest_labels,'rgbtest_labels')
    save_numpy_arrays(rgbvalidate_images,'rgbvalidate_images')
    save_numpy_arrays(rgbvalidate_labels,'rgbvalidate_labels')

    datatype = greytrain_images.dtype
    print(datatype)
