import os
import torch
import torchvision
import torchvision.transforms as T
import numpy as np

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from torch.utils.data import TensorDataset

# Use a directory in Colab to store datasets
DATASET_DIR = "/content/data"

def build_dataset(dataset_name, is_train=False, balance=True):
    # Set image size based on dataset
    if dataset_name == "tiny-imagenet":
        image_size = 64
    elif dataset_name == "mnist":
        image_size = 28  # MNIST images are 28x28
    else:
        image_size = 32  # CIFAR-10/100 images are 32x32

    # Set different transformations based on training or testing phase
    if is_train:
        if dataset_name == "mnist":
            # Don't horizontal flip digits for mnist
            transform = T.Compose(
                [
                    T.RandomCrop(image_size, padding=4),
                    T.ToTensor(),
                ]
            )
        else:
            transform = T.Compose(
                [
                    T.RandomCrop(image_size, padding=4),
                    T.RandomHorizontalFlip(0.5),
                    T.ToTensor(),
                ]
            )
    else:
        transform = T.Compose(
            [
                T.ToTensor(),
            ]
        )

    # Handle different datasets
    if dataset_name == "cifar10":
        dataset = torchvision.datasets.CIFAR10(
            root=DATASET_DIR, train=is_train, download=True, transform=transform
        )
    elif dataset_name == "cifar100":
        dataset = torchvision.datasets.CIFAR100(
            root=DATASET_DIR, train=is_train, download=True, transform=transform
        )
    elif dataset_name == "mnist":
        dataset = torchvision.datasets.MNIST(
            root=DATASET_DIR, train=is_train, download=True, transform=transform
        )
    else:
        raise NotImplementedError("No such dataset: %s" % (dataset_name))
    
    #class balancing for MNIST
    if is_train and balance and dataset_name == "mnist":
        dataset = balance_classes_mnist(dataset)

    #gaussian noise for training data
    if is_train:
        dataset = add_gaussian_noise(dataset)

    return dataset

def balance_classes_mnist(dataset, min_samples=-1):

    y_train = np.array(dataset.targets)
    x_train = np.array(dataset.data.unsqueeze(1).float())[:, 0, :, :]

    datagen = ImageDataGenerator(
        width_shift_range=0.15,
        height_shift_range=0.15,
        zoom_range=0.1
    )

    unique, counts = np.unique(y_train, return_counts=True)
    if min_samples == -1:
        min_samples = np.max(counts)

    x_balanced = []
    y_balanced = []
    for i in range(len(unique)):
        label = unique[i]
        count = counts[i]
        indices = np.array(np.where(y_train == label)[0])
        label_images = x_train[indices]
        #add original samples
        x_balanced.extend(label_images)
        y_balanced.extend([label] * count)
        #supplement with augmented images
        num_needed = min_samples - count
        if num_needed > 0:
            new_imgs = augment_images_mnist(label_images, datagen, num_needed)
            x_balanced.extend(new_imgs)
            y_balanced.extend([label] * num_needed)
    
    x_balanced = np.clip(x_balanced, 0, 255)
    x_balanced = x_balanced / 255.0

    x_balanced = torch.tensor(np.array(x_balanced), dtype=torch.float32).unsqueeze(1)
    y_balanced = torch.tensor(y_balanced, dtype=torch.long)

    balanced_mnist_dataset = TensorDataset(x_balanced, y_balanced)

    return balanced_mnist_dataset

def augment_images_mnist(images, datagen, amount):
    images = images[:, :, :, np.newaxis]
    batch = datagen.flow(images, batch_size=amount, shuffle=True)
    augmented_images = next(batch)
    augmented_images = augmented_images[:amount]
    return np.squeeze(augmented_images, axis=-1)

def add_gaussian_noise(dataset, sigma=0.02):
    if hasattr(dataset, 'tensors'):
        x, y = dataset.tensors
        print("after balancing:")
        print(x.shape)
    else:
        # For MNIST-like dataset, stack all data and labels in a tensor form
        # Use transforms.ToTensor() to ensure images are in tensor form
        x = dataset.data.unsqueeze(1).float() / 255.0
        print("no b")
        print(x.shape)
        y = dataset.targets

    # Parameters for the Gaussian noise
    mean = 0
    sigma = 0.02

    # Generate Gaussian noise and add it directly to the data tensor
    noise = torch.normal(mean, sigma, size=x.shape)
    noisy_x = x + noise

    # Create a new TensorDataset with the noisy data
    return TensorDataset(noisy_x, y)