import os
import torch
import torchvision
import torchvision.transforms as T

# Use a directory in Colab to store datasets
DATASET_DIR = "/content/data"

def build_dataset(dataset_name, is_train=False):
    # Set image size based on dataset
    if dataset_name == "tiny-imagenet":
        image_size = 64
    elif dataset_name == "mnist":
        image_size = 28  # MNIST images are 28x28
    else:
        image_size = 32  # CIFAR-10/100 images are 32x32

    # Set different transformations based on training or testing phase
    if is_train:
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

    return dataset