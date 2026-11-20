# Adapted from PFLlib (https://github.com/TsingZ0/PFLlib),
# Copyright (C) 2021 Jianqing Zhang, licensed under the Apache License 2.0.

"""Label-skew datasets (Section 6.1.2).

For each dataset, num_clients * n samples of every class (|D| = N x |K| x n), plus num_clients spare
samples per class for the Dirichlet partition, are taken from the original training and test splits in
proportion to their sizes and pooled; the pool is partitioned into clients (pathological or Dirichlet
label skew), and each client's samples are split 75:25 per class into its train and test sets.
"""

import math
import os

import numpy as np
import torch
import torchvision
import torchvision.transforms as transforms
from PIL import Image
from six.moves import urllib
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

from utils.dataset_utils import check, save_file, separate_data, split_data_proportion

CINIC_MEAN = [0.47889522, 0.47227842, 0.43047404]
CINIC_STD = [0.24205776, 0.23828046, 0.25874835]


def subsample_dataset(dataset, samples_per_class, num_classes):
    """The first samples_per_class samples of every class, in dataset order."""
    class_counts = {i: 0 for i in range(num_classes)}
    indices = []

    for i in range(len(dataset)):
        _, label = dataset[i]
        if class_counts[label] < samples_per_class:
            indices.append(i)
            class_counts[label] += 1
            if all(count == samples_per_class for count in class_counts.values()):
                break

    return torch.utils.data.Subset(dataset, indices)


class ImageFolder_custom(Dataset):
    """TinyImageNet train split (ImageFolder) or validation split (val_annotations.txt)."""

    def __init__(self, root, train=True, transform=None, target_transform=None):
        self.root = root
        self.train = train
        self.transform = transform
        self.target_transform = target_transform

        if self.train:
            imagefolder_obj = ImageFolder(os.path.join(root, "tiny-imagenet-200", "train"),
                                          transform=self.transform, target_transform=self.target_transform)
            self.samples = imagefolder_obj.samples
            self.loader = imagefolder_obj.loader
        else:
            self.samples = self.load_val_samples()
            self.loader = Image.open

    def load_val_samples(self):
        val_images_path = os.path.join(self.root, "tiny-imagenet-200", "val", "images")
        val_annotations_path = os.path.join(self.root, "tiny-imagenet-200", "val", "val_annotations.txt")

        with open(os.path.join(self.root, "tiny-imagenet-200", "wnids.txt"), "r") as f:
            label_map = {line.strip(): idx for idx, line in enumerate(f)}

        samples = []
        with open(val_annotations_path, "r") as f:
            for line in f:
                tokens = line.split()
                samples.append((os.path.join(val_images_path, tokens[0]), label_map[tokens[1]]))
        return samples

    def __getitem__(self, index):
        path, target = self.samples[index]
        sample = self.loader(path).convert("RGB")
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return sample, target

    def __len__(self):
        return len(self.samples)


def _allow_download():
    # Some mirrors reject the default urllib user agent (HTTP Error 403).
    opener = urllib.request.build_opener()
    opener.addheaders = [('User-agent', 'Mozilla/5.0')]
    urllib.request.install_opener(opener)


def pool_per_class(num_train, num_test, num_clients, samples_per_class, spare):
    """Samples per class taken from the original training and test splits (in proportion to their sizes):
    num_clients * samples_per_class in total, plus num_clients spare samples if `spare`."""
    total = num_clients * (samples_per_class + (1 if spare else 0))
    from_train = math.ceil(total * num_train / (num_train + num_test))
    return from_train, total - from_train


def load_raw_datasets(dataset, dir_path):
    """Original (train, test) splits with the transforms used in the paper."""
    root = dir_path.split("/")[0] + "/rawdata"
    t3 = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    t1 = transforms.Compose([transforms.ToTensor(), transforms.Normalize([0.5], [0.5])])

    if dataset == 'mnist':
        _allow_download()
        trainset = torchvision.datasets.MNIST(root=root, train=True, download=True, transform=t1)
        testset = torchvision.datasets.MNIST(root=root, train=False, download=True, transform=t1)
    elif dataset == 'fmnist':
        trainset = torchvision.datasets.FashionMNIST(root=root, train=True, download=True, transform=t1)
        testset = torchvision.datasets.FashionMNIST(root=root, train=False, download=True, transform=t1)
    elif dataset == 'cifar10':
        trainset = torchvision.datasets.CIFAR10(root=root, train=True, download=True, transform=t3)
        testset = torchvision.datasets.CIFAR10(root=root, train=False, download=True, transform=t3)
    elif dataset == 'cifar100':
        trainset = torchvision.datasets.CIFAR100(root=root, train=True, download=True, transform=t3)
        testset = torchvision.datasets.CIFAR100(root=root, train=False, download=True, transform=t3)
    elif dataset == 'stl10':
        _allow_download()
        trainset = torchvision.datasets.STL10(root=root, split='train', download=True, transform=t3)
        testset = torchvision.datasets.STL10(root=root, split='test', download=True, transform=t3)
    elif dataset in ['cinic10', 'cinic10-imagenet']:
        t = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean=CINIC_MEAN, std=CINIC_STD)])
        trainset = torchvision.datasets.ImageFolder(root=root + "/train", transform=t)
        testset = torchvision.datasets.ImageFolder(root=root + "/test", transform=t)
    elif dataset == 'tinyimagenet':
        if not os.path.exists('tinyimagenet/rawdata/'):
            os.system('wget --directory-prefix tinyimagenet/rawdata/ http://cs231n.stanford.edu/tiny-imagenet-200.zip')
            os.system('unzip tinyimagenet/rawdata/tiny-imagenet-200.zip -d tinyimagenet/rawdata/')
        trainset = ImageFolder_custom(root=root, train=True, transform=t3)
        testset = ImageFolder_custom(root=root, train=False, transform=t3)
    else:
        raise NotImplementedError(f"unknown dataset {dataset}")
    return trainset, testset


def _to_numpy(dataset):
    loader = torch.utils.data.DataLoader(dataset, batch_size=len(dataset), shuffle=False)
    images, labels = [], []
    for inputs, targets in loader:
        images.extend(inputs.cpu().detach().numpy())
        labels.extend(targets.cpu().detach().numpy())
    return images, labels


def generate_dataset(dataset, dir_path, num_clients, num_classes, niid, balance, partition, class_per_client,
                     train_ratio, alpha, batch_size, least_samples, samples_per_class, seed=None):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    config_path = dir_path + "/config.json"
    train_path = dir_path + "/train/"
    test_path = dir_path + "/test/"
    if check(config_path, train_path, test_path):
        return

    trainset, testset = load_raw_datasets(dataset, dir_path)
    pool = pool_per_class(len(trainset), len(testset), num_clients, samples_per_class,
                          spare=(niid and partition == 'dir'))
    trainset = subsample_dataset(trainset, pool[0], num_classes)
    testset = subsample_dataset(testset, pool[1], num_classes)
    print(f"Pool: {len(trainset)} training + {len(testset)} test samples ({pool[0]} + {pool[1]} per class requested)")
    # Spare samples for the Dirichlet partition only if the dataset has all requested samples
    # (not the case for CIFAR-100, which is used in full).
    spare = niid and partition == 'dir' and \
        len(trainset) == pool[0] * num_classes and len(testset) == pool[1] * num_classes

    train_images, train_labels = _to_numpy(trainset)
    test_images, test_labels = _to_numpy(testset)
    dataset_image = np.array(train_images + test_images)
    dataset_label = np.array(train_labels + test_labels)

    X, y, statistic = separate_data((dataset_image, dataset_label), num_clients, num_classes, alpha,
                                    least_samples, niid, balance, partition, class_per_client, spare=spare)
    train_data, test_data = split_data_proportion(X, y, train_ratio)
    save_file(config_path, train_path, test_path, train_data, test_data, num_clients, num_classes,
              statistic, alpha, batch_size, class_per_client, train_ratio, least_samples,
              {'samples_per_class': samples_per_class, 'pool_per_class': {'train': pool[0], 'test': pool[1]},
               'spare': spare, 'seed': seed},
              niid, balance, partition)
