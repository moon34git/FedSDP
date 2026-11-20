# Adapted from PFLlib (https://github.com/TsingZ0/PFLlib),
# Copyright (C) 2021 Jianqing Zhang, licensed under the Apache License 2.0.

import numpy as np
import os
import torch
from PIL import Image

from .corruption import (
    gaussian_noise,
    shot_noise,
    impulse_noise,
    defocus_blur,
    gaussian_blur,
    brightness,
    contrast,
    pixelate,
    saturate,
)

CORRUPTION_FUNCS = {
    "gaussian_noise": gaussian_noise,
    "shot_noise": shot_noise,
    "impulse_noise": impulse_noise,
    "defocus_blur": defocus_blur,
    "gaussian_blur": gaussian_blur,
    "brightness": brightness,
    "contrast": contrast,
    "pixelate": pixelate,
    "saturate": saturate,
}



def read_data(dataset, idx, data_dir, is_train=True):
    if is_train:
        train_data_dir = os.path.join(data_dir, 'train/')

        train_file = train_data_dir + str(idx) + '.npz'
        
        with open(train_file, 'rb') as f:
            train_data = np.load(f, allow_pickle=True)['data'].tolist()
            
        return train_data

    else:
        test_data_dir = os.path.join(data_dir, 'test/')

        test_file = test_data_dir + str(idx) + '.npz'
        with open(test_file, 'rb') as f:
            test_data = np.load(f, allow_pickle=True)['data'].tolist()

        return test_data
    

def read_client_c_data(dataset, idx, data_dir, is_train=True, corruption_mapping=None):
    assert corruption_mapping is not None, "corruption_mapping must be provided"

    data = read_data(dataset, idx, data_dir, is_train)
    X = torch.Tensor(data['x']).type(torch.float32)
    y = torch.Tensor(data['y']).type(torch.int64)

    corruption_name = corruption_mapping[str(idx)][0]
    if corruption_name != "original":
        corruption_fn = CORRUPTION_FUNCS[corruption_name]
        severity = corruption_mapping[str(idx)][1]
        X_np = X.numpy().transpose(0, 2, 3, 1)  # (N, C, H, W) → (N, H, W, C)

        for i in range(len(X_np)):
            img = Image.fromarray(np.rint((X_np[i] * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8))
            corrupted = corruption_fn(img, severity=severity)
            X_np[i] = np.array(corrupted).astype(np.float32) / 255.0 * 2 - 1

        X = torch.Tensor(X_np.transpose(0, 3, 1, 2))  # (N, H, W, C) → (N, C, H, W)

        return [(x, y_) for x, y_ in zip(X, y)]

    else:
        return [(x, y_) for x, y_ in zip(X, y)]



def read_client_data(dataset, idx, data_dir, is_train=True):
    if is_train:
        train_data = read_data(dataset, idx, data_dir, is_train)
        X_train = torch.Tensor(train_data['x']).type(torch.float32)
        y_train = torch.Tensor(train_data['y']).type(torch.int64)

        train_data = [(x, y) for x, y in zip(X_train, y_train)]
        return train_data
    else:
        test_data = read_data(dataset, idx, data_dir, is_train)
        X_test = torch.Tensor(test_data['x']).type(torch.float32)
        y_test = torch.Tensor(test_data['y']).type(torch.int64)
        test_data = [(x, y) for x, y in zip(X_test, y_test)]
        return test_data
