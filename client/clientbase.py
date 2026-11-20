# Adapted from PFLlib (https://github.com/TsingZ0/PFLlib),
# Copyright (C) 2021 Jianqing Zhang, licensed under the Apache License 2.0.

import copy
import json

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from utils.data_utils import read_client_data, read_client_c_data


class Client(object):
    """
    Base class for clients in federated learning.
    """

    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        self.model = copy.deepcopy(args.model)
        self.algorithm = args.algorithm
        self.dataset = args.dataset
        self.device = args.device
        self.id = id  # integer

        self.num_classes = args.num_classes
        self.train_samples = train_samples
        self.test_samples = test_samples
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate

        self.data_dir = args.data_dir
        self.local_epoch1 = args.local_epoch1
        self.local_epoch2 = args.local_epoch2
        self.local_epoch3 = args.local_epoch3
        self.lda = args.lamda

        # CIFAR-10-SC: each client's samples are corrupted with its own (type, severity)
        # from the mapping file when they are loaded (Section 6.1.2).
        self.corruption_mapping = None
        if args.corruption_mapping:
            with open(args.corruption_mapping, "r") as f:
                self.corruption_mapping = json.load(f)

        self.train_slow = kwargs['train_slow']
        self.send_slow = kwargs['send_slow']
        self.train_time_cost = {'num_rounds': 0, 'total_cost': 0.0}
        self.send_time_cost = {'num_rounds': 0, 'total_cost': 0.0}

        self.loss = nn.CrossEntropyLoss()

        self.learning_rate_decay = args.learning_rate_decay

        if self.id == 0:
            print('-' * 100)
            print('Local Learning Rate: ', self.learning_rate)
            print('Local Epochs (Stage 1 / 2 / 3): ', self.local_epoch1, self.local_epoch2, self.local_epoch3)
            print('Lambda: ', self.lda)
            print('-' * 100)

    def _read(self, is_train):
        if self.corruption_mapping is None:
            return read_client_data(self.dataset, self.id, self.data_dir, is_train=is_train)
        return read_client_c_data(self.dataset, self.id, self.data_dir, is_train=is_train,
                                  corruption_mapping=self.corruption_mapping)

    def load_train_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        train_data = self._read(is_train=True)
        return DataLoader(train_data, batch_size, drop_last=True, shuffle=True)

    def load_test_data(self, batch_size=None):
        if batch_size is None:
            batch_size = self.batch_size
        test_data = self._read(is_train=False)
        return DataLoader(test_data, batch_size, drop_last=False, shuffle=False)

    def set_parameters(self, model):
        for new_param, old_param in zip(model.parameters(), self.model.parameters()):
            old_param.data = new_param.data.clone()

    def test_metrics(self):
        """Correct predictions and number of samples on the client's own test set."""
        testloader = self.load_test_data()
        self.model.eval()

        test_acc, test_num = 0, 0
        with torch.no_grad():
            for x, y in testloader:
                x = (x[0] if isinstance(x, list) else x).to(self.device)
                y = y.to(self.device)
                test_acc += (torch.argmax(self.model(x), dim=1) == y).sum().item()
                test_num += y.shape[0]

        return test_acc, test_num
