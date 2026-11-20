# Adapted from PFLlib (https://github.com/TsingZ0/PFLlib),
# Copyright (C) 2021 Jianqing Zhang, licensed under the Apache License 2.0.

import copy
from collections import defaultdict

import numpy as np

from utils.data_utils import read_client_data

# Seed of the client sampling used in all experiments of the paper.
np.random.seed(18)


class Server(object):
    def __init__(self, args, times):
        self.args = args
        self.device = args.device
        self.dataset = args.dataset
        self.num_classes = args.num_classes
        self.global_rounds = args.global_rounds
        self.batch_size = args.batch_size
        self.learning_rate = args.local_learning_rate
        self.global_model = copy.deepcopy(args.model)
        self.num_clients = args.num_clients
        self.join_ratio = args.join_ratio
        self.random_join_ratio = args.random_join_ratio
        self.num_join_clients = int(self.num_clients * self.join_ratio)
        self.current_num_join_clients = self.num_join_clients
        self.algorithm = args.algorithm
        self.goal = args.goal
        self.time_threshold = args.time_threshold
        self.top_cnt = 100
        self.auto_break = args.auto_break

        self.data_dir = args.data_dir
        self.model_name = args.model_name
        self.losses_by_clients = defaultdict(list)
        self.test_way = args.test_way

        self.clients = []
        self.selected_clients = []
        self.train_slow_clients = []
        self.send_slow_clients = []

        self.uploaded_weights = []
        self.uploaded_models = []

        self.rs_test_acc = []
        self.rs_train_loss = []
        self.rs_proto_loss_body = []
        self.rs_proto_loss_per = []

        self.times = times
        self.eval_gap = args.eval_gap
        self.client_drop_rate = args.client_drop_rate
        self.train_slow_rate = args.train_slow_rate
        self.send_slow_rate = args.send_slow_rate

        self.acc_by_clients = defaultdict(list)

    def set_clients(self, clientObj):
        for i, train_slow, send_slow in zip(range(self.num_clients), self.train_slow_clients, self.send_slow_clients):
            # Only the sample counts are needed here; corruptions do not change them.
            train_data = read_client_data(self.dataset, i, self.data_dir, is_train=True)
            test_data = read_client_data(self.dataset, i, self.data_dir, is_train=False)
            client = clientObj(self.args,
                               id=i,
                               train_samples=len(train_data),
                               test_samples=len(test_data),
                               train_slow=train_slow,
                               send_slow=send_slow)
            self.clients.append(client)

    def select_slow_clients(self, slow_rate):
        slow_clients = [False for i in range(self.num_clients)]
        idx = [i for i in range(self.num_clients)]
        idx_ = np.random.choice(idx, int(slow_rate * self.num_clients))
        for i in idx_:
            slow_clients[i] = True

        return slow_clients

    def set_slow_clients(self):
        self.train_slow_clients = self.select_slow_clients(self.train_slow_rate)
        self.send_slow_clients = self.select_slow_clients(self.send_slow_rate)

    def select_clients(self):
        if self.random_join_ratio:
            self.current_num_join_clients = np.random.choice(range(self.num_join_clients, self.num_clients + 1), 1, replace=False)[0]
        else:
            self.current_num_join_clients = self.num_join_clients
        selected_clients = list(np.random.choice(self.clients, self.current_num_join_clients, replace=False))

        return selected_clients

    def aggregate_parameters(self):
        assert (len(self.uploaded_models) > 0)

        self.global_model = copy.deepcopy(self.uploaded_models[0])
        for param in self.global_model.parameters():
            param.data.zero_()

        for w, client_model in zip(self.uploaded_weights, self.uploaded_models):
            self.add_parameters(w, client_model)

    def add_parameters(self, w, client_model):
        for server_param, client_param in zip(self.global_model.parameters(), client_model.parameters()):
            server_param.data += client_param.data.clone() * w

    def test_metrics(self):
        """Number of test samples and correct predictions of every client."""
        num_samples, correct = [], []
        for c in self.clients:
            ct, ns = c.test_metrics()
            correct.append(ct)
            num_samples.append(ns)
            self.acc_by_clients[c.id].append(ct / ns)
        return num_samples, correct

    @staticmethod
    def check_done(acc_ls, top_cnt):
        """True when the best accuracy is more than top_cnt evaluations old."""
        return len(acc_ls) - int(np.argmax(acc_ls)) > top_cnt
