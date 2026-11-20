# Adapted from PFLlib (https://github.com/TsingZ0/PFLlib),
# Copyright (C) 2021 Jianqing Zhang, licensed under the Apache License 2.0.

"""FedSDP server: only the body is exchanged and aggregated (Eq. 13)."""

import os
import pickle
import random
import time
from collections import defaultdict

import h5py
import numpy as np

from client.clientsdp import clientSDP
from .serverbase import Server


class FedSDP(Server):
    def __init__(self, args, times):
        super().__init__(args, times)

        self.set_slow_clients()
        self.set_clients(clientSDP)

        print(f"\nJoin ratio / total clients: {self.join_ratio} / {self.num_clients}")
        print("Finished creating server and clients.")

        self.budget = []
        self.losses_b_by_clients = defaultdict(list)
        self.losses_p_by_clients = defaultdict(list)

    def train(self, j):
        for i in range(self.global_rounds + 1):
            s_t = time.time()
            self.selected_clients = self.select_clients()
            self.send_models()

            if i % self.eval_gap == 0:
                print(f"\n-------------Round number: {i}-------------")
                print("\nEvaluate personalized models")
                self.evaluate()

            for client in self.selected_clients:
                client.train(j)

            self.receive_models()
            self.aggregate_parameters()

            self.budget.append(time.time() - s_t)
            print('-' * 25, 'time cost', '-' * 25, self.budget[-1])

            if self.auto_break and self.check_done(self.rs_test_acc, self.top_cnt):
                break

        print("\nBest accuracy.")
        print(max(self.rs_test_acc))
        print("\nAverage time cost per round.")
        print(sum(self.budget[1:]) / len(self.budget[1:]))

        self.save_results()

    def send_models(self):
        """Send the aggregated body to the clients selected in this round."""
        assert len(self.selected_clients) > 0
        body = self.global_model.base if hasattr(self.global_model, 'base') else self.global_model

        for client in self.selected_clients:
            start_time = time.time()
            client.set_parameters(body)
            client.send_time_cost['num_rounds'] += 1
            client.send_time_cost['total_cost'] += 2 * (time.time() - start_time)

    def receive_models(self):
        """Collect the bodies of the active clients with sample-size weights."""
        assert len(self.selected_clients) > 0
        active_clients = random.sample(
            self.selected_clients, int((1 - self.client_drop_rate) * self.current_num_join_clients))

        self.uploaded_weights = []
        self.uploaded_models = []
        tot_samples = 0
        for client in active_clients:
            client_time_cost = client.train_time_cost['total_cost'] / client.train_time_cost['num_rounds'] + \
                client.send_time_cost['total_cost'] / client.send_time_cost['num_rounds']
            if client_time_cost <= self.time_threshold:
                tot_samples += client.train_samples
                self.uploaded_weights.append(client.train_samples)
                self.uploaded_models.append(client.model.base)
        self.uploaded_weights = [w / tot_samples for w in self.uploaded_weights]

    def evaluate(self):
        """Test accuracy of every client's personalized model, and training losses."""
        num_test, correct = self.test_metrics()
        num_train, losses, losses_body, losses_per = [], [], [], []
        for c in self.clients:
            cl, ns, pl_b, pl_p = c.train_metrics()
            num_train.append(ns)
            losses.append(cl)
            losses_body.append(pl_b)
            losses_per.append(pl_p)
            self.losses_by_clients[c.id].append(cl / ns)
            self.losses_b_by_clients[c.id].append(pl_b / ns)
            self.losses_p_by_clients[c.id].append(pl_p / ns)

        accs = [a / n for a, n in zip(correct, num_test)]
        self.lta = accs

        if self.test_way == "ind":
            test_acc = np.mean(accs)
            train_loss, proto_loss_body, proto_loss_per = (
                np.mean([l / n for l, n in zip(v, num_train)]) for v in (losses, losses_body, losses_per))
        else:
            test_acc = sum(correct) / sum(num_test)
            train_loss, proto_loss_body, proto_loss_per = (sum(v) / sum(num_train) for v in (losses, losses_body, losses_per))

        self.rs_test_acc.append(test_acc)
        self.rs_train_loss.append(train_loss)
        self.rs_proto_loss_body.append(proto_loss_body)
        self.rs_proto_loss_per.append(proto_loss_per)

        print(f"------Metrics: {self.test_way}-------")
        print("Averaged Train Loss: {:.4f}".format(train_loss))
        print("Averaged Train Proto Loss Body: {:.4f}".format(proto_loss_body))
        print("Averaged Train Proto Loss Per: {:.4f}".format(proto_loss_per))
        print("Averaged Test Accuracy: {:.4f}".format(test_acc))
        print("Std Test Accuracy: {:.4f}".format(np.std(accs)))

    def save_results(self):
        if not self.rs_test_acc:
            return
        parent, name = self.data_dir.rstrip('/').split('/')[-2:]
        result_path = os.path.join("results", parent, name, f"{self.algorithm}_{self.model_name}")
        run = f"{self.goal}_{self.times}"

        os.makedirs(os.path.join(result_path, "test"), exist_ok=True)
        file_path = os.path.join(result_path, "test", f"{run}.h5")
        print("File path: " + file_path)
        with h5py.File(file_path, 'w') as hf:
            hf.create_dataset('rs_test_acc', data=self.rs_test_acc)
            hf.create_dataset('rs_train_loss', data=self.rs_train_loss)
            hf.create_dataset('rs_proto_loss_body', data=self.rs_proto_loss_body)
            hf.create_dataset('rs_proto_loss_per', data=self.rs_proto_loss_per)
            hf.create_dataset('last_acc_by_clients', data=self.lta)

        # Per-client logs: training loss (lbc), body-prototype loss (lbbc; 0 once P-Stop has fired),
        # bridge-prototype loss (lpbc), and test accuracy (acc), one entry per evaluation.
        for folder, log in (("lbc", self.losses_by_clients), ("lbbc", self.losses_b_by_clients),
                            ("lpbc", self.losses_p_by_clients), ("acc", self.acc_by_clients)):
            os.makedirs(os.path.join(result_path, folder), exist_ok=True)
            with open(os.path.join(result_path, folder, f"{run}.pkl"), 'wb') as f:
                pickle.dump(log, f)
