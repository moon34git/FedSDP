# Adapted from PFLlib (https://github.com/TsingZ0/PFLlib),
# Copyright (C) 2021 Jianqing Zhang, licensed under the Apache License 2.0.

import os

import numpy as np
import ujson


def partition_size(N, num_clients, num_classes):
    """Number of samples partitioned by Dir(alpha): the largest multiple of num_clients * num_classes
    (|D| = N x |K| x n in Section 6.1.1) that leaves at least num_clients extra samples per class."""
    unit = num_clients * num_classes
    minimum = (N // unit) * unit
    if (N - minimum) // num_classes < num_clients:
        minimum -= unit
    assert minimum > 0, f"{N} samples are too few for {num_clients} clients and {num_classes} classes"
    return minimum


def dir_split(least_samples, num_clients, dataset_label, alpha, dataidx_map, K, N, min_size, num_classes, spare=True):
    """Dirichlet label skew over partition_size(N, ...) samples. The remaining (N - minimum) / num_classes
    samples of each class are held back as `extra_samples`; they give a second sample to classes that a
    client would otherwise hold only once (so that the class appears in both its train and test sets).
    Without `spare` (a dataset with fewer samples than requested, e.g., CIFAR-100), all N samples are
    partitioned and no spare samples are held back."""
    minimum = partition_size(N, num_clients, num_classes) if spare else N
    rest = (N - minimum) / num_classes
    print(f"Partitioning {minimum} of {N} samples ({minimum // num_clients} per client on average)")

    try_cnt = 1
    while min_size < least_samples:
        if try_cnt > 1:
            print(f'Client data size does not meet the minimum requirement {least_samples}. Try allocating again for the {try_cnt}-th time.')

        idx_batch = [[] for _ in range(num_clients)]
        extra_samples = [[] for _ in range(num_classes)]
        for k in range(K):
            idx_k = np.where(dataset_label == k)[0]
            np.random.shuffle(idx_k)

            extra_samples[k] = list(idx_k[:int(rest)])
            idx_k = idx_k[int(rest):]

            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            proportions = np.array([p * (len(idx_j) < minimum / num_clients) for p, idx_j in zip(proportions, idx_batch)])
            proportions = proportions / proportions.sum()
            proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
            min_size = min([len(idx_j) for idx_j in idx_batch])
        try_cnt += 1

    for j in range(num_clients):
        dataidx_map[j] = idx_batch[j]

    return dataidx_map, extra_samples


def check(config_path, train_path, test_path):
    """True if the dataset already exists; otherwise create the output directories."""
    if os.path.exists(config_path):
        print("\nDataset already generated.\n")
        return True

    os.makedirs(os.path.dirname(train_path), exist_ok=True)
    os.makedirs(os.path.dirname(test_path), exist_ok=True)
    return False


def separate_data(data, num_clients, num_classes, alpha, least_samples, niid=False, balance=False, partition=None, class_per_client=None,
                  spare=True):
    X = [[] for _ in range(num_clients)]
    y = [[] for _ in range(num_clients)]
    statistic = [[] for _ in range(num_clients)]

    dataset_content, dataset_label = data

    dataidx_map = {}

    if not niid:
        partition = 'pat'
        class_per_client = num_classes

    if partition == 'pat':
        # Pathological: classes are dealt to clients in order; each class goes to the first
        # ceil(num_clients / num_classes * class_per_client) clients that still need classes.
        idxs = np.array(range(len(dataset_label)))
        idx_for_each_class = [idxs[dataset_label == i] for i in range(num_classes)]

        class_num_per_client = [class_per_client for _ in range(num_clients)]
        for i in range(num_classes):
            selected_clients = [client for client in range(num_clients) if class_num_per_client[client] > 0]
            selected_clients = selected_clients[:int(np.ceil((num_clients / num_classes) * class_per_client))]
            print(f"Class {i} is assigned to clients: {selected_clients}")

            num_all_samples = len(idx_for_each_class[i])
            num_selected_clients = len(selected_clients)
            num_per = num_all_samples / num_selected_clients
            if balance:
                num_samples = [int(num_per) for _ in range(num_selected_clients - 1)]
            else:
                num_samples = np.random.randint(max(num_per / num_classes, least_samples / num_classes), num_per,
                                                num_selected_clients - 1).tolist()
            # The last selected client receives the remaining samples of the class.
            num_samples.append(num_all_samples - sum(num_samples))

            idx = 0
            for client, num_sample in zip(selected_clients, num_samples):
                if client not in dataidx_map.keys():
                    dataidx_map[client] = idx_for_each_class[i][idx:idx + num_sample]
                else:
                    dataidx_map[client] = np.append(dataidx_map[client], idx_for_each_class[i][idx:idx + num_sample], axis=0)
                idx += num_sample
                class_num_per_client[client] -= 1

    elif partition == "dir":
        # https://github.com/IBM/probabilistic-federated-neural-matching/blob/master/experiment.py
        dataidx_map, extra_samples = dir_split(least_samples, num_clients, dataset_label, alpha, dataidx_map,
                                               num_classes, len(dataset_label), 0, num_classes, spare)

    else:
        raise NotImplementedError('In non-IID condition, Partition must be "pat" or "dir".')

    for client in range(num_clients):
        idxs = dataidx_map[client]
        X[client] = dataset_content[idxs]
        y[client] = dataset_label[idxs]
        if partition == "dir" and spare:
            # Give a second sample to classes the client holds only once (without spare samples, such
            # classes are dropped by split_data_proportion).
            unique_values = [item for item in set(y[client]) if list(y[client]).count(item) == 1]
            for value in unique_values:
                addindex = extra_samples[value][client]
                X[client] = np.append(X[client], dataset_content[addindex][None], axis=0)
                y[client] = np.append(y[client], dataset_label[addindex].reshape(1), axis=0)

        for i in np.unique(y[client]):
            statistic[client].append((int(i), int(sum(y[client] == i))))

    del data

    for client in range(num_clients):
        print(f"Client {client}\t Size of data: {len(X[client])}\t Labels: ", np.unique(y[client]))
        print(f"\t\t Samples of labels: ", [i for i in statistic[client]])
        print("-" * 50)

    return X, y, statistic


def split_data_proportion(X, y, train_ratio):
    """Split each client's samples per class: the first train_ratio of each class to train, the
    rest to test (classes with a single sample are dropped); then shuffle each split."""
    train_data, test_data = [], []
    num_samples = {'train': [], 'test': []}

    for i in range(len(y)):
        xtrain, ytrain, xtest, ytest = [], [], [], []
        out = []
        for cls in np.unique(y[i]):
            idx = np.where(y[i] == cls)[0]
            if len(idx) < 2:
                out.append(cls)
                continue
            X_cls, y_cls = X[i][idx], y[i][idx]
            n_train = int(len(X_cls) * train_ratio)
            xtrain.append(X_cls[:n_train])
            ytrain.append(y_cls[:n_train])
            xtest.append(X_cls[n_train:])
            ytest.append(y_cls[n_train:])

        xtrain, ytrain = np.concatenate(xtrain, axis=0), np.concatenate(ytrain, axis=0)
        xtest, ytest = np.concatenate(xtest, axis=0), np.concatenate(ytest, axis=0)

        train_indices = np.arange(len(xtrain))
        test_indices = np.arange(len(xtest))
        np.random.shuffle(train_indices)
        np.random.shuffle(test_indices)
        xtrain, ytrain = xtrain[train_indices], ytrain[train_indices]
        xtest, ytest = xtest[test_indices], ytest[test_indices]

        print(f"Client {i}\t Size of training data: {len(xtrain)}\t Training Labels: ", np.unique(ytrain))
        print(f"Client {i}\t Size of test data: {len(xtest)}\t Test Labels: ", np.unique(ytest))
        print(f'Client {i}\t Labels with less than 2 samples: {out}')
        print('-' * 50)

        train_data.append({'x': xtrain, 'y': ytrain})
        num_samples['train'].append(len(ytrain))
        test_data.append({'x': xtest, 'y': ytest})
        num_samples['test'].append(len(ytest))

    print("Total number of samples:", sum(num_samples['train'] + num_samples['test']))
    print("The number of train samples:", num_samples['train'])
    print("The number of test samples:", num_samples['test'])
    print()

    return train_data, test_data


def save_file(config_path, train_path, test_path, train_data, test_data, num_clients, num_classes, statistic, alpha, batch_size, class_per_client,
              train_ratio, least_samples, sampling=None, niid=False, balance=True, partition=None):
    config = {
        'num_clients': num_clients,
        'num_classes': num_classes,
        'non_iid': niid,
        'balance': balance,
        'partition': partition,
        'Size of samples for labels in clients': statistic,
        'alpha': alpha,
        'batch_size': batch_size,
        'class_per_client': class_per_client,
        'train_ratio': train_ratio,
        'least_samples': least_samples,
    }
    config.update(sampling or {})

    print("Saving to disk.\n")
    for idx, train_dict in enumerate(train_data):
        with open(train_path + str(idx) + '.npz', 'wb') as f:
            np.savez_compressed(f, data=train_dict)
    for idx, test_dict in enumerate(test_data):
        with open(test_path + str(idx) + '.npz', 'wb') as f:
            np.savez_compressed(f, data=test_dict)
    with open(config_path, 'w') as f:
        ujson.dump(config, f)

    print("Finish generating dataset.\n")
