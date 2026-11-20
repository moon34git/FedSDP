# Adapted from PFLlib (https://github.com/TsingZ0/PFLlib),
# Copyright (C) 2021 Jianqing Zhang, licensed under the Apache License 2.0.

"""PACS with domain-based feature skew (Section 6.1.2).

Clients are allocated to the four domains in the order photo, art_painting, cartoon, sketch
(num_clients / 4 clients per domain, consecutive ids), and label skew is imposed within each
domain: 'pat' assigns disjoint label subsets, 'dir' draws label proportions from Dir(alpha).

Each domain is first downsampled to n_clients * num_classes * samples_per_class images
(|D| = N x |K| x n); with use_all, all but SPARE_PER_DOMAIN images of every domain are used
instead (40-client experiments, where a domain has fewer images than requested).
"""

import os

import numpy as np
import torchvision.transforms as transforms
from PIL import Image

from utils.dataset_utils import check, save_file, split_data_proportion

PACS_DOMAINS = ['photo', 'art_painting', 'cartoon', 'sketch']
SPARE_PER_DOMAIN = 50

PACS_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])


def make_fixed_pat_class_allocation(domain_client_dict, num_classes=10):
    """Assign disjoint class subsets of equal size to the clients of each domain; the remaining
    classes are added one by one from the last client backwards
    (e.g., 7 classes, 4 clients -> [0], [1, 6], [2, 5], [3, 4])."""
    domain_class_map = {}

    for domain, n_clients in domain_client_dict.items():
        class_lists = []
        class_list = list(range(num_classes))
        base = num_classes // n_clients
        remainder = num_classes % n_clients

        start = 0
        for i in range(n_clients):
            end = start + base
            class_lists.append(class_list[start:end])
            start = end

        for i in range(remainder):
            class_lists[-(i + 1)].append(class_list[start])
            start += 1

        domain_class_map[domain] = class_lists

    return domain_class_map


def pacs_dir_split(least_samples, num_clients, dataset_label, alpha, num_classes):
    """Dirichlet label skew within one domain. Every class is split among the clients by Dir(alpha);
    a class that a client holds only once receives one more sample of that class from the domain pool
    (so that it appears in both the client's train and test sets)."""
    min_size = 0
    try_cnt = 1
    while min_size < least_samples:
        if try_cnt > 1:
            print(f'Client data size does not meet the minimum requirement {least_samples}. Try allocating again for the {try_cnt}-th time.')

        idx_batch = [[] for _ in range(num_clients)]
        for k in range(num_classes):
            idx_k = np.where(dataset_label == k)[0]
            np.random.shuffle(idx_k)
            proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
            proportions = proportions / proportions.sum()
            splits = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
            for client_id, client_split in enumerate(np.split(idx_k, splits)):
                idx_batch[client_id].extend(client_split)

        for client_id in range(num_clients):
            labels_in_client = dataset_label[idx_batch[client_id]]
            class_counts = {cls: np.sum(labels_in_client == cls) for cls in range(num_classes)}
            for cls in range(num_classes):
                if class_counts[cls] == 1:
                    cls_candidates = np.where(dataset_label == cls)[0]
                    remaining = list(set(cls_candidates) - set(idx_batch[client_id]))
                    if remaining:
                        idx_batch[client_id].append(remaining[0])

        min_size = min(len(batch) for batch in idx_batch)
        try_cnt += 1

    return {j: np.array(idx_batch[j], dtype=int) for j in range(num_clients)}


def train_size(labels, train_ratio):
    """Number of training samples after split_data_proportion (classes with one sample are dropped)."""
    _, counts = np.unique(labels, return_counts=True)
    return int(sum(int(c * train_ratio) for c in counts if c >= 2))


def separate_data_multidomain(domain_dataset_image, domain_dataset_label, domain_client_dict, num_classes,
                              partition='pat', alpha=0.5, least_samples=2, balance=False, samples_per_class=40,
                              use_all=False, train_ratio=0.75, min_train=1):
    """Partition each domain among its clients.
      pat: each client takes num_classes * samples_per_class // len(class_list) samples of each of its
           classes from the downsampled domain.
      dir: the downsampled domain is split by pacs_dir_split.
    The training loader drops the last incomplete batch, so the sampling and partition of a domain are
    drawn again while one of its clients would have fewer than min_train (the batch size) training samples.
    Domains are partitioned independently, so this equals drawing the whole partition again."""
    total_clients = sum(domain_client_dict.values())
    X = [[] for _ in range(total_clients)]
    y = [[] for _ in range(total_clients)]
    statistic = [[] for _ in range(total_clients)]
    attempts = {}

    client_id_offset = 0
    global_id_to_domain = {}
    domain_class_map = make_fixed_pat_class_allocation(domain_client_dict, num_classes)
    avg_num_sample = num_classes * samples_per_class

    for domain in domain_dataset_image.keys():
        images = domain_dataset_image[domain]
        labels = domain_dataset_label[domain].flatten()
        n_clients = domain_client_dict[domain]

        if use_all:
            total_samples = len(labels) - SPARE_PER_DOMAIN
        else:
            total_samples = avg_num_sample * n_clients
            if len(labels) < total_samples:
                raise ValueError(f"Domain {domain} has {len(labels)} images, fewer than the {total_samples} requested; "
                                 f"use --use_all.")

        attempts[domain] = 0
        while True:
            attempts[domain] += 1
            sampled_indices = np.random.choice(len(labels), total_samples, replace=False)
            sampled_labels = labels[sampled_indices]

            dataidx_map = {}
            if balance:
                all_indices = np.arange(total_samples)
                np.random.shuffle(all_indices)
                for local_id, local_idxs in enumerate(np.array_split(all_indices, n_clients)):
                    dataidx_map[local_id] = local_idxs

            elif partition == 'pat':
                idx_for_each_class = {i: np.where(sampled_labels == i)[0] for i in range(num_classes)}
                for local_id, class_list in enumerate(domain_class_map[domain]):
                    per_class_quota = avg_num_sample // len(class_list)
                    allocated_indices = []
                    for cls in class_list:
                        cls_indices = idx_for_each_class[cls]
                        np.random.shuffle(cls_indices)
                        allocated_indices.extend(cls_indices[:per_class_quota])
                    dataidx_map[local_id] = np.array(allocated_indices, dtype=int)

            elif partition == 'dir':
                dataidx_map = pacs_dir_split(least_samples, n_clients, sampled_labels, alpha, num_classes)

            else:
                raise NotImplementedError("partition must be 'pat' or 'dir'")

            sizes = [train_size(sampled_labels[dataidx_map[j]], train_ratio) for j in range(n_clients)]
            if min(sizes) >= min_train:
                break
            print(f"Domain {domain}: a client would have {min(sizes)} training samples (< {min_train}); drawing again.")
        print(f"Domain {domain}: {total_samples} of {len(labels)} images (attempt {attempts[domain]})")

        for local_id in range(n_clients):
            global_id = client_id_offset + local_id
            global_id_to_domain[global_id] = domain
            local_idxs = sampled_indices[dataidx_map[local_id]]
            X[global_id] = images[local_idxs]
            y[global_id] = labels[local_idxs]
            for i in np.unique(y[global_id]):
                statistic[global_id].append((int(i), int(np.sum(y[global_id] == i))))

        client_id_offset += n_clients

    for i in range(total_clients):
        print(f"Client {i} ({global_id_to_domain[i]})\t Size: {len(X[i])} \t Labels: {np.unique(y[i])}")
        print(f"\t\t Class counts: {statistic[i]}")

    return X, y, statistic, attempts


def load_pacs_domain(raw_dir, domain):
    """Images of one domain in the order of its label file, with labels starting at 0."""
    with open(os.path.join(raw_dir, 'labels', f"{domain}.txt"), 'r') as f:
        lines = [line.strip().split() for line in f.readlines()]

    image_list, label_list = [], []
    for rel_path, label in lines:
        img = Image.open(os.path.join(raw_dir, 'images', rel_path)).convert('RGB')
        image_list.append(PACS_TRANSFORM(img).numpy())
        label_list.append(int(label) - 1)
    return image_list, label_list


def generate_pacs(dir_path, num_clients, num_classes, balance, partition, class_per_client, train_ratio,
                  alpha, batch_size, least_samples, raw_dir='pacs/rawdata', samples_per_class=40, seed=None,
                  use_all=False):
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    config_path = os.path.join(dir_path, "config.json")
    train_path = os.path.join(dir_path, "train/")
    test_path = os.path.join(dir_path, "test/")
    if check(config_path, train_path, test_path):
        return

    assert num_clients % len(PACS_DOMAINS) == 0, "num_clients must be a multiple of 4 (clients per domain)"
    domain_client_dict = {d: num_clients // len(PACS_DOMAINS) for d in PACS_DOMAINS}

    domain_dataset_image = {}
    domain_dataset_label = {}

    for domain in domain_client_dict.keys():
        image_list, label_list = load_pacs_domain(raw_dir, domain)

        total = len(label_list)
        indices = np.random.choice(total, total, replace=False)

        domain_dataset_image[domain] = np.array([image_list[i] for i in indices])
        domain_dataset_label[domain] = np.array([label_list[i] for i in indices])

    X, y, statistic, attempts = separate_data_multidomain(
        domain_dataset_image,
        domain_dataset_label,
        domain_client_dict=domain_client_dict,
        num_classes=num_classes,
        partition=partition,
        alpha=alpha,
        least_samples=least_samples,
        balance=balance,
        samples_per_class=samples_per_class,
        use_all=use_all,
        train_ratio=train_ratio,
        min_train=batch_size
    )

    train_data, test_data = split_data_proportion(X, y, train_ratio)

    save_file(config_path, train_path, test_path, train_data, test_data, num_clients, num_classes,
              statistic, alpha, batch_size, class_per_client, train_ratio, least_samples,
              {'samples_per_class': samples_per_class, 'use_all': use_all, 'seed': seed,
               'partition_attempts': attempts}, '', balance, partition)

    with open(os.path.join(dir_path, "domain.txt"), 'w') as f:
        k = num_clients // len(PACS_DOMAINS)
        for j, d in enumerate(PACS_DOMAINS):
            f.write(f"{j * k}~{(j + 1) * k - 1} : {d.replace('_', ' ')}\n")
