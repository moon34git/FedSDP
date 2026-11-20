"""Generate a label-skew dataset (Section 6.1.2). Run from this directory, e.g.

    python generate_main.py -d cifar10 -dir cifar10/dir01 -nclasses 10 -nclients 20 -niid niid -bal unbalance -par dir -a 0.1 -n 30
"""

import argparse

import numpy as np

from generators.generators import generate_dataset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', "--dataset", type=str, default="cifar10",
                        choices=['mnist', 'fmnist', 'cifar10', 'cifar100', 'cinic10', 'cinic10-imagenet', 'tinyimagenet', 'stl10'])
    parser.add_argument('-nclasses', "--num_classes", type=int, default=10)
    parser.add_argument('-dir', '--dir_path', type=str, required=True, help="Output directory, e.g. cifar10/dir01")
    parser.add_argument('-niid', '--data_dist', type=str, default='niid', choices=['iid', 'niid'])
    parser.add_argument('-bal', "--balance", type=str, default='unbalance', choices=['balance', 'unbalance'])
    parser.add_argument('-par', "--partition", type=str, default='dir', choices=['pat', 'dir'],
                        help="pat: pathological (class_per_client classes per client); dir: Dirichlet(alpha)")
    parser.add_argument('-nclients', "--num_clients", type=int, default=20)
    parser.add_argument('-cpc', "--class_per_client", type=int, default=2)
    parser.add_argument('-tr', "--train_ratio", type=float, default=0.75)
    parser.add_argument('-a', "--alpha", type=float, default=0.1)
    parser.add_argument('-bs', "--batch_size", type=int, default=8, help="Recorded in config.json only")
    parser.add_argument('-ls', "--least_samples", type=int, default=1)
    parser.add_argument('-n', "--samples_per_class", type=int, default=30,
                        help="n in |D| = N x |K| x n (Section 6.1.1): samples per class per client on average")
    parser.add_argument('-seed', "--seed", type=int, default=0, help="Random seed of the partition")
    args = parser.parse_args()
    np.random.seed(args.seed)

    generate_dataset(args.dataset, args.dir_path, args.num_clients, args.num_classes, args.data_dist == 'niid',
                     args.balance == 'balance', args.partition, args.class_per_client, args.train_ratio,
                     args.alpha, args.batch_size, args.least_samples, args.samples_per_class, seed=args.seed)
