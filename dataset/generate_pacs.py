"""Generate PACS with domain-based feature skew (Section 6.1.2).

Expected raw data layout (PACS from Li et al., 2017):
    <raw_dir>/images/<domain>/<class>/<file>
    <raw_dir>/labels/{photo,art_painting,cartoon,sketch}.txt   (lines: "<relative image path> <label 1-7>")

Examples (run from this directory):
    # pathological: 4 clients per domain, disjoint label subsets within each domain
    python generate_pacs.py -dir pacs/pat -nclients 16 -par pat -n 40
    # practical: 5 clients per domain, Dir(0.1) label proportions within each domain
    python generate_pacs.py -dir pacs/dir01 -nclients 20 -par dir -a 0.1 -n 40
    # partial participation: 10 clients per domain, all but 50 images of each domain
    python generate_pacs.py -dir pacs/dir01_40 -nclients 40 -par dir -a 0.1 --use_all
"""

import argparse

import numpy as np

from generators.pacs_generator import generate_pacs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-dir', '--dir_path', type=str, required=True, help="Output directory")
    parser.add_argument('-raw', '--raw_dir', type=str, default='pacs/rawdata', help="PACS raw data directory")
    parser.add_argument('-nclasses', "--num_classes", type=int, default=7)
    parser.add_argument('-nclients', "--num_clients", type=int, default=20, help="Multiple of 4 (clients per domain)")
    parser.add_argument('-bal', "--balance", type=str, default='unbalance', choices=['balance', 'unbalance'])
    parser.add_argument('-par', "--partition", type=str, default='dir', choices=['pat', 'dir'])
    parser.add_argument('-cpc', "--class_per_client", type=int, default=2)
    parser.add_argument('-tr', "--train_ratio", type=float, default=0.75)
    parser.add_argument('-a', "--alpha", type=float, default=0.1)
    parser.add_argument('-bs', "--batch_size", type=int, default=8,
                        help="Training batch size; partitions with a client below it are drawn again")
    parser.add_argument('-ls', "--least_samples", type=int, default=2)
    parser.add_argument('-n', "--samples_per_class", type=int, default=40,
                        help="n in |D| = N x |K| x n (Section 6.1.1): samples per class per client on average")
    parser.add_argument('--use_all', action='store_true',
                        help="Use all but 50 images of each domain instead of N x |K| x n (40-client experiments)")
    parser.add_argument('-seed', "--seed", type=int, default=0, help="Random seed of the partition")
    args = parser.parse_args()
    np.random.seed(args.seed)

    generate_pacs(args.dir_path, args.num_clients, args.num_classes, args.balance == 'balance', args.partition,
                  args.class_per_client, args.train_ratio, args.alpha, args.batch_size, args.least_samples,
                  raw_dir=args.raw_dir, samples_per_class=args.samples_per_class, seed=args.seed,
                  use_all=args.use_all)
