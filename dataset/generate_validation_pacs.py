"""Build the PACS validation splits used for selecting lambda (Section 6.1.4).

Same rule as generate_validation.py: each client's validation set has the same per-class counts
as its test set and is drawn from samples of the client's own domain that no client uses (train or
test); when fewer such samples remain, all of them are used. For a class with no unused samples
left, the validation samples of that class are held out from the client's training data instead,
and the reduced training set is saved for the lambda search.

PACS clients are sampled at random (generate_pacs.py), so the unused samples are identified by
matching the preprocessed images of the raw data against the generated client files.

Run from the same directory as generate_pacs.py, after the dataset has been generated:

    python generate_validation_pacs.py -dir pacs/dir01

Output: <dir>_val/train/{id}.npz and <dir>_val/test/{id}.npz (pass it as --data_dir during the lambda search).
"""

import argparse
import hashlib
import os

import numpy as np

from generators.pacs_generator import PACS_DOMAINS, load_pacs_domain


def _key(x):
    return hashlib.md5(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()


def generate_validation_pacs(dir_path, val_dir, raw_dir, num_classes, seed=0):
    rng = np.random.default_rng(seed)
    clients = sorted(int(f[:-4]) for f in os.listdir(os.path.join(dir_path, "test")) if f.endswith('.npz'))
    per_domain = len(clients) // len(PACS_DOMAINS)

    def load(split, cid):
        with open(os.path.join(dir_path, split, f"{cid}.npz"), 'rb') as f:
            return np.load(f, allow_pickle=True)['data'].tolist()

    def save(split, cid, x, y):
        os.makedirs(os.path.join(val_dir, split), exist_ok=True)
        with open(os.path.join(val_dir, split, f"{cid}.npz"), 'wb') as f:
            np.savez_compressed(f, data={'x': x, 'y': y})

    # Samples already used by some client (train or test).
    used = set()
    for cid in clients:
        for split in ('train', 'test'):
            for x in load(split, cid)['x']:
                used.add(_key(x))

    # Unused samples per (domain, class).
    pool = {}
    for domain in PACS_DOMAINS:
        images, labels = load_pacs_domain(raw_dir, domain)
        for c in range(num_classes):
            cand = [images[i] for i in range(len(labels)) if labels[i] == c and _key(images[i]) not in used]
            pool[(domain, c)] = [cand[k] for k in rng.permutation(len(cand))]
        print(f"{domain}: unused samples per class {[len(pool[(domain, c)]) for c in range(num_classes)]}")

    for cid in clients:
        domain = PACS_DOMAINS[cid // per_domain]
        tr, te = load('train', cid), load('test', cid)
        keep = np.ones(len(tr['y']), dtype=bool)
        xs, ys, n_unused, n_held = [], [], 0, 0
        for c in np.unique(te['y']):
            need = int(np.sum(te['y'] == c))
            key = (domain, int(c))
            take, pool[key] = pool[key][:need], pool[key][need:]
            if take:
                xs.extend(take)
                n_unused += len(take)
            else:
                # No unused sample of this class left: hold out from the client's training data.
                idx = rng.permutation(np.where(tr['y'] == c)[0])[:min(need, int(np.sum(tr['y'] == c)) - 1)]
                keep[idx] = False
                xs.extend(tr['x'][idx])
                n_held += len(idx)
                take = idx
            ys.extend([int(c)] * len(take))
        x = np.stack(xs).astype(np.float32) if xs else np.zeros((0,) + te['x'].shape[1:], dtype=np.float32)
        save('train', cid, tr['x'][keep], tr['y'][keep])
        save('test', cid, x, np.array(ys, dtype=np.int64))
        print(f"Client {cid} ({domain})\t test {len(te['y'])}\t validation {len(ys)} "
              f"(unused {n_unused}, held out from train {n_held})\t train {int(keep.sum())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('-dir', '--dir_path', type=str, required=True, help="Generated PACS dataset (with train/ and test/)")
    parser.add_argument('-raw', '--raw_dir', type=str, default='pacs/rawdata', help="Same raw data as used in generate_pacs.py")
    parser.add_argument('-nclasses', "--num_classes", type=int, default=7)
    parser.add_argument('-vdir', "--val_dir", type=str, default=None, help="Output directory (default: <dir_path>_val)")
    parser.add_argument('-seed', "--seed", type=int, default=0)
    args = parser.parse_args()
    if args.val_dir is None:
        args.val_dir = args.dir_path.rstrip('/') + '_val'
    generate_validation_pacs(args.dir_path, args.val_dir, args.raw_dir, args.num_classes, args.seed)

