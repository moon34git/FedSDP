#!/usr/bin/env python
import argparse
import copy
import logging
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn

from model.resnetsdp import BaseHeadSplitProto, resnet18fc2
from server.serversdp import FedSDP

logger = logging.getLogger()
logger.setLevel(logging.ERROR)

warnings.simplefilter("ignore")
torch.manual_seed(0)

GRAYSCALE_DATASETS = ("mnist", "fmnist")


def str2bool(v):
    return str(v).lower() in ("1", "true", "yes", "y")


def run(args):
    time_list = []
    model_str = args.model

    for i in range(args.prev, args.times):
        print(f"\n============= Running time: {i}th =============")
        print("Creating server and clients ...")
        start = time.time()

        if model_str == "resnetfc2":
            channels = 1 if os.path.basename(args.dataset.rstrip('/')) in GRAYSCALE_DATASETS else 3
            args.model = resnet18fc2(channels=channels, num_classes=args.num_classes,
                                     has_bn=True, bn_block_num=4).to(args.device)
        else:
            raise NotImplementedError

        # Body: ResNet-18 up to the last pooling layer; bridge: fc1 (d x d); head: fc2.
        args.model_name = model_str
        args.per = copy.deepcopy(args.model.fc1)
        args.head = copy.deepcopy(args.model.fc2)
        args.model.fc1 = nn.Identity()
        args.model.fc2 = nn.Identity()
        args.model = BaseHeadSplitProto(args.model, args.per, args.head)
        print(args.model)

        server = FedSDP(args, i)
        server.train(i)

        time_list.append(time.time() - start)

    print(f"\nAverage time cost: {round(np.average(time_list), 2)}s.")
    print("All done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # experiment
    parser.add_argument('-go', "--goal", type=str, default="test",
                        help="Name of the experiment (used in the result file names)")
    parser.add_argument('-dev', "--device", type=str, default="cuda", choices=["cpu", "cuda"])
    parser.add_argument('-did', "--device_id", type=str, default="0")
    parser.add_argument('-data', "--dataset", type=str, default="cifar10")
    parser.add_argument('-dir', '--data_dir', type=str, required=True,
                        help="Generated dataset directory containing train/ and test/")
    parser.add_argument('-cm', '--corruption_mapping', type=str, default=None,
                        help="CIFAR-10-SC: JSON mapping client id -> [corruption type, severity]")
    parser.add_argument('-nb', "--num_classes", type=int, default=10)
    parser.add_argument('-m', "--model", type=str, default="resnetfc2")
    parser.add_argument('-algo', "--algorithm", type=str, default="FedSDP")
    parser.add_argument('-pv', "--prev", type=int, default=0, help="Index of the first run")
    parser.add_argument('-t', "--times", type=int, default=1, help="Index after the last run")
    parser.add_argument('-tw', "--test_way", type=str, default='ind', choices=['ind', 'agg'],
                        help="ind: average of per-client accuracies; agg: pooled accuracy")
    parser.add_argument('-eg', "--eval_gap", type=int, default=1, help="Rounds between evaluations")
    parser.add_argument('-ab', "--auto_break", type=str2bool, default=False)
    # federated setting
    parser.add_argument('-gr', "--global_rounds", type=int, default=100)
    parser.add_argument('-nc', "--num_clients", type=int, default=20)
    parser.add_argument('-jr', "--join_ratio", type=float, default=1.0, help="Participation ratio per round")
    parser.add_argument('-rjr', "--random_join_ratio", type=str2bool, default=False)
    parser.add_argument('-cdr', "--client_drop_rate", type=float, default=0.0)
    parser.add_argument('-tsr', "--train_slow_rate", type=float, default=0.0)
    parser.add_argument('-ssr', "--send_slow_rate", type=float, default=0.0)
    parser.add_argument('-tth', "--time_threshold", type=float, default=10000)
    # local training
    parser.add_argument('-lbs', "--batch_size", type=int, default=8)
    parser.add_argument('-lr', "--local_learning_rate", type=float, default=0.01)
    parser.add_argument('-ld', "--learning_rate_decay", type=str2bool, default=False)
    parser.add_argument('-ldg', "--learning_rate_decay_gamma", type=float, default=0.99)
    parser.add_argument('-ls1', "--local_epoch1", type=int, default=1, help="Stage 1 (head) epochs")
    parser.add_argument('-ls2', "--local_epoch2", type=int, default=1, help="Stage 2 (bridge) epochs")
    parser.add_argument('-ls3', "--local_epoch3", type=int, default=1, help="Stage 3 (body) epochs")
    parser.add_argument('-mo1', "--momentum1", type=float, default=0.5, help="Momentum of the body optimizer")
    parser.add_argument('-mo2', "--momentum2", type=float, default=0.5, help="Momentum of the bridge optimizer")
    parser.add_argument('-mo3', "--momentum3", type=float, default=0.5, help="Momentum of the head optimizer")
    # FedSDP
    parser.add_argument('-lda', "--lamda", type=float, default=0.3, help="lambda of GL-Sim Weight (Eq. 6)")
    parser.add_argument('-pn', "--pstop_n", type=int, default=2, help="n of the P-Stop Indicator")

    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.device_id

    if args.device == "cuda" and not torch.cuda.is_available():
        print("\ncuda is not avaiable.\n")
        args.device = "cpu"

    run(args)
