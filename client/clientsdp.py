# Adapted from PFLlib (https://github.com/TsingZ0/PFLlib),
# Copyright (C) 2021 Jianqing Zhang, licensed under the Apache License 2.0.

"""FedSDP client (Section 5).

Round t of a client:
  Stage 1  update the head by cross-entropy; compute the global-body prototypes C_bar and the
           bridge prototypes C (Section 5.1).
  Stage 2  update the bridge toward C (Eq. 11); compute the updated bridge prototypes C'.
  GL-Sim   w_k = clip(MSE(C_bar_k, C'_k) / lambda, 0, 1) for each class k (Eq. 6), from t = 1.
  Stage 3  update the body by cross-entropy + I * w_y * MSE(C'_y, body feature) (Eq. 12).
  P-Stop   disable prototype guidance (I = 0) once the running minimum of the in-round body
           displacement has not improved for n consecutive rounds (Section 5.2.2).

Prototypes are dicts {class: mean feature}; classes without samples are absent.
"""

import copy
import time
from collections import defaultdict

import torch
import torch.nn.functional as F

from .clientbase import Client


class clientSDP(Client):
    def __init__(self, args, id, train_samples, test_samples, **kwargs):
        super().__init__(args, id, train_samples, test_samples, **kwargs)

        self.unique_seed = 0
        self.lda = args.lamda
        self.pstop_n = args.pstop_n

        self.protos_bridge = None    # C : bridge prototypes after Stage 1
        self.protos_updated = None   # C': bridge prototypes after Stage 2 (None once P-Stop has fired)
        self.protos_body_prev = {}   # C_bar of the previous round, for classes missing in this round

        self.weights = {}            # GL-Sim weights {class: w}; classes without a weight use 1
        self.guidance = 1            # I: 1 while prototype guidance is active
        self.best_delta = None       # running minimum b of the body displacement
        self.stall = 0               # non-improvement counter c

        self.optimizer_body = torch.optim.SGD(self.model.base.parameters(), lr=self.learning_rate, momentum=args.momentum1)
        self.optimizer_bridge = torch.optim.SGD(self.model.per.parameters(), lr=self.learning_rate, momentum=args.momentum2)
        self.optimizer_head = torch.optim.SGD(self.model.head.parameters(), lr=self.learning_rate, momentum=args.momentum3)
        self.schedulers = [torch.optim.lr_scheduler.ExponentialLR(optimizer=opt, gamma=args.learning_rate_decay_gamma)
                           for opt in (self.optimizer_body, self.optimizer_bridge, self.optimizer_head)]

    def train(self, i):
        t = self.train_time_cost['num_rounds']   # rounds in which this client has trained
        self.unique_seed = t + (i * 100)
        trainloader = self.load_train_data()
        start_time = time.time()
        self.model.train()

        # Stage 1: Classification (head)
        torch.manual_seed(self.unique_seed)
        set_trainable(self.model, 'head')
        for _ in range(self.local_epoch1):
            for x, y in trainloader:
                x, y = to_device(x, y, self.device)
                loss = self.loss(self.model(x), y)
                step(self.optimizer_head, loss)
        self.protos_bridge, protos_body = collect_protos(self.model, trainloader, self.device)

        # Stage 2: Prototyping (bridge); weighted from t = 2 with the weights of the previous round
        if self.guidance:
            torch.manual_seed(self.unique_seed)
            set_trainable(self.model, 'per')
            for _ in range(self.local_epoch2):
                for x, y in trainloader:
                    x, y = to_device(x, y, self.device)
                    rep = self.model.per(self.model.base(x))
                    target = prototype_targets(rep, y, self.protos_bridge)
                    loss = proto_mse(target, rep, y, self.weights if t > 1 else None) * self.guidance
                    step(self.optimizer_bridge, loss)
            self.protos_updated, _ = collect_protos(self.model, trainloader, self.device)

            # GL-Sim Weight, from t = 1
            if t != 0:
                self.weights = {k: self.gl_sim_weight(k, protos_body) for k in self.protos_updated}
        else:
            self.protos_updated = None
        self.protos_body_prev = protos_body

        # Stage 3: Localization (body); weighted from t = 1
        torch.manual_seed(self.unique_seed)
        set_trainable(self.model, 'base')
        body_before = body_params(self.model)
        for _ in range(self.local_epoch3):
            for x, y in trainloader:
                x, y = to_device(x, y, self.device)
                feat = self.model.base(x)
                rep = self.model.per(feat)
                loss = self.loss(self.model.head(rep), y)
                if self.protos_updated is not None:
                    target = prototype_targets(rep, y, self.protos_updated)
                    loss = loss + proto_mse(target, feat, y, self.weights if t != 0 else None) * self.guidance
                step(self.optimizer_body, loss)
        delta = torch.norm(body_params(self.model) - body_before).item()

        # P-Stop: a round improves the running minimum only if delta < b
        if self.guidance:
            if self.best_delta is None or delta < self.best_delta:
                self.best_delta, self.stall = delta, 0
            else:
                self.stall += 1
            if self.stall >= self.pstop_n:
                self.guidance = 0

        if self.learning_rate_decay:
            for scheduler in self.schedulers:
                scheduler.step()

        self.train_time_cost['num_rounds'] += 1
        self.train_time_cost['total_cost'] += time.time() - start_time

    def gl_sim_weight(self, k, protos_body):
        """GL-Sim Weight of class k (Eq. 6). C'_k exists for every k iterated over; a missing C_bar_k
        is taken from the previous round, and the weight is 1 when it is missing there too."""
        c_bar = protos_body.get(k, self.protos_body_prev.get(k))
        if c_bar is None:
            return 1
        w = torch.mean((c_bar - self.protos_updated[k]) ** 2).item() / self.lda
        return 1 if (w > 1) or (w == 0) else w

    def set_parameters(self, base):
        for new_param, old_param in zip(base.parameters(), self.model.base.parameters()):
            old_param.data = new_param.data.clone()

    def train_metrics(self):
        """Cross-entropy, bridge-prototype loss (to C), and body-prototype loss (to C'; 0 once P-Stop
        has fired) on the training data, summed over samples."""
        torch.manual_seed(self.unique_seed)
        trainloader = self.load_train_data()
        self.model.eval()

        losses, train_num = 0, 0
        proto_loss_per, proto_loss_body = 0, 0
        with torch.no_grad():
            for x, y in trainloader:
                x, y = to_device(x, y, self.device)
                feat = self.model.base(x)
                rep = self.model.per(feat)
                n = y.shape[0]
                losses += self.loss(self.model.head(rep), y).item() * n
                train_num += n
                if self.protos_bridge is not None:
                    proto_loss_per += F.mse_loss(prototype_targets(rep, y, self.protos_bridge), rep).item() * n
                if self.protos_updated is not None:
                    proto_loss_body += F.mse_loss(prototype_targets(rep, y, self.protos_updated), feat).item() * n

        return losses, train_num, proto_loss_body, proto_loss_per


def to_device(x, y, device):
    x = x[0] if isinstance(x, list) else x
    return x.to(device), y.to(device)


def step(optimizer, loss):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def set_trainable(model, module):
    """Freeze all of body ('base'), bridge ('per'), and head ('head') except `module`."""
    for name in ('base', 'per', 'head'):
        for param in getattr(model, name).parameters():
            param.requires_grad = (name == module)


def body_params(model):
    return torch.cat([p.data.view(-1) for p in model.base.parameters()])


def prototype_targets(rep, y, protos):
    """Anchor of each sample: the prototype of its class, or its own bridge feature when the class
    has no prototype."""
    target = rep.detach().clone()
    for c in torch.unique(y).tolist():
        if c in protos:
            target[y == c] = protos[c]
    return target


def proto_mse(target, feat, y, weights=None):
    """MSE between features and their anchors; with GL-Sim weights, each sample is weighted by the
    weight of its class (1 for classes without a weight)."""
    if weights is None:
        return F.mse_loss(target, feat)
    w = torch.tensor([weights.get(c, 1) for c in y.tolist()], dtype=torch.float32, device=feat.device)
    return (w.view(-1, 1) * (target - feat) ** 2).sum() / target.numel()


def collect_protos(model, loader, device):
    """Class-wise mean bridge features (C) and body features (C_bar), in eval mode, in one pass."""
    model = copy.deepcopy(model).to(device).eval()
    feats_bridge, feats_body = defaultdict(list), defaultdict(list)
    with torch.no_grad():
        for x, y in loader:
            x, y = to_device(x, y, device)
            feat = model.base(x)
            rep = model.per(feat)
            for k, c in enumerate(y.tolist()):
                feats_bridge[c].append(rep[k])
                feats_body[c].append(feat[k])
    return class_mean(feats_bridge), class_mean(feats_body)


def class_mean(feats):
    means = {}
    for c, fs in feats.items():
        m = 0 * fs[0]
        for f in fs:
            m += f
        means[c] = m / len(fs) if len(fs) > 1 else fs[0]
    return means
