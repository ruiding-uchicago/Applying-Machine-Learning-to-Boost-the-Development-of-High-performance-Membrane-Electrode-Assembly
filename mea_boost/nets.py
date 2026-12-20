"""PyTorch regressors with a scikit-learn interface (usable in Pipeline and GridSearchCV).

MLPRegressor  fully connected net, L2 on hidden weights, dropout; single or multi-output.
DBNRegressor  deep belief net: greedy RBM pre-training (CD-1), then supervised fine-tuning.

Both standardize the target internally and accept NaN targets, which are masked out of the loss
(polarization curves with unreported points). Prediction runs in eval mode under torch.no_grad().
Default hyper-parameters come from config.TUNED.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin

from . import config

_ANN, _DBN = config.TUNED["ANN"], config.TUNED["DBN"]
_ACT = {"relu": "ReLU", "tanh": "Tanh", "softsign": "Softsign", "sigmoid": "Sigmoid"}


def _torch():
    import torch
    torch.set_num_threads(config.TORCH_THREADS)
    return torch


def _mlp(n_in, n_out, neurons, n_layers, activation, dropout):
    nn = _torch().nn
    layers, width = [], n_in
    for _ in range(n_layers):
        layers += [nn.Linear(width, neurons), getattr(nn, _ACT[activation])(), nn.Dropout(dropout)]
        width = neurons
    layers.append(nn.Linear(width, n_out))
    return nn.Sequential(*layers)


class _NetBase(RegressorMixin, BaseEstimator):
    def _prep(self, X, y=None):
        X = np.asarray(X, dtype=np.float32)
        if y is None:
            return X
        Y = np.asarray(y, dtype=np.float64)
        self.single_output_ = Y.ndim == 1
        Y = Y.reshape(len(Y), -1)
        self.y_mean_ = np.nanmean(Y, axis=0)
        sd = np.nanstd(Y, axis=0)
        self.y_std_ = np.where(sd > 0, sd, 1.0)
        return X, ((Y - self.y_mean_) / self.y_std_).astype(np.float32)

    def _train(self, net, X, Y, optimizer, epochs, batch_size, l2=0.0):
        torch = _torch()
        Xt, Yt = torch.from_numpy(X), torch.from_numpy(np.nan_to_num(Y))
        Mt = torch.from_numpy((~np.isnan(Y)).astype(np.float32))
        hidden = [m.weight for m in net if isinstance(m, torch.nn.Linear)][:-1]
        net.train()
        for _ in range(epochs):
            for b in torch.randperm(len(Xt)).split(batch_size):
                optimizer.zero_grad()
                err = (net(Xt[b]) - Yt[b]) ** 2 * Mt[b]
                loss = err.sum() / Mt[b].sum().clamp(min=1)
                if l2:
                    loss = loss + l2 * sum((w ** 2).sum() for w in hidden)
                loss.backward()
                optimizer.step()
        net.eval()
        return net

    def predict(self, X):
        torch = _torch()
        self.net_.eval()
        with torch.no_grad():
            out = self.net_(torch.from_numpy(self._prep(X))).numpy().astype(np.float64)
        out = out * self.y_std_ + self.y_mean_
        return out.ravel() if self.single_output_ else out


class MLPRegressor(_NetBase):
    def __init__(self, neurons=_ANN["neurons"], n_layers=_ANN["n_layers"], activation=_ANN["activation"],
                 dropout=_ANN["dropout"], l2=_ANN["l2"], lr=_ANN["lr"], epochs=_ANN["epochs"],
                 batch_size=_ANN["batch_size"]):
        self.neurons, self.n_layers, self.activation, self.dropout = neurons, n_layers, activation, dropout
        self.l2, self.lr, self.epochs, self.batch_size = l2, lr, epochs, batch_size

    def fit(self, X, y):
        torch = _torch()
        X, Y = self._prep(X, y)
        net = _mlp(X.shape[1], Y.shape[1], self.neurons, self.n_layers, self.activation, self.dropout)
        opt = torch.optim.Adam(net.parameters(), lr=self.lr)
        self.net_ = self._train(net, X, Y, opt, self.epochs, self.batch_size, self.l2)
        return self


class DBNRegressor(_NetBase):
    def __init__(self, neurons=_DBN["neurons"], n_layers=_DBN["n_layers"], activation=_DBN["activation"],
                 lr_rbm=_DBN["lr_rbm"], lr=_DBN["lr"], epochs_rbm=_DBN["epochs_rbm"], epochs=_DBN["epochs"],
                 batch_size=_DBN["batch_size"]):
        self.neurons, self.n_layers, self.activation = neurons, n_layers, activation
        self.lr_rbm, self.lr, self.epochs_rbm, self.epochs, self.batch_size = lr_rbm, lr, epochs_rbm, epochs, batch_size

    def _rbm(self, V, n_hidden, gaussian):
        """CD-1 training of one RBM on V; Gaussian visible units for the (standardized) input layer."""
        torch = _torch()
        W = torch.randn(V.shape[1], n_hidden) * 0.01
        bv, bh = torch.zeros(V.shape[1]), torch.zeros(n_hidden)
        for _ in range(self.epochs_rbm):
            for b in torch.randperm(len(V)).split(self.batch_size):
                v = V[b]
                h = torch.sigmoid(v @ W + bh)
                v_rec = torch.bernoulli(h) @ W.T + bv
                if not gaussian:
                    v_rec = torch.sigmoid(v_rec)
                h_rec = torch.sigmoid(v_rec @ W + bh)
                W += self.lr_rbm * (v.T @ h - v_rec.T @ h_rec) / len(b)
                bv += self.lr_rbm * (v - v_rec).mean(0)
                bh += self.lr_rbm * (h - h_rec).mean(0)
        return W, bh, torch.sigmoid(V @ W + bh)

    def fit(self, X, y):
        torch = _torch()
        X, Y = self._prep(X, y)
        net = _mlp(X.shape[1], Y.shape[1], self.neurons, self.n_layers, self.activation, 0.0)
        V = torch.from_numpy(X)
        linears = [m for m in net if isinstance(m, torch.nn.Linear)][:-1]
        with torch.no_grad():
            for k, lin in enumerate(linears):
                W, bh, V = self._rbm(V, self.neurons, gaussian=(k == 0))
                lin.weight.copy_(W.T)
                lin.bias.copy_(bh)
        opt = torch.optim.SGD(net.parameters(), lr=self.lr)
        self.net_ = self._train(net, X, Y, opt, self.epochs, self.batch_size)
        return self
