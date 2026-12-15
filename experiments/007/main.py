"""Matched loss ablation and held-out replication of EXP-006."""
from dynamics import execute, train, probe_scores
from base import emit
from transform import whiten
import torch


def post(net, seed, name, fit, test):
    with torch.no_grad():
        a, b = whiten(net(fit[0]), net(test[0]))
    emit(status="done", seed=seed, name=name+"-zca", step=300,
         **probe_scores(a, b, fit[1][:, 2:], test[1][:, 2:], seed))


def experiment(seed, fit, test):
    seen = set()
    for obj in ("both", "prediction", "variance"):
        seen.add(train(seed, fit, test, name=obj, steps=(0, 25, 300),
                       objective=obj, post=post))
        assert len(seen) == 1


if __name__ == "__main__":
    execute(40, experiment)
