import torch
import numpy as np


def kl_categorical(preds, log_prior=0, num_atoms=5, eps=1e-16):
    kl_div = preds * (torch.log(preds + eps) - log_prior)
    return kl_div.sum() / (num_atoms * preds.size(0))


def kl_categorical_uniform(preds, num_nodes, num_edge_types=2, add_const=True,
                           eps=1e-16):
    kl_div = preds * torch.log(preds + eps)
    if add_const:
        const = np.log(num_edge_types)
        kl_div += const
    return kl_div.sum() / (num_nodes * preds.size(0))


# variance = 5e-5
def nll_gaussian(preds, target, variance=5e-5, add_const=True):
    neg_log_p = ((preds - target) ** 2 / (2 * variance))
    if add_const:
        const = 0.5 * np.log(2 * np.pi * variance)
        neg_log_p += const
    return neg_log_p.sum() / (target.size(0) * target.size(1))


# for discrete data
def edge_accuracy(preds, targets):
    for i in range(preds.shape[-1]):
        preds[:, i, i] = 0.
    preds = torch.flatten(preds)
    preds[preds >= 0.5] = 1.0
    preds[preds < 0.5] = 0.0
    targets = torch.flatten(targets)
    assert (len(preds) == len(targets))
    accuracy = preds.eq(targets).sum() / len(preds)
    return accuracy * 100


def edge_tot_pearson(preds, targets):
    preds = torch.flatten(preds)
    targets = torch.flatten(targets)

    assert (len(preds) == len(targets))

    preds, targets = preds.cpu().detach().numpy(), targets.cpu().detach().numpy()
    tot_pearson = np.corrcoef(preds, targets)
    return tot_pearson[0, -1]


def edge_sam_pearson(preds, targets):
    assert (len(preds) == len(targets))

    # preds, targets = preds.cpu().detach().numpy(), targets.cpu().detach().numpy()
    sam_pearson = []
    for i in range(preds.shape[0]):
        pred = torch.flatten(preds[i, ...])
        target = torch.flatten(targets[i, ...])
        sam_pearson.append(np.corrcoef(pred.cpu().detach().numpy(), target.cpu().detach().numpy())[0, -1])

    return np.nanmean(sam_pearson)
