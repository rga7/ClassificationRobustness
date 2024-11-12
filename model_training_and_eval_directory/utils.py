import numpy as np
import torch
from timm.scheduler import CosineLRScheduler, MultiStepLRScheduler

def save_ckpt(save_name, model, optimizer=None, scheduler=None, epoch=None):
    model_weight = model.state_dict()
    torch.save(
        {
            "model": model_weight,
            "optimizer": optimizer,
            "scheduler": scheduler,
            "epoch": epoch,
        },
        save_name,
    )

def group_weight(model):
    group_decay = []
    group_no_decay = []
    for n, p in model.named_parameters():
        if "batchnorm" in n:
            group_no_decay.append(p)
        else:
            group_decay.append(p)
    assert len(list(model.parameters())) == len(group_decay) + len(group_no_decay)
    groups = [dict(params=group_decay), dict(params=group_no_decay, weight_decay=0.0)]
    return groups

def build_sgd_optimizer(model, use_extra_data, lr, momentum, weight_decay):
    return torch.optim.SGD(
        group_weight(model) if use_extra_data else model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=True,
    )

def build_steplr_scheduler(
    optimizer,
    step_per_epoch,
    lr_step_milestone,
    lr_gamma,
):
    lr_step_milestone = [l * step_per_epoch for l in lr_step_milestone]
    scheduler = MultiStepLRScheduler(
        optimizer,
        decay_t=lr_step_milestone,
        decay_rate=lr_gamma,
    )
    return scheduler


def build_optimizer(model, optimizer_type, use_extra_data, lr, momentum, weight_decay):
    if optimizer_type == "sgd":
        return build_sgd_optimizer(model, use_extra_data, lr, momentum, weight_decay)
    else:
        raise NotImplementedError


def build_scheduler(scheduler_type, optimizer, step_per_epoch, lr_step_milestone, lr_gamma):
    if scheduler_type == "steplr":
        return build_steplr_scheduler(optimizer, step_per_epoch, lr_step_milestone, lr_gamma)
    else:
        raise NotImplementedError