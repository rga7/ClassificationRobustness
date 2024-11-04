import json
import logging
import os
import random
import shutil
from argparse import ArgumentParser

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from advTrainer import AdvTrainer
from create_dataset import build_dataset
from create_model import create_model
from utils import build_optimizer, build_scheduler
from pgd_attack import PGD
from argparse import ArgumentParser


PROJECT_ROOT = "./exps"

default_parameters = {
    "description": "Mnist_cnn_short_run",
    "cuda": "0",
    "batch_size": 256,
    "aux_batch_size": 0,
    "num_workers": 2,
    "ema": False,
    "seed": 0,
    "dataset": "mnist",
    "epoch": 15,
    "model_name": "cnn",
    "activation_name": "relu",
    "optimizer_type": "sgd",
    "lr": 0.1,
    "momentum": 0.9,
    "weight_decay": 5e-4,
    "scheduler_type": "steplr",
    "lr_step_milestone": [50, 75],
    "lr_gamma": 0.1,
    "adv_train_mode": "Normal",
    "adv_attacker": {"type": "PGD", "alpha": 2, "eps": 8, "steps": 10}
}

def main(parameter, seed, dataset, epoch, restore_ckpt=None, aux_dataset_path=None):
    os.environ["CUDA_VISIBLE_DEVICES"] = "%s" % (parameter["cuda"])
    torch.multiprocessing.set_sharing_strategy("file_system")
    dist_training = False
    if torch.cuda.is_available():
      device = torch.device("cuda")
      print("Using GPU:", torch.cuda.get_device_name(0))
    else:
      device = torch.device("cpu")
      print("Using CPU")

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if dataset == "cifar10":
        n_class = 10
    elif dataset == "cifar100":
        n_class = 100
    elif dataset == "mnist":
        n_class = 10
    else:
        raise NotImplementedError("No such dataset: %s" % (dataset))

    # Load datasets
    train_set = build_dataset(dataset_name=dataset, is_train=True)
    val_set = build_dataset(dataset_name=dataset, is_train=False)

    train_loader = torch.utils.data.DataLoader(
        train_set,
        batch_size=parameter["batch_size"],
        num_workers=parameter["num_workers"],
        shuffle=True,
        drop_last=True,
    )
    val_loader = torch.utils.data.DataLoader(
        val_set,
        batch_size=parameter["batch_size"],
        num_workers=parameter["num_workers"],
        shuffle=False,
    )

    # Create model
    model = create_model(model_name=parameter["model_name"], dataset_name=dataset, activation_name=parameter["activation_name"])
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = build_optimizer(model, optimizer_type=parameter["optimizer_type"], use_extra_data=False, lr=parameter["lr"], momentum=parameter["momentum"], weight_decay=parameter["weight_decay"])
    scheduler = build_scheduler(parameter["scheduler_type"], optimizer, len(train_loader), parameter["lr_step_milestone"], parameter["lr_gamma"])

    start_epoch = 0
    if restore_ckpt is not None:
        ckpt = torch.load(restore_ckpt)
        optimizer = ckpt["optimizer"]
        scheduler = ckpt["scheduler"]
        start_epoch = ckpt["epoch"]
        model.load_state_dict(ckpt["model"])

    EXP_DIR = os.path.join(PROJECT_ROOT, dataset + "_experiment")
    if not os.path.exists(EXP_DIR):
        os.makedirs(EXP_DIR)

    ckpt_path = os.path.join(EXP_DIR, parameter["description"])
    if not os.path.exists(ckpt_path):
        os.makedirs(ckpt_path)

    # Save configurations
    json.dump(
        parameter,
        open(os.path.join(ckpt_path, "config.json"), "w"),
        indent=4,
        sort_keys=True,
    )

    writer = SummaryWriter(
        os.path.join(EXP_DIR, "runs/%s" % (parameter["description"]))
    )
    logging.info("Start Training")

    if parameter["adv_attacker"]["type"] == "PGD":
       adv_attacker = PGD(
        alpha=parameter["adv_attacker"]["alpha"],
        eps=parameter["adv_attacker"]["eps"],
        steps=parameter["adv_attacker"]["steps"]
    )

    trainer = AdvTrainer(
        device=device,
        adv_train_mode=parameter["adv_train_mode"],
        num_classes=n_class,
        adv_attacker=adv_attacker,
    )

    trainer.train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        ckpt_path=ckpt_path,
        writer=writer,
        epoch=epoch,
        start_epoch=start_epoch,
    )

def parse_arguments():
    parser = ArgumentParser()
    
    # Adding all parameters to be adjustable via command line
    parser.add_argument("--restore_ckpt", type=str, default=None, help="Path to restore checkpoint")
    parser.add_argument("--description", type=str, default=default_parameters["description"], help="Experiment description")
    parser.add_argument("--cuda", type=str, default=default_parameters["cuda"], help="CUDA device ID")
    parser.add_argument("--batch_size", type=int, default=default_parameters["batch_size"], help="Batch size")
    parser.add_argument("--aux_batch_size", type=int, default=default_parameters["aux_batch_size"], help="Auxiliary batch size")
    parser.add_argument("--num_workers", type=int, default=default_parameters["num_workers"], help="Number of data loading workers")
    parser.add_argument("--ema", action="store_true", help="Use EMA (Exponential Moving Average)")
    parser.add_argument("--seed", type=int, default=default_parameters["seed"], help="Random seed")
    parser.add_argument("--dataset", type=str, default=default_parameters["dataset"], help="Dataset name")
    parser.add_argument("--epoch", type=int, default=default_parameters["epoch"], help="Number of training epochs")
    parser.add_argument("--model_name", type=str, default=default_parameters["model_name"], help="Model architecture name")
    parser.add_argument("--activation_name", type=str, default=default_parameters["activation_name"], help="Activation function")
    parser.add_argument("--optimizer_type", type=str, default=default_parameters["optimizer_type"], help="Optimizer type")
    parser.add_argument("--lr", type=float, default=default_parameters["lr"], help="Learning rate")
    parser.add_argument("--momentum", type=float, default=default_parameters["momentum"], help="Momentum for optimizer")
    parser.add_argument("--weight_decay", type=float, default=default_parameters["weight_decay"], help="Weight decay for optimizer")
    parser.add_argument("--scheduler_type", type=str, default=default_parameters["scheduler_type"], help="Scheduler type")
    parser.add_argument("--lr_step_milestone", nargs='+', type=int, default=default_parameters["lr_step_milestone"], help="Learning rate step milestones")
    parser.add_argument("--lr_gamma", type=float, default=default_parameters["lr_gamma"], help="Learning rate decay factor")
    parser.add_argument("--adv_train_mode", type=str, default=default_parameters["adv_train_mode"], help="Adversarial training mode")
    parser.add_argument("--adv_alpha", type=float, default=default_parameters["adv_attacker"]["alpha"], help="PGD attack alpha")
    parser.add_argument("--adv_eps", type=float, default=default_parameters["adv_attacker"]["eps"], help="PGD attack epsilon")
    parser.add_argument("--adv_steps", type=int, default=default_parameters["adv_attacker"]["steps"], help="PGD attack steps")

    args = parser.parse_args()
    params = vars(args)

    # Nesting PGD parameters under 'adv_attacker'
    params["adv_attacker"] = {
        "type": "PGD",
        "alpha": params.pop("adv_alpha"),
        "eps": params.pop("adv_eps"),
        "steps": params.pop("adv_steps")
    }

    return params

if __name__ == "__main__":
    loglevel = os.environ.get("LOGLEVEL", "INFO").upper()
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(message)s",
        level=loglevel,
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    parameter = {**default_parameters, **parse_arguments()}
    main(parameter, seed=parameter["seed"], dataset=parameter["dataset"], epoch=parameter["epoch"], restore_ckpt=parameter["restore_ckpt"])