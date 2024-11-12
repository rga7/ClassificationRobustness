import logging
import os
from itertools import cycle

import torch
import torch.nn.functional as F
import torchattacks
from timm.utils import ModelEmaV2
from torchmetrics import Accuracy, MeanMetric
from tqdm import tqdm
from utils import save_ckpt

class AdvTrainer:
    def __init__(
        self,
        device,
        adv_train_mode,
        num_classes,
        adv_attacker=None,
    ):
        assert adv_train_mode in ["Normal", "PGD-AT"]
        self.device = device
        self.num_classes = num_classes

        self.epoch_loss = MeanMetric().to(self.device)
        self.clean_acc = Accuracy(task="multiclass", num_classes=self.num_classes).to(
            self.device
        )
        self.adv_acc = Accuracy(task="multiclass", num_classes=self.num_classes).to(
            self.device
        )

        self.adv_attacker = adv_attacker
        self.adv_train_mode = adv_train_mode


    def train(
        self,
        model,
        train_loader,
        val_loader,
        optimizer,
        scheduler,
        ckpt_path,
        writer=None,
        epoch=200,
        start_epoch=0,
    ):
        best_eval_clean_acc = 0
        best_eval_adv_acc = 0
        model = model.to(self.device)

        try:
            for e in range(start_epoch, epoch):
                # logging.info("Epoch: %s, Train Start" % (e))
                print("Epoch: %s, Train Start" % (e))
                epoch_loss, train_adv_acc = self._train_one_epoch(
                    train_loader, model, optimizer, scheduler, e * len(train_loader)
                )
                lr = scheduler._get_lr(e * len(train_loader))[0]

                eval_clean_acc, eval_adv_acc = self.eval(model, val_loader)


                logging.info("Train Loss: %s" % (epoch_loss))
                print("Train Loss: %s" % (epoch_loss))
                logging.info("Train Adv Acc: %s" % (train_adv_acc))
                print("Train Adv Acc: %s" % (train_adv_acc))
                logging.info("Eval Clean Acc: %s" % (eval_clean_acc))
                print("Eval Clean Acc: %s" % (eval_clean_acc))
                logging.info("Eval Adv Acc: %s" % (eval_adv_acc))
                print("Eval Adv Acc: %s" % (eval_adv_acc))

                if eval_clean_acc > best_eval_clean_acc:
                    best_eval_clean_acc = eval_clean_acc
                    save_ckpt(
                        os.path.join(ckpt_path, "best_clean_score.pt"),
                        model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=e,
                    )
                if eval_adv_acc > best_eval_adv_acc:
                    best_eval_adv_acc = eval_adv_acc
                    save_ckpt(
                        os.path.join(ckpt_path, "best_adv_score.pt"),
                        model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=e,
                    )
                if e in [50, 100, 150]:
                    save_ckpt(
                        os.path.join(ckpt_path, "%s.pt" % (e)),
                        model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=e,
                    )

                writer.add_scalar("Score/acc", eval_clean_acc, e)
                writer.add_scalar("Score/adv_acc", eval_adv_acc, e)
                writer.add_scalar("Score/train_adv_acc", train_adv_acc, e)
                writer.add_scalar("Loss/train", epoch_loss, e)
                writer.add_scalar("lr", lr, e)
                writer.flush()

        except KeyboardInterrupt:
            logging.info("Keyboard Interrupt Received, Please Wait....")

        save_ckpt(
            os.path.join(ckpt_path, "final_%s.pt" % (e)),
            model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=e,
        )

    def eval(self, model, val_loader):
        logging.info("Start Validation")
        model.eval()
        eval_attacker = torchattacks.PGD(
            model,
            eps=8.0 / 255.0,
            alpha=2.0 / 255.0,
            steps=10,
        )
        for data in tqdm(val_loader):
            img, label = data
            img = img.to(self.device)
            label = label.to(self.device)
            with torch.no_grad():
                logit = model(img)
            self.clean_acc.update(logit, label)

            img_adv = eval_attacker(img, label)
            with torch.no_grad():
                logit_adv = model(img_adv)
            self.adv_acc.update(logit_adv, label)

        clean_acc = self.clean_acc.compute().item()
        adv_acc = self.adv_acc.compute().item()

        self.clean_acc.reset()
        self.adv_acc.reset()
        return clean_acc, adv_acc

    def _train_one_epoch(self, train_loader, model, optimizer, scheduler, global_step):
        cls_loss_fn = torch.nn.CrossEntropyLoss()
        model.train()

        for idx, data in enumerate(tqdm(train_loader)):
            img, label = data


            img = img.to(self.device, non_blocking=True)
            label = label.to(self.device, non_blocking=True)

            clean_label = label.clone()

            # Generate Adversarial Examples
            if self.adv_train_mode == "PGD-AT":
                img_adv = self.adv_attacker.attack(model, img, label)

            # Train the model
            model.train()
            optimizer.zero_grad()

            if self.adv_train_mode == "Normal":
                logits = model(img)
                loss = cls_loss_fn(logits, label)
                loss.backward()
                optimizer.step()

            elif self.adv_train_mode == "PGD-AT":
                logits_adv = model(img_adv)
                loss = cls_loss_fn(logits_adv, label)
                loss.backward()
                optimizer.step()

            scheduler.step(global_step + idx)

            if self.adv_train_mode == "PGD-AT":
                self.adv_acc.update(logits_adv, clean_label)
            self.epoch_loss.update(loss)

        epoch_loss = self.epoch_loss.compute().item()
        epoch_robust_acc = (
            0 if self.adv_train_mode == "Normal" else self.adv_acc.compute().item()
        )

        self.epoch_loss.reset()
        self.adv_acc.reset()
        return epoch_loss, epoch_robust_acc
