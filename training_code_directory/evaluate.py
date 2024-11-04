import torch
import torchattacks
from argparse import ArgumentParser
from torch.utils.data import DataLoader
import torchattacks.attack
from torchmetrics import Accuracy
from create_dataset import build_dataset
from create_model import create_model
import logging
from tqdm import tqdm
import os

default_parameters = {
    "batch_size": 256,
    "dataset": "mnist",
    "num_workers": 2,
    "cuda": "0",
    "model": "cnn",
    "attacker": {"n_queries": 5000, "eps":8/255, "norm": "Linf", "p_init": 0.8, "n_restarts": 1}
}

def evaluate(model, dataloader, device, attacker=None):
    clean_accuracy = Accuracy(task="multiclass", num_classes=10).to(device)
    adv_accuracy = Accuracy(task="multiclass", num_classes=10).to(device)

    model.eval()
    for images, labels in tqdm(dataloader):
        images, labels = images.to(device), labels.to(device)

        with torch.no_grad():
            logits_clean = model(images)
        clean_accuracy.update(logits_clean, labels)
        print("clean acc so far: ", clean_accuracy.compute().item())

        if attacker:
            images_adv = attacker(images, labels)
            with torch.no_grad():
                logits_adv = model(images_adv)
            adv_accuracy.update(logits_adv, labels)

    clean_acc = clean_accuracy.compute().item()
    adv_acc = adv_accuracy.compute().item() if attacker else None

    clean_accuracy.reset()
    adv_accuracy.reset()
    return clean_acc, adv_acc

def main(model_path, dataset, batch_size, num_workers, device_id, attacker_args):
    os.environ["CUDA_VISIBLE_DEVICES"] = device_id
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    test_set = build_dataset(dataset_name=dataset, is_train=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, num_workers=num_workers, shuffle=False)

    model = create_model(model_name="cnn", dataset_name=dataset, activation_name="relu")
    model.fc1 = torch.nn.Linear(1152, 128)
    model.load_state_dict(torch.load(model_path)["model"])
    model = model.to(device)

    # model = torch.load(model_path)

    attacker_pgd = torchattacks.PGD(model)

    attacker = torchattacks.Square(model, 
                                   n_queries=attacker_args["n_queries"], 
                                   n_restarts=attacker_args["n_restarts"], 
                                   norm=attacker_args["norm"], 
                                   p_init=attacker_args["p_init"],
                                   eps=attacker_args["eps"],
                                   verbose=True)

    print("Evaluating model...")
    clean_acc, adv_acc = evaluate(model, test_loader, device, attacker)

    print(f"Clean Accuracy: {clean_acc * 100:.2f}%")
    if adv_acc is not None:
        print(f"Adversarial Accuracy (Square Attack): {adv_acc * 100:.2f}%")

if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate model with clean and adversarial accuracy")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the saved model")
    parser.add_argument("--dataset", type=str, default=default_parameters["dataset"], help="Dataset to use for evaluation")
    parser.add_argument("--batch_size", type=int, default=default_parameters["batch_size"], help="Batch size for evaluation")
    parser.add_argument("--num_workers", type=int, default=default_parameters["num_workers"], help="Number of workers for data loading")
    parser.add_argument("--device_id", type=str, default=default_parameters["cuda"], help="CUDA device ID")
    parser.add_argument("--n_queries", type=int, default=default_parameters["attacker"]["n_queries"], help="Number of queries for the Square attack")
    parser.add_argument("--p_init", type=float, default=default_parameters["attacker"]["p_init"], help="Initial p value for the Square attack")
    parser.add_argument("--n_restarts", type=int, default=default_parameters["attacker"]["n_restarts"], help="Number of restarts for the square attack")
    parser.add_argument("--eps", type=float, default=default_parameters["attacker"]["eps"], help="psilon (strength of attack perturbation)")
    parser.add_argument("--norm", type=str, default=default_parameters["attacker"]["norm"], help="Norm of the attack, either Linf or L2")

    args = parser.parse_args()

    attacker_args = {
        "n_queries": args.n_queries,
        "p_init": args.p_init,
        "n_restarts": args.n_restarts,
        "norm": args.norm,
        "eps": args.eps
    }

    main(
        model_path=args.model_path,
        dataset=args.dataset,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device_id=args.device_id,
        attacker_args=attacker_args
    )
