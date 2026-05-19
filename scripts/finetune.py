from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import models

from common import (
    ImageDataset,
    ensure_bucket,
    get_s3_client,
    get_transforms,
    load_json,
    save_json,
    set_seed,
    train_epoch,
    validate,
)


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    set_seed(params["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    Path("models").mkdir(parents=True, exist_ok=True)
    Path("metrics").mkdir(parents=True, exist_ok=True)
    Path("runs").mkdir(parents=True, exist_ok=True)

    s3_client = get_s3_client(params)
    bucket_name = params["s3"]["bucket_name"]

    ensure_bucket(s3_client, bucket_name)

    downloaded_model_path = Path("models/resnet18_train_1_from_s3.pth")

    s3_client.download_file(
        Bucket=bucket_name,
        Key=params["s3"]["train_1_key"],
        Filename=str(downloaded_model_path),
    )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, params["model"]["num_classes"])

    checkpoint = torch.load(downloaded_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)

    train_transform, test_transform = get_transforms()

    train_2_dataset = ImageDataset(
        csv_file=params["data"]["train_2_csv"],
        root_dir=params["data"]["train_2_root"],
        transform=train_transform,
    )

    test_2_dataset = ImageDataset(
        csv_file=params["data"]["test_2_csv"],
        root_dir=params["data"]["test_2_root"],
        transform=test_transform,
    )

    train_2_loader = DataLoader(
        train_2_dataset,
        batch_size=params["batch_size"],
        shuffle=True,
        num_workers=params["num_workers"],
    )

    test_2_loader = DataLoader(
        test_2_dataset,
        batch_size=params["batch_size"],
        shuffle=False,
        num_workers=params["num_workers"],
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=params["finetune"]["lr"],
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=params["finetune"]["scheduler_step_size"],
        gamma=params["finetune"]["scheduler_gamma"],
    )

    writer = SummaryWriter("runs/resnet18_finetune_train_2")

    finetune_history = {
        "train_loss": [],
        "train_accuracy": [],
        "train_f1": [],
        "test_loss": [],
        "test_accuracy": [],
        "test_f1": [],
        "test_precision": [],
        "test_recall": [],
    }

    for epoch in range(params["finetune"]["epochs"]):
        print(f"Fine-tuning Epoch {epoch + 1}/{params['finetune']['epochs']}")

        train_loss, train_acc, train_f1 = train_epoch(
            model=model,
            dataloader=train_2_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        test_loss, test_acc, test_f1, test_precision, test_recall = validate(
            model=model,
            dataloader=test_2_loader,
            criterion=criterion,
            device=device,
        )

        writer.add_scalar("Train_2/Loss", train_loss, epoch)
        writer.add_scalar("Train_2/Accuracy", train_acc, epoch)
        writer.add_scalar("Train_2/F1", train_f1, epoch)
        writer.add_scalar("Train_2/Learning_Rate", optimizer.param_groups[0]["lr"], epoch)

        writer.add_scalar("Test_2/Loss", test_loss, epoch)
        writer.add_scalar("Test_2/Accuracy", test_acc, epoch)
        writer.add_scalar("Test_2/F1", test_f1, epoch)
        writer.add_scalar("Test_2/Precision", test_precision, epoch)
        writer.add_scalar("Test_2/Recall", test_recall, epoch)

        finetune_history["train_loss"].append(train_loss)
        finetune_history["train_accuracy"].append(train_acc)
        finetune_history["train_f1"].append(train_f1)
        finetune_history["test_loss"].append(test_loss)
        finetune_history["test_accuracy"].append(test_acc)
        finetune_history["test_f1"].append(test_f1)
        finetune_history["test_precision"].append(test_precision)
        finetune_history["test_recall"].append(test_recall)

        print(
            f"Train_2 Loss: {train_loss:.4f}, "
            f"Acc: {train_acc:.4f}, "
            f"F1: {train_f1:.4f}"
        )

        print(
            f"Test_2 Loss: {test_loss:.4f}, "
            f"Acc: {test_acc:.4f}, "
            f"F1: {test_f1:.4f}, "
            f"Precision: {test_precision:.4f}, "
            f"Recall: {test_recall:.4f}"
        )

        scheduler.step()

    writer.close()

    test_loss, test_acc, test_f1, test_precision, test_recall = validate(
        model=model,
        dataloader=test_2_loader,
        criterion=criterion,
        device=device,
    )

    test_2_metrics = {
        "loss": test_loss,
        "accuracy": test_acc,
        "f1": test_f1,
        "precision": test_precision,
        "recall": test_recall,
    }

    save_json(test_2_metrics, "metrics/test_2_metrics.json")
    save_json(finetune_history, "metrics/finetune_history.json")

    test_1_metrics = load_json("metrics/test_1_metrics.json")

    finetuned_model_path = Path("models/resnet18_finetuned_train_2.pth")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "test_1_metrics": test_1_metrics,
            "test_2_metrics": test_2_metrics,
            "finetune_history": finetune_history,
            "model_name": "resnet18",
            "num_classes": params["model"]["num_classes"],
        },
        finetuned_model_path,
    )

    s3_client.upload_file(
        Filename=str(finetuned_model_path),
        Bucket=bucket_name,
        Key=params["s3"]["finetuned_key"],
    )

    print(f"Fine-tuned model saved to {finetuned_model_path}")
    print(f"Fine-tuned model uploaded to s3://{bucket_name}/{params['s3']['finetuned_key']}")


if __name__ == "__main__":
    main()
