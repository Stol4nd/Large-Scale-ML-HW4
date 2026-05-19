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

    train_transform, test_transform = get_transforms()

    train_dataset = ImageDataset(
        csv_file=params["data"]["train_1_csv"],
        root_dir=params["data"]["train_1_root"],
        transform=train_transform,
    )

    test_dataset = ImageDataset(
        csv_file=params["data"]["test_1_csv"],
        root_dir=params["data"]["test_1_root"],
        transform=test_transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=params["batch_size"],
        shuffle=True,
        num_workers=params["num_workers"],
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=params["batch_size"],
        shuffle=False,
        num_workers=params["num_workers"],
    )

    model = models.resnet18(pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, params["model"]["num_classes"])
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = optim.Adam(
        model.parameters(),
        lr=params["train_1"]["lr"],
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=params["train_1"]["scheduler_step_size"],
        gamma=params["train_1"]["scheduler_gamma"],
    )

    writer = SummaryWriter("runs/resnet18_train_1")

    for epoch in range(params["train_1"]["epochs"]):
        print(f"Epoch {epoch + 1}/{params['train_1']['epochs']}")

        train_loss, train_acc, train_f1 = train_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        test_loss, test_acc, test_f1, test_precision, test_recall = validate(
            model=model,
            dataloader=test_loader,
            criterion=criterion,
            device=device,
        )

        writer.add_scalar("Train/Loss", train_loss, epoch)
        writer.add_scalar("Train/Accuracy", train_acc, epoch)
        writer.add_scalar("Train/F1", train_f1, epoch)
        writer.add_scalar("Train/Learning_Rate", optimizer.param_groups[0]["lr"], epoch)

        writer.add_scalar("Test/Loss", test_loss, epoch)
        writer.add_scalar("Test/Accuracy", test_acc, epoch)
        writer.add_scalar("Test/F1", test_f1, epoch)
        writer.add_scalar("Test/Precision", test_precision, epoch)
        writer.add_scalar("Test/Recall", test_recall, epoch)

        print(
            f"Train Loss: {train_loss:.4f}, "
            f"Acc: {train_acc:.4f}, "
            f"F1: {train_f1:.4f}"
        )

        print(
            f"Test Loss: {test_loss:.4f}, "
            f"Acc: {test_acc:.4f}, "
            f"F1: {test_f1:.4f}, "
            f"Precision: {test_precision:.4f}, "
            f"Recall: {test_recall:.4f}"
        )

        scheduler.step()

    writer.close()

    test_loss, test_acc, test_f1, test_precision, test_recall = validate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
    )

    test_1_metrics = {
        "loss": test_loss,
        "accuracy": test_acc,
        "f1": test_f1,
        "precision": test_precision,
        "recall": test_recall,
    }

    save_json(test_1_metrics, "metrics/test_1_metrics.json")

    model_path = Path("models/resnet18_train_1.pth")

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "test_1_metrics": test_1_metrics,
            "model_name": "resnet18",
            "num_classes": params["model"]["num_classes"],
        },
        model_path,
    )

    s3_client = get_s3_client(params)
    bucket_name = params["s3"]["bucket_name"]

    ensure_bucket(s3_client, bucket_name)

    s3_client.upload_file(
        Filename=str(model_path),
        Bucket=bucket_name,
        Key=params["s3"]["train_1_key"],
    )

    print(f"Base model saved to {model_path}")
    print(f"Base model uploaded to s3://{bucket_name}/{params['s3']['train_1_key']}")


if __name__ == "__main__":
    main()
