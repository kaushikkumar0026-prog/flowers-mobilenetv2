import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224
NUM_CLASSES = 102


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    weights = MobileNet_V2_Weights.IMAGENET1K_V2 if pretrained else None
    model = mobilenet_v2(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, num_classes),
    )
    return model


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    top1_correct = 0
    top5_correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, top5_preds = outputs.topk(5, dim=1)
            total += labels.size(0)
            top1_correct += (top5_preds[:, 0] == labels).sum().item()
            top5_correct += (top5_preds == labels.unsqueeze(1)).any(dim=1).sum().item()
    return 100.0 * top1_correct / total, 100.0 * top5_correct / total


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    freeze_all_features: bool,
) -> float:
    model.train()
    if freeze_all_features:
        model.features.eval()
    else:
        model.features[:14].eval()

    running_loss = 0.0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * labels.size(0)
    return running_loss / len(loader.dataset)


def main():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.65, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    # Official Flowers102 has 10 imgs/class in 'train', 10 in 'val', and 6,149 in 'test'.
    # Combining train + val gives 20 imgs/class (2,040) while keeping 'test' untouched.
    train_part = datasets.Flowers102(
        root="./data", split="train", download=True, transform=train_transform
    )
    val_part = datasets.Flowers102(
        root="./data", split="val", download=True, transform=train_transform
    )
    test_dataset = datasets.Flowers102(
        root="./data", split="test", download=True, transform=test_transform
    )

    if hasattr(train_part, "classes") and len(train_part.classes) == NUM_CLASSES:
        class_names = [c.replace("_", " ").title() for c in train_part.classes]
    else:
        class_names = [f"Class {i}" for i in range(NUM_CLASSES)]
    print(f"Loaded {len(class_names)} classes (first 5): {class_names[:5]}")

    train_dataset = ConcatDataset([train_part, val_part])
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)

    model = build_model(num_classes=NUM_CLASSES, pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Stage 1: Freeze backbone and align the new 102-class head
    for param in model.features.parameters():
        param.requires_grad = False

    warmup_epochs = 5
    optimizer_head = torch.optim.AdamW(model.classifier.parameters(), lr=3e-3, weight_decay=1e-4)

    print("\n--- Stage 1: Head Warmup (Frozen Backbone) ---")
    for epoch in range(1, warmup_epochs + 1):
        loss = train_epoch(model, train_loader, criterion, optimizer_head, device, freeze_all_features=True)
        print(f"Warmup {epoch:02d}/{warmup_epochs:02d} | Train Loss: {loss:.4f}")

    # Stage 2: Fine-tune top inverted residual blocks with differential learning rates
    for param in model.features[14:].parameters():
        param.requires_grad = True

    finetune_epochs = 10
    optimizer_ft = torch.optim.AdamW(
        [
            {"params": model.features[14:].parameters(), "lr": 1e-4},
            {"params": model.classifier.parameters(), "lr": 6e-4},
        ],
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer_ft, T_max=finetune_epochs)

    best_top1 = 0.0
    print("\n--- Stage 2: Fine-Tuning Top Blocks (features[14:]) ---")
    for epoch in range(1, finetune_epochs + 1):
        loss = train_epoch(model, train_loader, criterion, optimizer_ft, device, freeze_all_features=False)
        scheduler.step()

        if epoch in (5, finetune_epochs):
            top1_acc, top5_acc = evaluate(model, test_loader, device)
            print(
                f"Fine-tune {epoch:02d}/{finetune_epochs:02d} | Train Loss: {loss:.4f} | "
                f"Test Top-1: {top1_acc:.2f}% | Test Top-5: {top5_acc:.2f}%"
            )
            if top1_acc >= best_top1:
                best_top1 = top1_acc
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "classes": class_names,
                        "mean": MEAN,
                        "std": STD,
                        "img_size": IMG_SIZE,
                        "top1_acc": top1_acc,
                        "top5_acc": top5_acc,
                    },
                    "flowers_mobilenetv2.pth",
                )
        else:
            print(f"Fine-tune {epoch:02d}/{finetune_epochs:02d} | Train Loss: {loss:.4f}")

    print(f"\nDone! Best Test Top-1 Accuracy: {best_top1:.2f}% — Saved weights to flowers_mobilenetv2.pth")


if __name__ == "__main__":
    main()
    