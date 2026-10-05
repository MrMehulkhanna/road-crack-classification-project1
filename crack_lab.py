"""
Road Crack Classification (UCS668, Lab 3)
Mehul Khanna, 102323034

One file that does every Lab 3 task:
  a) load the dataset and split it into train/test (it has no ready-made split)
  b) train a small CNN from scratch (last layer changed to 2 classes)
  c) change the number of epochs and watch the result
  d) transfer learning with VGG16 and ResNet18 (frozen backbone, new last layer)
  e) fine-tune the whole network for a few epochs

Run:   python crack_lab.py            (all experiments)
       python crack_lab.py scratch    (only one experiment)
"""
import json
import sys
import time

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import models, transforms
from torchvision.datasets import ImageFolder

DATA_DIR = "data"            # data/Negative/*.jpg and data/Positive/*.jpg
RESULTS = "results/results.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 0
BATCH_SIZE = 16
TEST_FRACTION = 0.2


# ---------------------------------------------------------------- 1. DATA (task a)
def get_loaders(image_size):
    """Return (train_loader, test_loader, class_names) for a given input size."""
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),                                  # pixels -> [0, 1]
        transforms.Normalize([0.485, 0.456, 0.406],             # ImageNet mean
                             [0.229, 0.224, 0.225]),            # ImageNet std
    ])
    full = ImageFolder(DATA_DIR, transform=transform)           # folder name = label

    # The dataset has no train/test folders, so we split it ourselves.
    # Fixed seed -> the 32x32 and 224x224 loaders get the SAME test images.
    order = torch.randperm(len(full), generator=torch.Generator().manual_seed(SEED))
    n_test = int(TEST_FRACTION * len(full))
    test_set = Subset(full, order[:n_test].tolist())
    train_set = Subset(full, order[n_test:].tolist())

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, test_loader, full.classes


# ---------------------------------------------------------------- 2. MODELS
class SimpleCNN(nn.Module):
    """Small CNN trained from scratch on 32x32 images (task b).

    Shapes:  3x32x32 -conv3-> 32x30x30 -pool2-> 32x15x15 -conv3-> 64x13x13
             -flatten-> 10816 -> 1024 -> 128 -> 2
    """
    def __init__(self, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 13 * 13, 1024), nn.ReLU(),
            nn.Linear(1024, 128), nn.ReLU(),
            nn.Linear(128, num_classes),          # changed: 2 classes, not 10
        )

    def forward(self, x):
        return self.net(x)


def vgg16_transfer(num_classes=2):
    """Pretrained VGG16, all layers frozen, new last layer (task d-i)."""
    model = models.vgg16(weights=models.VGG16_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False                          # freeze
    model.classifier[6] = nn.Linear(4096, num_classes)   # new layer is trainable
    return model


def resnet18_transfer(num_classes=2):
    """Pretrained ResNet18, all layers frozen, new last layer (task d-ii)."""
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    for p in model.parameters():
        p.requires_grad = False
    model.fc = nn.Linear(512, num_classes)
    return model


def unfreeze(model):
    """Make every layer trainable again, for fine-tuning (task e)."""
    for p in model.parameters():
        p.requires_grad = True
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


# ---------------------------------------------------------------- 3. TRAIN + TEST
def evaluate(model, loader):
    """Accuracy and 2x2 confusion matrix [true][predicted] on a loader."""
    model.eval()                                  # dropout off, BatchNorm frozen
    confusion = [[0, 0], [0, 0]]
    with torch.no_grad():                         # no gradients needed to test
        for images, labels in loader:
            preds = model(images.to(DEVICE)).argmax(dim=1).cpu()
            for t, p in zip(labels.tolist(), preds.tolist()):
                confusion[t][p] += 1
    correct = confusion[0][0] + confusion[1][1]
    return 100.0 * correct / len(loader.dataset), confusion


def train_and_test(model, train_loader, test_loader, epochs, lr=1e-3):
    """The standard loop: forward -> loss -> backward -> update, once per batch."""
    model.to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()                 # 1. clear old gradients
            outputs = model(images)               # 2. forward pass (logits)
            loss = criterion(outputs, labels)     # 3. how wrong are we?
            loss.backward()                       # 4. gradients by backprop
            optimizer.step()                      # 5. update the weights
            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)
        test_acc, confusion = evaluate(model, test_loader)
        history.append({"epoch": epoch + 1, "loss": avg_loss, "test_acc": test_acc})
        print(f"  epoch {epoch + 1}/{epochs}  loss {avg_loss:.4f}  test acc {test_acc:.2f}%")
    return history, confusion


# ---------------------------------------------------------------- 4. EXPERIMENTS
def run(name, model, size, epochs, lr=1e-3):
    train_loader, test_loader, classes = get_loaders(size)
    trainable, total = count_params(model)
    print(f"\n== {name}: {trainable:,} of {total:,} parameters trainable, {epochs} epochs, lr {lr}")
    start = time.time()
    history, confusion = train_and_test(model, train_loader, test_loader, epochs, lr)
    return {
        "image_size": size, "epochs": epochs, "lr": lr,
        "trainable_params": trainable, "total_params": total,
        "history": history, "final_test_acc": history[-1]["test_acc"],
        "confusion": confusion, "classes": classes,
        "train_images": len(train_loader.dataset), "test_images": len(test_loader.dataset),
        "seconds": round(time.time() - start, 1), "device": DEVICE,
    }


def main(which):
    torch.manual_seed(SEED)
    try:
        results = json.load(open(RESULTS))
    except FileNotFoundError:
        results = {}

    def save(name, result):
        results[name] = result
        json.dump(results, open(RESULTS, "w"), indent=2)

    # b + c: from scratch, 10 epochs, test accuracy logged after every epoch
    if which in ("all", "scratch"):
        save("scratch", run("scratch", SimpleCNN(), 32, epochs=10))

    # d: transfer learning (frozen), then e: unfreeze and fine-tune the same model
    for arch, build in (("vgg16", vgg16_transfer), ("resnet18", resnet18_transfer)):
        if which not in ("all", arch):
            continue
        model = build()
        save(f"{arch}_transfer", run(f"{arch}_transfer", model, 224, epochs=3))
        frozen_state = {k: v.clone() for k, v in model.state_dict().items()}

        # e) as the lab says: same loop, same lr, whole network trainable
        save(f"{arch}_finetune", run(f"{arch}_finetune", unfreeze(model), 224, epochs=3))

        # extra run (not in the lab sheet): smaller lr, which is usual for fine-tuning
        model.load_state_dict(frozen_state)
        save(f"{arch}_finetune_lr1e-4",
             run(f"{arch}_finetune_lr1e-4", unfreeze(model), 224, epochs=3, lr=1e-4))
        if arch == "resnet18":                     # small (45 MB) model kept for predict.py
            torch.save(model.state_dict(), "results/resnet18_finetuned.pt")
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
