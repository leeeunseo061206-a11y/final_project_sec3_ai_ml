# scripts/p3_analyze_baseline.py
# 기존 Baseline MLP의 학습 과정과 클래스별 분류 성능을 분석하기 위해 추가
# Epoch별 정확도 및 손실 그래프, 혼동 행렬 생성 및 학습 안정성 분석

import csv
import json
import shutil
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from p3_train_mlp import ActionMLP, ROOT, DATA_DIR, MODEL_DIR, BATCH_SIZE, EPOCHS, LEARNING_RATE

SEED = 42
LAST = 10


def load_split(split):
    x = np.load(DATA_DIR / f"X_{split}.npy")
    y = np.load(DATA_DIR / f"y_{split}.npy")
    if (x.ndim != 3 or x.shape[1:] != (30, 99) or y.shape != (len(x),)
            or set(y.tolist()) != set(range(4)) or not np.isfinite(x).all()):
        raise ValueError(f"Check p2 dataset: {split}")
    return TensorDataset(torch.tensor(x, dtype=torch.float32),
                         torch.tensor(y, dtype=torch.long))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
    return total_loss / len(loader.dataset), correct / len(loader.dataset)



def plot_history(rows, out):
    epochs = [r["epoch"] for r in rows]
    for key, scale, title in [("acc", 100, "Accuracy (%)"), ("loss", 1, "Cross-entropy loss")]:
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for split, label, color in [("train", "Training", "#146199"), ("val", "Validation", "#c84b18")]:
            ax.plot(epochs, [r[split+"_"+key]*scale for r in rows], label=label,
                    color=color, marker="o", markersize=3, linewidth=2)
        ax.set(xlabel="Epoch", ylabel=title, xlim=(1, EPOCHS))
        ax.set_title("Baseline MLP  /  " + title, loc="left", weight="bold")
        ax.grid(axis="y", alpha=.24)
        ax.legend(frameon=False)
        fig.savefig(out / ("accuracy.png" if key == "acc" else "loss.png"), dpi=180)
        plt.close(fig)


def confusion(model, val_set, labels, device, out, name):
    model.eval()
    x, y = val_set.tensors
    with torch.no_grad():
        pred = model(x.to(device)).argmax(1).cpu().numpy()
    cm = np.zeros((4, 4), dtype=int)
    np.add.at(cm, (y.numpy(), pred), 1)
    fig, ax = plt.subplots(figsize=(5, 4.4), layout="constrained")
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
    ax.set_xticks(range(4), labels)
    ax.set_yticks(range(4), labels)
    ax.set(xlabel="Predicted", ylabel="Actual", title=name.replace("_"," ") + " | Validation sequences")
    for (i,j), n in np.ndenumerate(cm):
        ax.text(j,i,str(n),ha="center",va="center",fontsize=14,
                color="white" if n > cm.max()*.55 else "#172435")
    fig.savefig(out / f"{name}.png", dpi=180)
    plt.close(fig)
    return cm


def main():
    labels = ["Attack", "Defense", "Dodge", "Move"]
    if json.loads((DATA_DIR / "labels.json").read_text(encoding="utf-8")) != dict(zip(labels,range(4))):
        raise ValueError("Check labels.json")
    if (BATCH_SIZE, EPOCHS, LEARNING_RATE) != (16, 30, 0.001):
        raise ValueError("Check p3_train_mlp.py settings")
    train_set, val_set = load_split("train"), load_split("val")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    original = MODEL_DIR / "best_mlp.pth"
    if not original.is_file():
        raise FileNotFoundError(original)
    out = ROOT / "results" / "baseline" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    shutil.copy2(original, out / "original_best_mlp.pth")
    print(f"Device: {device} | Train: {len(train_set)} | Validation: {len(val_set)}")
    # 저장된 원본 모델을 먼저 평가하고, 재실행 기록과 구분
    model = ActionMLP(num_classes=4).to(device)
    model.load_state_dict(torch.load(original, map_location=device, weights_only=True))
    saved = confusion(model, val_set, labels, device, out, "Original_best")
    torch.manual_seed(SEED)
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)
    model = ActionMLP(num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    history = []
    best = -1.0
    for epoch in range(1, EPOCHS + 1):
        loss, acc = run_epoch(model, train_loader, criterion, device, optimizer)
        vl, va = run_epoch(model, val_loader, criterion, device)
        history.append(dict(epoch=epoch, train_loss=loss, train_acc=acc, val_loss=vl, val_acc=va))
        print(f"{epoch:02}/{EPOCHS} | Train {acc:.2%} | Val {va:.2%} | Val loss {vl:.4f}")
        if va > best:
            best, best_epoch = va, epoch
            torch.save(model.state_dict(), out / "rerun_best.pth")
    save_csv(out / "history.csv", history)
    plot_history(history, out)
    final = confusion(model, val_set, labels, device, out, "Rerun_final")
    last = [r["val_acc"] for r in history[-LAST:]]
    lines = ["[Baseline Results]", f"Original saved model: {saved.trace()}/{saved.sum()} ({saved.trace()/saved.sum():.2%})",
             f"Rerun best: {best:.2%} (epoch {best_epoch})", f"Rerun final: {va:.2%}",
             f"Epochs 21-30: mean {np.mean(last):.2%}, SD {np.std(last)*100:.2f} pp",
             "Validation counts: correct / total (original best | rerun final)"]
    for i,label in enumerate(labels):
        lines.append(f"{label}: {saved[i,i]}/{saved[i].sum()} | {final[i,i]}/{final[i].sum()}")
    summary = "\n".join(lines)
    (out / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print("Saved:",out)


if __name__ == "__main__":
    main()
