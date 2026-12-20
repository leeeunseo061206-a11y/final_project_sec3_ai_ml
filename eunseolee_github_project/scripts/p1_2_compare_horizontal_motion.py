# scripts/p1_2_compare_horizontal_motion.py
# 실험 1의 비교 조건을 확장하여 수평 이동 가중치에 따른 분류 성능 비교

import argparse
from datetime import datetime
from pathlib import Path
import json

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import p2_create_dataset as p2
from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE
from p3_analyze_baseline import run_epoch, save_csv, plt

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Attack", "Defense", "Dodge", "Move"]
SCALE = 2.0
SCALES = (0.0, 1.0, 2.0, 3.0)


def apply_root_motion(seq, image_xy, scale=SCALE):
    # 영상 첫 프레임 대비 골반 중심의 수평 변위를 화면 너비에 대한 비율로 계산
    hip_x = (image_xy[:, 23, 0] + image_xy[:, 24, 0]) / 2
    root_x = hip_x - hip_x[0]
    moved = seq.astype(np.float64, copy=True)

    # 모든 관절의 X 좌표에 동일한 변위 반영
    moved[:, :, 0] += scale * root_x[:, None]
    return moved


def prepare(scales):
    # P2와 동일한 시드로 영상 분할
    rng = np.random.default_rng(p2.SEED)
    names = json.loads((p2.OUTPUT_DIR / "labels.json").read_text(encoding="utf-8"))
    if names != dict(zip(CLASSES, range(4))):
        raise ValueError("Check labels.json")
    parts = {split: {scale: [] for scale in scales} for split in ("train", "val")}
    targets = {"train": [], "val": []}
    manifest = []
    for action in CLASSES:
        paths = sorted((p2.INPUT_DIR / action).glob("*.npz"))
        train, val = p2.split_video_paths(paths, rng)
        for split, files in [("train", train), ("val", val)]:
            for path in files:
                seq = p2.load_raw_keypoints(path)
                with np.load(path) as data:
                    if "image_xy" not in data:
                        raise ValueError(f"{path.name}: image_xy missing; check p1 output")
                    xy = data["image_xy"].astype(np.float64)
                if xy.shape != (len(seq), 33, 2) or not np.isfinite(xy).all():
                    raise ValueError(f"Check image_xy: {path.name}")
                clips = p2.create_sequences(seq)
                parts[split][0.0].extend(clips)
                for scale in scales[1:]:
                    moved = apply_root_motion(seq, xy, scale)
                    parts[split][scale].extend(p2.create_sequences(moved))
                targets[split].extend([names[action]] * len(clips))
                manifest.append(dict(split=split, action=action, video=path.name,
                                     sequences=len(clips)))
    datasets = {scale: {} for scale in scales}
    for split, inputs in parts.items():
        raw = np.asarray(inputs[0.0], dtype=np.float32)
        y = np.asarray(targets[split], dtype=np.int64)

        # 기존 P2 데이터와 Baseline의 입력 및 라벨 비교
        for key, array in [("X", raw), ("y", y)]:
            if not np.array_equal(np.load(p2.OUTPUT_DIR / f"{key}_{split}.npy"), array):
                raise ValueError(f"{key}_{split} differs from p2. Check files before comparing.")
        if set(y.tolist()) != set(range(4)):
            raise ValueError(f"Missing class: {split}")

        for scale in scales:
            x = np.asarray(inputs[scale], dtype=np.float32)
            if x.shape != raw.shape or not np.isfinite(x).all():
                raise ValueError(f"Invalid input: {split}, scale={scale}")
            datasets[scale][split] = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
        print(f"{split}: {len(y)} sequences, matched p2")
    return datasets, manifest


def train(name, data, device, out):
    torch.manual_seed(42)
    train_loader = DataLoader(data["train"], batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(data["val"], batch_size=BATCH_SIZE)
    model = ActionMLP(num_classes=4).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    rows, best = [], -1
    x, y = data["val"].tensors
    y = y.numpy()
    for epoch in range(1, EPOCHS + 1):
        loss, acc = run_epoch(model, train_loader, criterion, device, optimizer)
        vl, va = run_epoch(model, val_loader, criterion, device)
        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(batch.to(device)).argmax(1).cpu()
                              for batch in x.split(BATCH_SIZE)]).numpy()

        # 검증 혼동 행렬의 행은 실제 클래스, 열은 예측 클래스
        cm = np.zeros((4, 4), dtype=int)
        np.add.at(cm, (y, pred), 1)
        row = dict(epoch=epoch, train_loss=loss, train_pct=100 * acc,
                   val_loss=vl, val_pct=100 * va, move_to_dodge=int(cm[3, 2]))
        for i, action in enumerate(CLASSES):
            row[action + "_recall_pct"] = 100 * cm[i, i] / cm[i].sum()
        rows.append(row)
        if va > best:
            best = va
            best_epoch = epoch
            torch.save(model.state_dict(), out / f"{name}_best.pth")
            np.savetxt(out / f"{name}_best_matrix.csv", cm, fmt="%d", delimiter=",")
        print(f"{name} {epoch:02d}/{EPOCHS} | Val {va:.2%} | Move to Dodge {cm[3, 2]}/{cm[3].sum()}")
    save_csv(out / f"{name}_history.csv", rows)
    np.savetxt(out / f"{name}_final_matrix.csv", cm, fmt="%d", delimiter=",")

    # 마지막 10개 Epoch의 검증 성능 요약
    tail = rows[-10:]
    scores = [r["val_pct"] for r in tail]
    summary = dict(model=name, best_pct=100 * best, best_epoch=best_epoch,
                   final_pct=100 * va, mean_last10_pct=np.mean(scores),
                   sd_last10_pp=np.std(scores),
                   move_recall_last10_pct=np.mean([r["Move_recall_pct"] for r in tail]),
                   mean_move_to_dodge_last10=np.mean([r["move_to_dodge"] for r in tail]),
                   final_move_to_dodge=int(cm[3, 2]), move_total=int(cm[3].sum()))
    for action in CLASSES:
        key = action + "_recall_pct"
        summary[action + "_mean_recall_pct"] = np.mean([r[key] for r in tail])
    summary["final_move_recall_pct"] = rows[-1]["Move_recall_pct"]
    summary["mean_val_loss_last10"] = np.mean([r["val_loss"] for r in tail])
    return rows, summary


def plot_results(histories, summaries, out):
    colors = {0.0: "#225685", 1.0: "#13816f", 2.0: "#bf4e1a", 3.0: "#8352a0"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, key, title in zip(axes, ["val_pct", "Move_recall_pct"],
                              ["Validation accuracy (%)", "Move recall (%)"]):
        ax.axvspan(21, 30, color="#eef3fa")
        for scale, rows in histories.items():
            label = "Baseline (0.0)" if scale == 0 else f"MoveX {scale:.1f}"
            ax.plot(range(1, EPOCHS + 1), [r[key] for r in rows],
                    label=label, color=colors[scale], linewidth=1.7, marker=".", markersize=5)
        ax.set(title=title, xlabel="Epoch", xlim=(1, 30), ylim=(-3, 104))
        ax.grid(axis="y", alpha=.25)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.19), ncol=2, frameon=False)
    fig.savefig(out / "comparison.png", dpi=200)
    plt.close(fig)

    # 마지막 10 Epoch의 평균 성능 및 변동 비교
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    metrics = [("mean_last10_pct", "Mean validation accuracy (%)"),
               ("move_recall_last10_pct", "Mean Move recall (%)"),
               ("sd_last10_pp", "Validation accuracy SD (pp)")]
    for ax, (key, title) in zip(axes, metrics):
        values = [s[key] for s in summaries]
        bars = ax.bar([str(s["scale"]) for s in summaries], values,
                      color=[colors[s["scale"]] for s in summaries], width=.65)
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set(title=title, xlabel="Scale", ylim=(0, max(1, max(values) * 1.17)))
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    fig.suptitle("Validation results  /  Epochs 21–30", weight="bold")
    fig.savefig(out / "last10.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=int, choices=[1, 2], default=2)
    experiment = parser.parse_args().experiment
    scales = (0.0, SCALE) if experiment == 1 else SCALES

    if (EPOCHS, BATCH_SIZE, LEARNING_RATE, p2.SEED, p2.SEQ_LENGTH, p2.STRIDE) != (30, 16, 0.001, 42, 30, 15):
        raise ValueError("Check original p2 and p3 parameters")
    datasets, manifest = prepare(scales)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = ROOT / "results" / f"experiment{experiment}" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    save_csv(out / "split.csv", manifest)

    histories, summaries = {}, []
    for scale, data in datasets.items():
        name = "Baseline" if scale == 0 else f"MoveX_{scale:.1f}"
        if experiment == 1 and scale == SCALE:
            name = "MoveX"
        rows, summary = train(name, data, device, out)
        histories[scale] = rows
        summaries.append({"scale": scale, **summary})
    save_csv(out / "summary.csv", summaries)
    plot_results(histories, summaries, out)
    
    lines = [f"[Experiment {experiment}] Validation | Seed 42 | Device {device}",
             "Scale   Best (epoch)     Final    Mean acc      SD     Move recall    Move->Dodge"]
    for s in summaries:
        lines.append(
            f"{s['scale']:5.1f}  {s['best_pct']:6.2f}% ({s['best_epoch']:02d})  "
            f"{s['final_pct']:7.2f}%  {s['mean_last10_pct']:8.2f}%  "
            f"{s['sd_last10_pp']:5.2f} pp  {s['move_recall_last10_pct']:8.2f}%"
            f"       {s['mean_move_to_dodge_last10']:5.2f}"
        )
    lines.append("Mean acc, SD, Move recall and Move->Dodge (count/epoch): epochs 21-30")
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, "\nSaved:", out)


if __name__ == "__main__":
    main()
