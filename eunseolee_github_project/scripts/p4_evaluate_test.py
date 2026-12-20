# scripts/p4_evaluate_test.py
# 동일한 테스트 영상에서 Baseline과 MoveX 2.0의 분류 성능 비교
# 영상별 예측 결과와 오분류 구간을 저장하여 실패 사례 분석에 활용

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import p2_create_dataset as p2
from p1_2_compare_horizontal_motion import apply_root_motion
from p3_train_mlp import ActionMLP

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "data" / "test_keypoints"
CLASSES = ["Attack", "Defense", "Dodge", "Move"]
MODELS = {"Baseline": 0.0, "MoveX_2.0": 2.0}
EXPECTED = [6, 8, 4, 4]


def find_run(folder):
    base = ROOT / "results" / "experiment2"
    candidates = [ROOT / folder] if folder else sorted(base.glob("*"), reverse=True)
    for path in candidates:
        if all((path / f"{name}_best.pth").is_file() for name in MODELS):
            return path
    raise FileNotFoundError("Check results/experiment2 for Baseline_best.pth and MoveX_2.0_best.pth")


def load_model(path):
    model = ActionMLP(num_classes=len(CLASSES))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    model.eval()
    return model


def prepare_video(path):
    seq = p2.load_raw_keypoints(path)
    with np.load(path) as data:
        xy = data["image_xy"].astype(np.float64)
        frames = np.unique(data["data"][:, 0]).astype(int)
        fps = float(data["fps"].item()) if "fps" in data else 0
    if len(seq) < p2.SEQ_LENGTH:
        raise ValueError(f"{path.name}: fewer than 30 detected frames")
    if xy.shape != (len(seq), 33, 2) or not np.isfinite(xy).all():
        raise ValueError(f"{path.name}: check image_xy")
    return seq, xy, frames, fps


def predict(model, seq, xy, scale):
    # 영상 전체의 첫 프레임을 기준으로 변위를 계산한 후 시퀀스 생성
    motion = apply_root_motion(seq, xy, scale) if scale else seq
    clips = np.asarray(p2.create_sequences(motion), dtype=np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(clips))
        probs = torch.softmax(logits, dim=1).numpy()
    if not np.isfinite(probs).all():
        raise ValueError("Invalid class probabilities")
    return probs


def record(path, actual, name, probs, frames, fps, videos, windows):
    # 기존 P4와 동일하게 구간별 클래스 확률의 평균으로 영상 라벨 결정
    avg = probs.mean(axis=0)
    for index, scores in enumerate(probs):
        start = index * p2.STRIDE
        first = int(frames[start])
        last = int(frames[start + p2.SEQ_LENGTH - 1])
        windows.append(make_row(path, actual, name, scores,
                                start_frame=first, end_frame=last,
                                start_sec=round(first / fps, 3) if fps > 0 else "",
                                end_sec=round((last + 1) / fps, 3) if fps > 0 else ""))
    videos.append(make_row(path, actual, name, avg, sequences=len(probs)))


def make_row(path, actual, name, scores, **details):
    pred = CLASSES[int(scores.argmax())]
    row = dict(model=name, video=path.name, actual=actual, predicted=pred,
               correct=int(actual == pred), confidence=float(scores.max()), **details)
    row.update({f"p_{label}": float(p) for label, p in zip(CLASSES, scores)})
    return row


def save_csv(path, rows, errors_only=False):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(r for r in rows if not errors_only or not r["correct"])


def report(rows, unit, out):
    matrices = {}
    for name in MODELS:
        cm = np.zeros((4, 4), dtype=int)
        for r in rows:
            if r["model"] == name:
                cm[CLASSES.index(r["actual"]), CLASSES.index(r["predicted"])] += 1
        matrices[name] = cm
    lines = [f"[Test {unit}]"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    limit = max(m.max() for m in matrices.values())
    for ax, (name, cm) in zip(axes, matrices.items()):
        score = f"{cm.trace()}/{cm.sum()} ({cm.trace()/cm.sum():.2%})"
        lines.append(f"{name}: {score}")
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=limit)
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), CLASSES)
        ax.set(title=f"{name.replace('_', ' ')}  |  {score}", xlabel="Predicted", ylabel="Actual")
        for (i, j), count in np.ndenumerate(cm):
            ax.text(j, i, str(count), ha="center", va="center", fontsize=15,
                    color="white" if count > .55 * limit else "#18314b")
        for i, label in enumerate(CLASSES):
            n = cm[i].sum()
            lines.append(f"  {label} recall: {cm[i,i]}/{n} ({cm[i,i]/n:.2%})")
            for j in range(4):
                if i != j and cm[i,j]:
                    lines.append(f"    {label} -> {CLASSES[j]}: {cm[i,j]}")
        np.savetxt(out / f"{name}_{unit}_matrix.csv", cm, fmt="%d", delimiter=",")
    fig.suptitle(f"Test {unit}  /  Confusion matrices", weight="bold")
    fig.savefig(out / f"{unit}_confusion.png", dpi=200)
    plt.close(fig)
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Experiment 2 folder relative to project root")
    run = find_run(parser.parse_args().run)
    labels = json.loads((p2.OUTPUT_DIR / "labels.json").read_text(encoding="utf-8-sig"))
    if labels != dict(zip(CLASSES, range(4))) or (p2.SEQ_LENGTH, p2.STRIDE) != (30, 15):
        raise ValueError("Check labels.json and P2 settings")
    files = {c: sorted((TEST_DIR / c).glob("*.npz")) for c in CLASSES}
    counts = [len(files[c]) for c in CLASSES]
    print("Model folder:", run.name)
    print("Test videos:", dict(zip(CLASSES, counts)))
    if counts != EXPECTED:
        raise ValueError(f"Check data/test_keypoints. Expected {EXPECTED}, found {counts}.")
    models = {name: load_model(run / f"{name}_best.pth") for name in MODELS}
    videos, windows = [], []
    for actual, paths in files.items():
        for path in paths:
            seq, xy, frames, fps = prepare_video(path)
            for name, model in models.items():
                probs = predict(model, seq, xy, MODELS[name])
                record(path, actual, name, probs, frames, fps, videos, windows)
            print(path.name, "|", videos[-2]["predicted"], "|", videos[-1]["predicted"])

    out = ROOT / "results" / "test" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    lines = [f"Experiment 2: {run.name}", "Class order: " + ", ".join(CLASSES)]
    for unit, rows in [("videos", videos), ("sequences", windows)]:
        save_csv(out / f"{unit}.csv", rows)
        save_csv(out / f"{unit}_errors.csv", rows, errors_only=True)
        lines.extend(report(rows, unit, out))
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text, encoding="utf-8")
    print(text, "\nSaved:", out)


if __name__ == "__main__":
    main()
