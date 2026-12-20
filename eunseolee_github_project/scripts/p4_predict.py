# scripts/p4_predict.py
# 기존 P4의 영상별 예측과 PoseViser 재생 기능을 테스트 영상에 적용
# 영상 전체와 구간별 예측을 비교하고 데모 영상 및 캡처 저장

import argparse
import json
import pandas as pd
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 16쪽 평가와 같은 모델 및 입력 처리를 사용해 예측 결과를 일치시킨다.
from p4_evaluate_test import CLASSES, TEST_DIR, MODELS, load_model, prepare_video, predict
from p1_2_compare_horizontal_motion import apply_root_motion
from p2_create_dataset import SEQ_LENGTH, STRIDE

MODEL = "MoveX_2.0"
VIDEO_DIR = ROOT / "data" / "test_videos"


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    output: Unity-compatible CSV
    """
    rows = []

    T, n_bones, _ = motion.shape

    for t in range(T):
        for b in range(n_bones):
            x, y, z = motion[t, b]
            rows.append([t, b, x, y, z, 1.0])
            
    df = pd.DataFrame(
        rows,
        columns=[
            "frame", "landmark",
            "x", "y", "z", "visibility"
        ]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Unity CSV saved: {output_path}")


def classify(path, model):
    seq, xy, frames, fps = prepare_video(path)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"Check fps: {path.name}")
    # 학습과 동일하게 수평 이동을 반영한 뒤 30프레임씩 15프레임 간격으로 예측한다.
    # 기존 P4처럼 구간별 클래스 확률을 평균하여 영상 전체의 예측을 결정한다.
    probs = predict(model, seq, xy, MODELS[MODEL])
    starts = np.arange(len(probs)) * STRIDE
    ends = starts + SEQ_LENGTH - 1
    # 중복 구간에서는 현재 프레임과 중심이 가장 가까운 구간 선택
    centers = (frames[starts] + frames[ends]) / 2
    boundaries = (centers[:-1] + centers[1:]) / 2
    # 아래 좌표 보정은 3D 화면용이다. Unity에는 원래 관절 좌표를 저장한다.
    motion = apply_root_motion(seq, xy, MODELS[MODEL])
    motion[:, :, 1] -= motion[:, :, 1].min()
    with np.load(path) as data:
        total = int(data["frame_count"].item()) if "frame_count" in data else None
    return dict(total=total, midpoints=set(frames[starts + SEQ_LENGTH // 2]), path=path, actual=path.parent.name, frames=frames, fps=fps,
                raw=seq, motion=motion, probs=probs, avg=probs.mean(axis=0),
                starts=frames[starts], ends=frames[ends], boundaries=boundaries)


def label(scores):
    return f"{CLASSES[int(scores.argmax())]}  {scores.max():.2%}"


def current(item, frame):
    index = int(np.searchsorted(item["boundaries"], frame))
    a, b = item["starts"][index], item["ends"][index]
    if frame < a or frame > b:
        return "No window", "", None
    scores = item["probs"][index]
    correct = CLASSES[int(scores.argmax())] == item["actual"]
    return label(scores), f"Frames {a}-{b}", correct


def viewer(items):
    from utils.viser_test import PoseViser

    from contextlib import redirect_stdout
    from io import StringIO

    # 제공된 코드의 고정 주소 대신 실제 서버 주소만 표시
    with redirect_stdout(StringIO()):
        vis = PoseViser()
    server = vis.server
    server.scene.set_up_direction("+y")
    print(f"Browser: http://localhost:{server.get_port()}", flush=True)
    gui = server.gui
    # 파일 경로를 매번 수정하지 않고 같은 화면에서 성공 및 실패 사례를 비교한다.
    menu = gui.add_dropdown("Test video", options=list(items), initial_value=next(iter(items)))
    play = gui.add_checkbox("Play", initial_value=True)
    slider = gui.add_slider("Position (%)", min=0, max=100, step=1, initial_value=0)
    # 영상 전체 결과만으로 확인하기 어려운 짧은 오분류 구간을 표시한다.
    fields = [gui.add_text(key, initial_value="", disabled=True) for key in
              ["Actual", "Video prediction", "Window prediction", "Window", "Window result"]]

    @server.on_client_connect
    def set_camera(client):
        client.camera.position = (0.0, 1.1, 3.1)
        client.camera.look_at = (0.0, 0.95, 0.0)
        
    last = None
    index = 0
    try:
        while True:
            key = menu.value
            item = items[key]
            n = len(item["frames"])
            if key != last:
                last, index, slider.value = key, 0, 0
            if play.value:
                slider.value = round(100 * index / (n - 1))
            else:
                index = round(slider.value * (n - 1) / 100)
            value, span, correct = current(item, item["frames"][index])
            result = {True: "Correct", False: "Error", None: "-"}[correct]
            values = [item["actual"], label(item["avg"]), value, span, result]
            with server.atomic():
                vis._update_frame(item["motion"][index])
                for field, text in zip(fields, values):
                    if field.value != text:
                        field.value = text
            if play.value:
                index = (index + 1) % n
            time.sleep(1 / item["fps"])
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


def video_file(item):
    folder = VIDEO_DIR / item["actual"]
    matches = [p for p in folder.glob("*") if p.stem == item["path"].stem
               and p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm")]
    if len(matches) != 1:
        raise FileNotFoundError(f"Check original video: {folder / item['path'].stem}")
    return matches[0]


def draw(cv, frame, item, number):
    height, width = frame.shape[:2]
    ratio = min(840 / width, 720 / height)
    w, h = round(width * ratio), round(height * ratio)
    canvas = np.full((720, 1280, 3), (37, 25, 15), np.uint8)
    left, top = (840 - w) // 2, (720 - h) // 2
    canvas[top:top+h, left:left+w] = cv.resize(frame, (w, h))
    value, span, correct = current(item, number)
    white, muted = (255, 255, 255), (214, 189, 160)
    green, red = (155, 229, 110), (95, 105, 255)
    color = {True: green, False: red, None: muted}[correct]

    def put(text, y, size, ink=white, weight=1):
        cv.putText(canvas, text, (865, y), cv.FONT_HERSHEY_SIMPLEX,
                   size, ink, weight, cv.LINE_AA)

    put("MoveX 2.0", 65, 1.0, white, 2)
    put(item["path"].stem, 105, .63, muted)
    put("ACTUAL", 181, .62, muted)
    put(item["actual"], 226, 1.08, white, 2)
    put("VIDEO PREDICTION", 305, .62, muted)
    ok = CLASSES[int(item["avg"].argmax())] == item["actual"]
    put(label(item["avg"]), 348, .88, green if ok else red, 2)
    put("WINDOW PREDICTION", 431, .62, muted)
    put(value, 476, .88, color, 2)
    put(span, 519, .62, muted)
    put({True: "CORRECT", False: "ERROR", None: "-"}[correct], 586, .95, color, 2)
    put(f"{number / item['fps']:.2f} s", 669, .7, muted)
    return canvas


# 원본 영상이 있는 PC에서만 --demo 옵션으로 제출용 영상과 보고서 캡처를 만든다.
def export_demo(items):
    import cv2 as cv
    sources = [(item, video_file(item)) for item in items.values()]
    out = ROOT / "results" / "demo" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    target = out / "demo.mp4"
    writer = cv.VideoWriter(str(target), cv.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    if not writer.isOpened():
        raise RuntimeError("Cannot open MP4 writer")
    count = 0
    try:
        for item, path in sources:
            print("Export:", path.name, flush=True)
            cap = cv.VideoCapture(str(path))
            saved = set()
            try:
                fps = item["fps"]
                if not cap.isOpened() or abs(cap.get(cv.CAP_PROP_FPS) - fps) > .1:
                    raise ValueError(f"Check source video and fps: {path}")
                n = 0
                while True:
                    success, frame = cap.read()
                    if not success:
                        break
                    canvas = draw(cv, frame, item, n)
                    for _ in range(round((n + 1) * 30 / fps) - round(n * 30 / fps)):
                        writer.write(canvas)
                        count += 1
                    if n in item["midpoints"]:
                        ok = current(item, n)[2]
                        if ok is not None and ok not in saved:
                            tag = "correct" if ok else "error"
                            cv.imencode(".png", canvas)[1].tofile(str(out / f"{path.stem}_{tag}_{n}.png"))
                            saved.add(ok)
                    n += 1
                if n <= item["frames"][-1] or (item["total"] is not None and n != item["total"]):
                    raise ValueError(f"Video and keypoints differ: {path.name}")
            finally:
                cap.release()
    finally:
        writer.release()
    print(f"Saved: {target} ({count / 30:.1f} seconds, no audio)")
    if not 60 <= count / 30 <= 180:
        print("Check demo length before submission (60-180 seconds).")
        

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", help="Experiment 2 folder relative to project root")
    parser.add_argument("--demo", action="store_true", help="Export local test videos to MP4")
    args = parser.parse_args()
    # 실험을 다시 실행해도 16쪽 평가에 사용한 모델이 자동으로 바뀌지 않도록 지정한다.
    run = ROOT / (args.run or "results/experiment2/20261219_231459_787658")
    model_path = run / f"{MODEL}_best.pth"
    if not model_path.is_file():
        raise FileNotFoundError(f"Check {model_path} or set --run results/experiment2/FOLDER")
    # 실제 분류 순서가 다르면 잘못된 행동명이 표시될 수 있으므로 확인한다.
    label_path = ROOT / "data" / "dataset" / "labels.json"
    labels = json.loads(label_path.read_text(encoding="utf-8"))
    if labels != {name: i for i, name in enumerate(CLASSES)}:
        raise ValueError("Check labels.json and class order")
    print("Model folder:", run.name)
    model = load_model(model_path)
    items = {}
    for action in CLASSES:
        for path in sorted((TEST_DIR / action).glob("*.npz")):
            key = f"{action}/{path.stem}"
            item = classify(path, model)
            items[key] = item
            print(key, "|", label(item["avg"]))
            print("Prediction probabilities:", " ".join(
                f"{name}={p:.4f}" for name, p in zip(CLASSES, item["avg"])))
            if not args.demo:
                # 기존 P4의 Unity CSV 저장 형식과 파일명 규칙을 유지한다.
                predicted_label = CLASSES[int(item["avg"].argmax())]
                output_path = ROOT / "data" / "output" / f"{path.stem}_{predicted_label}.csv"
                export_unity_csv(item["raw"], output_path)
    if not items:
        raise FileNotFoundError(TEST_DIR)
    hits = sum(CLASSES[int(v["avg"].argmax())] == v["actual"] for v in items.values())
    print(f"Test videos: {len(items)} | Correct: {hits}/{len(items)} ({hits/len(items):.2%})")
    if args.demo:
        export_demo(items)
    else:
        viewer(items)
        

if __name__ == "__main__":
    main()
                 