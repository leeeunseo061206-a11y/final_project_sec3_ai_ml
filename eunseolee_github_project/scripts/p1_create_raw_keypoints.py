# scripts/p1_create_raw_keypoints.py

import os
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
import hashlib
import shutil
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")

TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

BACKUP_DIR = os.path.join(ROOT, "data", "_previous_keypoints")

os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)
os.makedirs(RAW_TEST_DIR, exist_ok=True)

action_classes = ["Attack", "Defense", "Dodge", "Move"]
video_extensions = (".mp4", ".mov", ".avi", ".m4v", ".mkv", ".webm")

mp_pose = mp.solutions.pose


# 동일한 영상 파일 중복 확인
def get_file_hash(filepath):
    sha256 = hashlib.sha256()

    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


# 영상에서 관절 데이터 추출
def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data"):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Cannot open video: {video_path}")

    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    pose_rows = []
    image_xy = []

    frame_idx = 0
    detected_frames = 0

    # 영상별 Pose 모델 초기화
    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,
                dynamic_ncols=False,
                disable=True)

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            height, width = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = pose_model.process(rgb)

            if res.pose_world_landmarks and res.pose_landmarks:

                # 3D 관절 좌표 및 가시성 저장
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    pose_rows.append({
                        "frame": frame_idx,
                        "landmark": i,
                        "x": lm.x,
                        "y": -lm.y,      # Unity 좌표계에 맞춰 Y축 반전
                        "z": lm.z,
                        "visibility": lm.visibility,
                    })

                # 좌우 이동 및 높이 보정을 위한 화면상 좌표 저장
                frame_xy = [
                    [lm.x, lm.y]
                    for lm in res.pose_landmarks.landmark
                ]

                image_xy.append(frame_xy)
                detected_frames += 1

            frame_idx += 1
            pbar.update(1)

    finally:
        cap.release()
        pbar.close()
        pose_model.close()

    if frame_idx == 0:
        raise ValueError(f"No frames found: {name}")

    detection_rate = detected_frames / frame_idx * 100

    print(f"FPS: {fps:.2f}")
    print(f"Total frames: {frame_idx}")
    print(f"Detected frames: {detected_frames}")
    print(f"Detection rate: {detection_rate:.2f}%")

    if detected_frames < 30:
        raise ValueError(f"Not enough valid frames: {name}")

    if detection_rate < 90:
        print(f"Warning: Low detection rate - {name}")

    df = pd.DataFrame(pose_rows)

    os.makedirs(dir_path, exist_ok=True)

    out_path = os.path.join(dir_path, f"{name}.npz")

    np.savez(
        out_path,
        data=df.to_numpy(),
        image_xy=np.array(image_xy, dtype=np.float32),
        fps=fps,
        frame_count=frame_idx,
        detected_frames=detected_frames,
        width=width,
        height=height
    )

    print(f"Saved 3D keypoints → {out_path}")

    return frame_idx, detected_frames


# 클래스별 영상 목록 불러오기
def load_video_list(video_dir, keypoint_dir, video_hashes):
    video_list = []

    for action in action_classes:
        video_folder = os.path.join(video_dir, action)
        output_folder = os.path.join(keypoint_dir, action)

        if not os.path.isdir(video_folder):
            raise FileNotFoundError(f"Folder not found: {video_folder}")

        os.makedirs(output_folder, exist_ok=True)

        files = sorted([
            f for f in os.listdir(video_folder)
            if f.lower().endswith(video_extensions)
            and not f.startswith(".")
            and os.path.isfile(os.path.join(video_folder, f))
        ])

        print(f"{action}: {len(files)} videos")

        if len(files) == 0:
            raise ValueError(f"No videos found: {video_folder}")

        names = set()

        for file in files:
            video_path = os.path.join(video_folder, file)
            name = os.path.splitext(file)[0]

            if name.lower() in names:
                raise ValueError(f"Duplicate filename: {video_path}")

            names.add(name.lower())

            # 학습용 및 테스트용 영상 중복 검사
            file_hash = get_file_hash(video_path)

            if file_hash in video_hashes:
                raise ValueError(
                    f"Duplicate video:\n"
                    f"{video_hashes[file_hash]}\n"
                    f"{video_path}"
                )

            video_hashes[file_hash] = video_path

            video_list.append((video_path, output_folder, name))

    return video_list


# 원본 영상이 삭제된 경우 기존 관절 데이터 분리
def update_keypoints(video_list):
    current_files = {
        os.path.normcase(os.path.join(folder, f"{name}.npz"))
        for _, folder, name in video_list
    }

    for keypoint_dir in [RAW_KEYPOINT_DIR, RAW_TEST_DIR]:
        for action in action_classes:
            folder = os.path.join(keypoint_dir, action)

            for file in os.listdir(folder):
                if not file.endswith(".npz"):
                    continue

                filepath = os.path.join(folder, file)

                if os.path.normcase(filepath) not in current_files:
                    backup_folder = os.path.join(
                        BACKUP_DIR, os.path.basename(keypoint_dir), action
                    )

                    os.makedirs(backup_folder, exist_ok=True)

                    file_hash = get_file_hash(filepath)
                    backup_path = os.path.join(
                        backup_folder, f"{file_hash[:12]}_{file}"
                    )

                    shutil.move(filepath, backup_path)

                    print(f"Moved previous keypoints: {file}")


def main():
    video_hashes = {}

    print("\n[Training Videos]")
    train_videos = load_video_list(
        RAW_VIDEO_DIR, RAW_KEYPOINT_DIR, video_hashes
    )

    print("\n[Test Videos]")
    test_videos = load_video_list(
        TEST_VIDEO_DIR, RAW_TEST_DIR, video_hashes
    )

    video_list = train_videos + test_videos

    total_frames = 0
    total_detected = 0

    print(f"\nTotal videos: {len(video_list)}")

    for idx, (video_path, dir_path, name) in enumerate(video_list, 1):

        print(f"\n[{idx}/{len(video_list)}] {name}")

        frames, detected = extract_3d_keypoints(
            video_path, dir_path, name
        )

        total_frames += frames
        total_detected += detected

    update_keypoints(video_list)

    print("\n[Extraction Results]")
    print(f"Training videos: {len(train_videos)}")
    print(f"Test videos: {len(test_videos)}")
    print(f"Total frames: {total_frames}")
    print(f"Detected frames: {total_detected}")
    print(f"Detection rate: {total_detected / total_frames * 100:.2f}%")


if __name__ == "__main__":
    main()