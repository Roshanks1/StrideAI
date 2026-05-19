import cv2
import mediapipe as mp
import pandas as pd
from pathlib import Path

# -----------------------------
# Paths
# -----------------------------
INPUT_VIDEO = Path("cv/input_videos/test_walk.mov")
OUTPUT_VIDEO = Path("cv/output_videos/test_walk_annotated.mp4")
OUTPUT_CSV = Path("cv/landmark_data/test_walk_landmarks.csv")

OUTPUT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

# -----------------------------
# MediaPipe setup
# -----------------------------
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# Video setup
# -----------------------------
cap = cv2.VideoCapture(str(INPUT_VIDEO))

if not cap.isOpened():
    raise FileNotFoundError(f"Could not open video: {INPUT_VIDEO}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, fps, (width, height))

landmark_rows = []
frame_num = 0

# -----------------------------
# Process video
# -----------------------------
while True:
    ret, frame = cap.read()

    if not ret:
        break

    timestamp = frame_num / fps

    # OpenCV uses BGR, MediaPipe uses RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = pose.process(rgb_frame)

    if results.pose_landmarks:
        # Draw skeleton on frame
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS
        )

        # Save landmarks
        for landmark_id, landmark in enumerate(results.pose_landmarks.landmark):
            landmark_name = mp_pose.PoseLandmark(landmark_id).name

            landmark_rows.append({
                "frame": frame_num,
                "timestamp": timestamp,
                "landmark_id": landmark_id,
                "landmark_name": landmark_name,
                "x": landmark.x,
                "y": landmark.y,
                "z": landmark.z,
                "visibility": landmark.visibility
            })

    out.write(frame)
    frame_num += 1

# -----------------------------
# Save everything
# -----------------------------
cap.release()
out.release()
pose.close()

df = pd.DataFrame(landmark_rows)
df.to_csv(OUTPUT_CSV, index=False)

print("Pose extraction complete.")
print(f"Annotated video saved to: {OUTPUT_VIDEO}")
print(f"Landmark CSV saved to: {OUTPUT_CSV}")
print(f"Total frames processed: {frame_num}")
print(f"Total landmark rows saved: {len(landmark_rows)}")