import os
import warnings
import torch
import cv2
import numpy as np
from PIL import Image
import clip

# -------------------- BASIC SETUP --------------------
warnings.filterwarnings("ignore", category=FutureWarning)

# Disable YOLOv5 auto-requirements (IMPORTANT FIX)
os.environ["YOLOv5_REQUIREMENTS"] = "0"

device = "cuda" if torch.cuda.is_available() else "cpu"

# -------------------- LOAD YOLOv5 --------------------
model = torch.hub.load(
    'ultralytics/yolov5',
    'custom',
    path='yolov5s.pt',
    trust_repo=True
)

model.to(device)
model.eval()
model.conf = 0.4   # confidence threshold
model.iou = 0.45   # IoU threshold

# -------------------- LOAD CLIP --------------------
clip_model, preprocess = clip.load("ViT-B/32", device=device)
clip_model.eval()

# -------------------- MAIN FUNCTION --------------------
def search_video(video_path, query):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return "Error: Unable to open video file."

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_skip = 5
    found = False

    text_inputs = clip.tokenize([query]).to(device)

    while cap.isOpened() and not found:
        ret, frame = cap.read()
        if not ret:
            break

        frame_id = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

        if frame_id % frame_skip != 0:
            continue

        timestamp_sec = frame_id / fps

        # YOLO expects RGB
        results = model(frame[..., ::-1])
        detections = results.pandas().xyxy[0]

        for _, row in detections.iterrows():
            x1, y1, x2, y2 = map(int, [row['xmin'], row['ymin'], row['xmax'], row['ymax']])
            cropped = frame[y1:y2, x1:x2]

            if cropped.size == 0:
                continue

            image = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))
            image_input = preprocess(image).unsqueeze(0).to(device)

            with torch.no_grad():
                image_features = clip_model.encode_image(image_input)
                text_features = clip_model.encode_text(text_inputs)

                image_features /= image_features.norm(dim=-1, keepdim=True)
                text_features /= text_features.norm(dim=-1, keepdim=True)

                similarity = (image_features @ text_features.T).item()

            if similarity > 0.30:
                found = True
                cap.release()
                return f"Found '{query}' at {timestamp_sec:.2f} seconds (Frame {frame_id})"

    cap.release()
    return "No matching object found in the video."


# -------------------- TEST RUN --------------------
if __name__ == "__main__":
    video_path = "test_video.mp4"   # change if needed
    query = "person"

    result = search_video(video_path, query)
    print(result)
