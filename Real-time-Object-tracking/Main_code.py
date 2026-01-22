import torch
import cv2
import numpy as np
import os

# Initialize YOLOv5 model
model = torch.hub.load('ultralytics/yolov5', 'yolov5s')  
model.conf = 0.2  # Set confidence threshold 

# Initialize video capture
video_path = '/Users/devikakodi/Desktop/perception_hw2/Q4/tracking.mp4'
cap = cv2.VideoCapture(video_path)

# Check if the video was opened successfully
if not cap.isOpened():
    print("Error: Could not open video file.")
    exit()

# Ensure the frames folder exists
output_dir = "/Users/devikakodi/Desktop/perception_hw2/Q4/frames"
os.makedirs(output_dir, exist_ok=True)

# Define a function to generate a unique color for each ID
def get_color(id):
    np.random.seed(id)  # Seed by ID to get the same color for each ID
    return tuple(np.random.randint(0, 255, size=3).tolist())

# Define a simple IoU function for bounding box matching
def iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return interArea / float(boxAArea + boxBArea - interArea)

# Initialize tracker data
previous_objects = {}
object_id = 0
id_colors = {}

# Frames to save
frames_to_save = [900,910,912]
frame_counter = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("End of video or failed to read frame.")
        break
    
    print(f"Processing frame {frame_counter}")

    # Get YOLOv5 detections
    results = model(frame)
    detections = results.xyxy[0].cpu().numpy()  # Format: x1, y1, x2, y2, confidence, class

    # Create new dictionaries for current frame's objects
    current_objects = {}

    for det in detections:
        x1, y1, x2, y2, conf, cls = det
        box = [int(x1), int(y1), int(x2), int(y2)]

        # Match detected box with previous objects using IoU
        max_iou = 0
        matched_id = None
        for obj_id, prev_box in previous_objects.items():
            iou_score = iou(box, prev_box)
            if iou_score > max_iou:
                max_iou = iou_score
                matched_id = obj_id

        if max_iou > 0.3:
            # If match is found, assign existing ID
            current_objects[matched_id] = box
        else:
            # If no match, assign a new ID
            object_id = len(current_objects) + 1
            current_objects[object_id] = box
            id_colors[object_id] = get_color(object_id)

    # Draw bounding boxes and assign colors for each object
    for obj_id, box in current_objects.items():
        x1, y1, x2, y2 = box
        color = id_colors[obj_id]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f'ID: {obj_id}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Save specific frames for demonstration
    if frame_counter in frames_to_save:
        save_path = os.path.join(output_dir, f"output_frame_{frame_counter}.jpg")
        cv2.imwrite(save_path, frame)
        print(f"Saved {save_path}")

    # Update previous_objects for tracking continuity
    previous_objects = current_objects.copy()
    frame_counter += 1

cap.release()