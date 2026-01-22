# Object Tracking with Detection-Based Association

## Overview
This project implements a multi-object tracking pipeline for a traffic scene video using a detection-based tracking approach. A pre-trained YOLOv5 model is used to detect objects in each frame, and persistent identities are maintained over time using Intersection over Union (IoU)–based data association. The system outputs bounding boxes, object IDs, and consistent color labels to visualize tracking continuity across frames.

<img width="570" height="259" alt="Screenshot 2026-01-22 at 4 54 53 PM" src="https://github.com/user-attachments/assets/e85bc06d-9da3-4ebb-b2a9-6df1583d2717" />

## Approach
The tracking pipeline consists of the following steps:

1. **Object Detection**  
   A pre-trained YOLOv5 model is used to detect objects in each video frame. A confidence threshold is applied to filter low-confidence detections.

2. **Frame-by-Frame Processing**  
   The video is processed sequentially, and detections are extracted independently for each frame.

3. **Object Association (SORT-style Tracking)**  
   Detected bounding boxes are associated with objects from the previous frame using Intersection over Union (IoU).  
   - If IoU exceeds a threshold (0.3), the object ID is retained  
   - Otherwise, a new object ID is assigned  

4. **Visualization**  
   Each tracked object is assigned a unique color and annotated with its bounding box and ID to ensure visual consistency across frames.

5. **Result Sampling**  
   Selected frames are saved to demonstrate tracking performance and ID persistence over time.
   <img width="483" height="271" alt="Screenshot 2026-01-22 at 4 59 45 PM" src="https://github.com/user-attachments/assets/117a32d2-2811-40b4-a6b0-35f98db0a8b7" /> <img width="483" height="271" alt="Screenshot 2026-01-22 at 5 02 12 PM" src="https://github.com/user-attachments/assets/11ea28e9-60a9-4a92-ac10-81c1d5817c6b" /> <img width="483" height="271" alt="Screenshot 2026-01-22 at 5 04 38 PM" src="https://github.com/user-attachments/assets/94c6a4cd-10f6-41dc-83f3-5981b6c04901" /> <img width="483" height="271" alt="Screenshot 2026-01-22 at 5 06 47 PM" src="https://github.com/user-attachments/assets/71a8c8fc-49d5-431f-ba95-2211147eb0e0" />

## How to Run
1. Ensure the video file  (`tracking.mp4`) and YOLOv5 model weights (`yolov5s.pt`) are in the same directory as `Main_code.py`
2. `Sort_tracking.py` is a required dependency used for tracking and must be present in the directory, but it is not run directly
3. Run the tracking script:
   ```bash
   python Main_code.py
