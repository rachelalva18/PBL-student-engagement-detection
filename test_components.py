# Real-Time Student Attention Monitoring System
# This file combines the logic from input_capture.py, processing_model.py, post_processing.py, and ui_reporting.py
# into a single, executable script.

import cv2
import mediapipe as mp
import numpy as np
import json
import pandas as pd
from datetime import datetime
import time

# --- 1. CONSTANTS AND UTILITIES ---

# MediaPipe Initialization
mp_drawing = mp.solutions.drawing_utils
mp_face_mesh = mp.solutions.face_mesh

# Eye landmark indices from MediaPipe (for EAR calculation)
# Indices represent points on the eye contour: [P1, P2, P3, P4, P5, P6]
LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

# Thresholds for attention detection
EAR_THRESHOLD = 0.25       # Eyes closed threshold: if EAR is below this, eyes are likely closed.
HEAD_DEV_THRESHOLD = 0.05  # Head rotation threshold: based on normalized distance from nose to face center.

def eye_aspect_ratio(eye_points, h, w):
    """
    Calculate Eye Aspect Ratio (EAR) for blink/closure detection.

    EAR is the ratio of the vertical distance between the eye's top and bottom
    eyelids to the horizontal distance between the eye's corners.
    """
    # Convert normalized (0 to 1) landmark points to pixel coordinates (x, y)
    coords = [(int(p['x'] * w), int(p['y'] * h)) for p in eye_points]

    # Calculate the euclidean distances between 6 eye landmarks:
    # A, B: Vertical distances (inner to outer)
    A = np.linalg.norm(np.array(coords[1]) - np.array(coords[5]))
    B = np.linalg.norm(np.array(coords[2]) - np.array(coords[4]))
    # C: Horizontal distance (corners)
    C = np.linalg.norm(np.array(coords[0]) - np.array(coords[3]))

    # Compute EAR
    if C == 0:
        return 0
    return (A + B) / (2.0 * C)

# --- 2. PROCESSING LOGIC ---

def process_attention(landmarks, h, w):
    """
    Evaluate attention state using EAR for eye closure and head deviation.

    Args:
        landmarks (list): List of dicts with 'x', 'y' normalized coordinates.
        h (int): Frame height.
        w (int): Frame width.

    Returns:
        str: JSON string containing 'attentive' status and metrics.
    """
    # Safety check for landmarks availability
    if not landmarks or len(landmarks) < 400:
        return json.dumps({"attentive": False, "status": "No Face Found"})

    # Select eye and nose landmarks using predefined indices
    try:
        left_eye = [landmarks[i] for i in LEFT_EYE_IDX]
        right_eye = [landmarks[i] for i in RIGHT_EYE_IDX]
        nose_tip = landmarks[1] # Index 1 is typically the nose tip
        left_eye_inner = landmarks[LEFT_EYE_IDX[0]] # Landmark 33
        right_eye_outer = landmarks[RIGHT_EYE_IDX[3]] # Landmark 263
    except IndexError:
        return json.dumps({"attentive": False, "status": "Landmark Indexing Error"})


    left_ear = eye_aspect_ratio(left_eye, h, w)
    right_ear = eye_aspect_ratio(right_eye, h, w)

    attentive = True

    # Condition 1: Eyes closed (Drowsiness/Distraction Check)
    if left_ear < EAR_THRESHOLD and right_ear < EAR_THRESHOLD:
        attentive = False

    # Condition 2: Head deviation from center (Focus Check)
    # Calculate the horizontal center point between the inner corner of the left eye and the outer corner of the right eye
    center_x = (left_eye_inner['x'] * w + right_eye_outer['x'] * w) / 2
    nose_x = nose_tip['x'] * w

    # Calculate the horizontal deviation of the nose tip from the center
    deviation = abs(nose_x - center_x)

    # Check if the deviation exceeds the normalized threshold
    if deviation > w * HEAD_DEV_THRESHOLD:
        attentive = False

    return json.dumps({
        "attentive": attentive,
        "leftEAR": round(left_ear, 3),
        "rightEAR": round(right_ear, 3),
        "status": "ATTENTIVE" if attentive else "NOT ATTENTIVE"
    })

# --- 3. POST-PROCESSING (LOGGING) ---

def summarize_attention(processed_result_json, log_file="attention_log.csv"):
    """
    Logs the attention status and metrics to a CSV file.
    """
    try:
        data = json.loads(processed_result_json)
    except json.JSONDecodeError:
        print("Error: Invalid JSON data for logging.")
        return json.dumps({"timestamp": None, "status": "ERROR"})

    # Only log if a face was detected and processed
    if data.get("status") == "No Face Found":
        return json.dumps({"timestamp": None, "status": "NO LOG"})

    status = data.get("status")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    df = pd.DataFrame([[timestamp, status, data.get("leftEAR"), data.get("rightEAR")]],
                      columns=["Timestamp", "Status", "LeftEAR", "RightEAR"])

    # 'a' mode appends to the file. 'header=False' prevents rewriting column names.
    # The header is written only if the file does not exist.
    try:
        # Check if file exists to determine if header is needed
        try:
            with open(log_file, 'r') as f:
                f.readline() # Read one line to check if header exists
            needs_header = False
        except FileNotFoundError:
            needs_header = True

        df.to_csv(log_file, mode='a', header=needs_header, index=False)
    except Exception as e:
        print(f"Error writing to CSV: {e}")

    return json.dumps({"timestamp": timestamp, "status": status})


# --- 4. UI AND MAIN APPLICATION LOOP ---

def display_attention():
    """
    Main function to capture video, process attention, and display results in real-time.
    """
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open video stream. Check camera connection.")
        return

    # Initialize MediaPipe Face Mesh detector
    with mp_face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True,
                               min_detection_confidence=0.5, min_tracking_confidence=0.5) as face_mesh:

        # Main video processing loop
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                print("Ignoring empty camera frame.")
                break

            # Flip the frame horizontally for a more natural selfie-view display
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb_frame)

            attentive = False
            processed_result_json = None

            if results.multi_face_landmarks:
                # Extract landmarks from the CURRENT frame results
                current_landmarks = [{"x": lm.x, "y": lm.y} for lm in results.multi_face_landmarks[0].landmark]

                # Process the attention for the current frame
                processed_result_json = process_attention(current_landmarks, h, w)
                result = json.loads(processed_result_json)
                attentive = result.get("attentive", False)

                # Draw face mesh landmarks on the frame (UI)
                for face_landmarks in results.multi_face_landmarks:
                    mp_drawing.draw_landmarks(frame, face_landmarks,
                                              mp_face_mesh.FACEMESH_CONTOURS,
                                              mp_drawing.DrawingSpec(color=(80, 110, 10), thickness=1, circle_radius=1),
                                              mp_drawing.DrawingSpec(color=(80, 255, 120), thickness=1, circle_radius=1))

            # --- Logging (Uncomment the line below to enable CSV logging) ---
            # if processed_result_json:
            #     log_result = summarize_attention(processed_result_json)
            #     # Optional: print(f"Logged: {log_result}")

            # --- Display Text (UI) ---
            text = "ATTENTIVE" if attentive else "NOT ATTENTIVE"
            color = (0, 255, 0) if attentive else (0, 0, 255) # Green for attentive, Red for not
            cv2.putText(frame, text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)

            # Display the frame
            cv2.imshow("Real-Time Attention Monitor - Press 'q' to Exit", frame)

            # Exit on 'q' press
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("Starting Real-Time Attention Monitor. Press 'q' in the camera window to stop.")
    # Note: Running this script requires OpenCV (cv2), MediaPipe, NumPy, and Pandas to be installed.
    # If you get errors about pandas, you may need to 'pip install pandas'.
    display_attention()
