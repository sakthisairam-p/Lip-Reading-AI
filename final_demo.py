import cv2
import mediapipe as mp
import pickle
import numpy as np
import time
import pandas as pd
import os
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from collections import deque

# Loading data from PKL and training dynamically
if os.path.exists('dataset.pkl'):
    print("Loading data from dataset.pkl...")
    try:
        with open('dataset.pkl', 'rb') as f:
            data_list = pickle.load(f)
        df = pd.DataFrame(data_list)
        
        if len(df) > 0:
            X = np.array(df['features'].tolist())
            y = df['label'].values
            
            # Scaling features for better stability
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            
            # Upgraded: Using Neural Network (MLP) gives higher accuracy than KNN on this dataset
            from sklearn.neural_network import MLPClassifier
            model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=1000, random_state=42)
            model.fit(X_scaled, y)
            print("Dynamic training complete!")
        else:
            print("Error: dataset.pkl is empty.")
            exit(1)
    except Exception as e:
        print(f"Error loading dataset.pkl: {e}")
        exit(1)
else:
    print("Error: dataset.pkl not found. Please run collect_data.py first.")
    exit(1)
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode
        
try:
    options = FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path='face_landmarker.task'),
        running_mode=VisionRunningMode.VIDEO)
except Exception as e:
    print(f"Error initializing MediaPipe options: {e}")
    print("Please make sure you have run download_models.py")
    exit(1)

# Common lip indices from mediapipe face mesh
# 61 is left outer corner, 291 is right outer corner
# 0 is top lip middle inner, 17 is bottom lip middle inner
LIP_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409]

def extract_lip_features(face_landmarks):
    # Get face width for scale normalization (dist between cheeks)
    left_cheek = face_landmarks[234]
    right_cheek = face_landmarks[454]
    face_width = np.sqrt((right_cheek.x - left_cheek.x)**2 + (right_cheek.y - left_cheek.y)**2)
    if face_width == 0:
        face_width = 1.0 # prevent div by zero
        
    # Get center of lips to make coords translation invariant
    left_corner = face_landmarks[61]
    right_corner = face_landmarks[291]
    top_lip = face_landmarks[0]
    bottom_lip = face_landmarks[17]
    cx = (left_corner.x + right_corner.x) / 2
    cy = (top_lip.y + bottom_lip.y) / 2
    
    # Calculate simple bounding box area to find the 'peak' spoken keyframe
    width = np.sqrt((right_corner.x - left_corner.x)**2 + (right_corner.y - left_corner.y)**2)
    height = np.sqrt((bottom_lip.x - top_lip.x)**2 + (bottom_lip.y - top_lip.y)**2)
    mouth_area = width * height
    mouth_open_ratio = height / width if width > 0 else 0
    
    # Extract 20 lip points
    LIP_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409]
    features = []
    for idx in LIP_INDICES:
        lm = face_landmarks[idx]
        norm_x = (lm.x - cx) / face_width
        norm_y = (lm.y - cy) / face_width
        features.append(norm_x)
        features.append(norm_y)
        
    return mouth_area, features, mouth_open_ratio

def main():
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open the webcam.")
        return

    print("Starting webcam... Press 'q' to quit.")
    
    session_data = []
    
    current_prediction = "Waiting for speech..."
    display_until = 0
    last_timestamp_ms = 0
    
    # Lip Activity Detection (LAD) state
    is_speaking = False
    silence_frames = 0
    SPEAKING_THRESHOLD = 0.15 # Ratio of mouth height/width to consider 'open'
    SILENCE_FRAMES_THRESHOLD = 10 # Frames of silence before concluding a word
    
    # Create Face Landmarker
    try:
        with FaceLandmarker.create_from_options(options) as landmarker:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Mirror the frame
                frame = cv2.flip(frame, 1)
                
                # Convert color for MediaPipe
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                # Required timestamp for VIDEO mode
                frame_timestamp_ms = int(time.time() * 1000)
                if frame_timestamp_ms <= last_timestamp_ms:
                    frame_timestamp_ms = last_timestamp_ms + 1
                last_timestamp_ms = frame_timestamp_ms
                
                # Detect landmarks for current frame
                try:
                    result = landmarker.detect_for_video(mp_image, frame_timestamp_ms)
                except Exception as e:
                    print(f"Prediction Error: {e}")
                    continue
                
                h, w, _ = frame.shape
                
                if result.face_landmarks:
                    for face_landmarks in result.face_landmarks:
                        # Draw lip landmarks just for visualization
                        lip_pts = []
                        ORDERED_LIP_INDICES = [0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61, 185, 40, 39, 37]
                        for idx in ORDERED_LIP_INDICES:
                            lm = face_landmarks[idx]
                            x, y = int(lm.x * w), int(lm.y * h)
                            lip_pts.append([x, y])
                        cv2.polylines(frame, [np.array(lip_pts, np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)
                        
                        mouth_area, features, mouth_open_ratio = extract_lip_features(face_landmarks)
                        
                        # Continuous Lip Activity Detection
                        if mouth_open_ratio > SPEAKING_THRESHOLD:
                            is_speaking = True
                            silence_frames = 0
                            session_data.append((mouth_area, features))
                            # Don't overwrite the final output prediction immediately
                            if time.time() > display_until:
                                current_prediction = "LISTENING..."
                        else:
                            if is_speaking:
                                silence_frames += 1
                                if silence_frames > SILENCE_FRAMES_THRESHOLD:
                                    is_speaking = False
                                    if len(session_data) > 0:
                                        print("End of speech. Predicting...")
                                        best_frame = max(session_data, key=lambda x: x[0])
                                        best_features = best_frame[1]
                                        features_arr = np.array([best_features])
                                        features_scaled = scaler.transform(features_arr)
                                        try:
                                            pred = model.predict(features_scaled)[0]
                                            probs = model.predict_proba(features_scaled)[0]
                                            confidence = max(probs)
                                            current_prediction = f"DETECTED: {pred.upper()} ({confidence*100:.0f}%)"
                                            display_until = time.time() + 4
                                            print(f"Output: {current_prediction}")
                                        except Exception as e:
                                            current_prediction = "Error predicting"
                                            display_until = time.time() + 4
                                            print(f"Prediction Error: {e}")
                                    session_data = []

                # Reset results display after timer expires
                if not is_speaking and time.time() > display_until:
                    current_prediction = "Waiting for speech..."

                cv2.putText(frame, "Lip Reading AI Demo", (10, 40), 
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
                cv2.putText(frame, current_prediction, (10, 80), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                            
                cv2.imshow('Lip Reading AI', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                    
    except Exception as e:
        print(f"Exception during execution: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()