import cv2
import mediapipe as mp
import numpy as np
import time
import pickle
import os

# Initialize MediaPipe Face Landmarker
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
    
    # Extract 20 lip points
    LIP_INDICES = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 185, 40, 39, 37, 0, 267, 269, 270, 409]
    features = []
    for idx in LIP_INDICES:
        lm = face_landmarks[idx]
        norm_x = (lm.x - cx) / face_width
        norm_y = (lm.y - cy) / face_width
        features.append(norm_x)
        features.append(norm_y)
        
    return mouth_area, features

def main():
    print("=== Lip Reading Data Collection ===")
    word_to_record = input("Enter the word you want to record (or 'q' to quit): ").strip().lower()
    if word_to_record == 'q' or not word_to_record:
        return

    pkl_filename = "dataset.pkl"
    # Initialize empty list if file doesn't exist
    if not os.path.exists(pkl_filename):
        with open(pkl_filename, 'wb') as f:
            pickle.dump([], f)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print(f"\n[Instructions] Get ready to say: '{word_to_record}'")
    print("Press SPACE in the webcam window to start/stop auto-recording.")
    print("Press 'c' to change word, 'q' to quit.")

    is_recording = False
    frames_recorded = 0
    max_frames = 20 # Captures approx 0.6 seconds of video
    
    session_data = []
    last_timestamp_ms = 0
    
    try:
        with FaceLandmarker.create_from_options(options) as landmarker:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break
                    
                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                
                ts = int(time.time() * 1000)
                if ts <= last_timestamp_ms:
                    ts = last_timestamp_ms + 1
                last_timestamp_ms = ts
                
                # Default status
                status_text = f"Word: '{word_to_record}' | Press SPACE to start auto-record"
                color = (255, 0, 0)
                
                if is_recording:
                    status_text = f"AUTO-RECORDING... Press SPACE to stop ({frames_recorded}/{max_frames})"
                    color = (0, 0, 255)
                    try:
                        result = landmarker.detect_for_video(mp_image, ts)
                        h, w, _ = frame.shape
                        if result.face_landmarks:
                            face_landmarks = result.face_landmarks[0]
                            lip_pts = []
                            # Ordered indices to draw a continuous line around the outer lip
                            ORDERED_LIP_INDICES = [0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 61, 185, 40, 39, 37]
                            for idx in ORDERED_LIP_INDICES:
                                lm = face_landmarks[idx]
                                x, y = int(lm.x * w), int(lm.y * h)
                                lip_pts.append([x, y])
                            cv2.polylines(frame, [np.array(lip_pts, np.int32)], isClosed=True, color=(0, 255, 0), thickness=2)
                            
                            mouth_area, features = extract_lip_features(face_landmarks)
                            session_data.append((mouth_area, features))
                    except Exception as e:
                        print(f"Warning landmark extraction error: {e}")
                    
                    frames_recorded += 1
                    if frames_recorded >= max_frames:
                        if session_data:
                            # Use the frame where the mouth was open the most
                            best_frame = max(session_data, key=lambda x: x[0])
                            best_features = best_frame[1]
                            
                            # Save to PKL
                            dataset = []
                            if os.path.exists(pkl_filename):
                                with open(pkl_filename, 'rb') as f:
                                    dataset = pickle.load(f)
                            
                            dataset.append({
                                'label': word_to_record,
                                'features': best_features
                            })
                            
                            with open(pkl_filename, 'wb') as f:
                                pickle.dump(dataset, f)
                            
                            print(f"[+] Saved recording for '{word_to_record}' (40 shape coords)")
                        else:
                            print("[-] No face detected during recording.")
                            
                        # Reset for next recording
                        frames_recorded = 0
                        session_data.clear()
                
                # Draw text on frame
                cv2.putText(frame, status_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.imshow('Data Collector', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    print("\n--- Change Word ---")
                    word_to_record = input("Enter new word (or 'q' to quit): ").strip().lower()
                    if word_to_record == 'q':
                        break
                    print(f"Now ready for '{word_to_record}'. Press SPACE to auto-record.")
                elif key == 32: # Space key
                    is_recording = not is_recording
                    if is_recording:
                        frames_recorded = 0
                        session_data.clear()
                        print(f"Auto-recording started for '{word_to_record}'...")
                    else:
                        print("Auto-recording stopped.")
                    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("Data collection stopped.")

if __name__ == "__main__":
    main()
