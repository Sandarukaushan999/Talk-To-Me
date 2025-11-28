"""Data collection script for capturing sign language gestures."""
import argparse
import cv2
import mediapipe as mp
import numpy as np
import os
from pathlib import Path
from src.config import PROCESSED_DATA_DIR, TIMESTEPS

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

def extract_landmarks(image, holistic):
    """Extract hand landmarks from image using MediaPipe Holistic."""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = holistic.process(image_rgb)
    
    landmarks = []
    
    # Extract left hand landmarks (21 points * 3 coords = 63)
    if results.left_hand_landmarks:
        for landmark in results.left_hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
    else:
        landmarks.extend([0.0] * 63)  # Padding if no hand detected
    
    # Extract right hand landmarks (21 points * 3 coords = 63)
    if results.right_hand_landmarks:
        for landmark in results.right_hand_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])
    else:
        landmarks.extend([0.0] * 63)  # Padding if no hand detected
    
    return np.array(landmarks, dtype=np.float32)

def collect_gesture_samples(gesture_name: str, num_samples: int):
    """Collect gesture samples from webcam."""
    cap = cv2.VideoCapture(0)
    holistic = mp_holistic.Holistic(
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    print(f"\n{'='*50}")
    print(f"Collecting samples for gesture: {gesture_name}")
    print(f"Number of samples: {num_samples}")
    print(f"Frames per sample: {TIMESTEPS}")
    print(f"{'='*50}\n")
    
    sample_count = 0
    frame_count = 0
    current_sequence = []
    collecting = False
    
    # Create directory for this gesture
    gesture_dir = PROCESSED_DATA_DIR / gesture_name
    gesture_dir.mkdir(exist_ok=True)
    
    print("Press SPACE to start recording a sample, 'q' to quit")
    print("Make sure you're ready to perform the gesture before pressing SPACE!")
    
    while sample_count < num_samples:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Extract landmarks
        landmarks = extract_landmarks(frame, holistic)
        
        # Draw landmarks on frame
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = holistic.process(image_rgb)
        
        if results.left_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.left_hand_landmarks, mp_hands.HAND_CONNECTIONS
            )
        if results.right_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame, results.right_hand_landmarks, mp_hands.HAND_CONNECTIONS
            )
        
        # Display status
        status_text = f"Sample: {sample_count}/{num_samples}"
        if collecting:
            status_text += f" | Recording: {frame_count}/{TIMESTEPS}"
        else:
            status_text += " | Press SPACE to record"
        
        cv2.putText(frame, status_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Gesture: {gesture_name}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        cv2.imshow('Data Collection', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord(' '):  # Space to start/stop recording
            if not collecting:
                collecting = True
                current_sequence = []
                frame_count = 0
                print(f"Recording sample {sample_count + 1}...")
        
        if collecting:
            current_sequence.append(landmarks)
            frame_count += 1
            
            if frame_count >= TIMESTEPS:
                # Save sequence
                sequence_array = np.array(current_sequence, dtype=np.float32)
                sample_path = gesture_dir / f"sample_{sample_count:04d}.npy"
                np.save(sample_path, sequence_array)
                
                sample_count += 1
                collecting = False
                frame_count = 0
                current_sequence = []
                print(f"Saved sample {sample_count}/{num_samples}")
    
    cap.release()
    cv2.destroyAllWindows()
    holistic.close()
    
    print(f"\nCollection complete! Saved {sample_count} samples to {gesture_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect sign language gesture samples")
    parser.add_argument("--gesture", type=str, required=True, 
                       help="Name of the gesture (e.g., HELLO)")
    parser.add_argument("--num-samples", type=int, default=50,
                       help="Number of samples to collect (default: 50)")
    
    args = parser.parse_args()
    collect_gesture_samples(args.gesture, args.num_samples)

