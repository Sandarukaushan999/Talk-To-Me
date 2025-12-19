"""Data collection script for capturing sign language gestures."""
import argparse
import cv2
import numpy as np
import os
from pathlib import Path
from src.config import PROCESSED_DATA_DIR, TIMESTEPS

# Try to use MediaPipe if available
USE_MEDIAPIPE = False
USE_NEW_API = False
mp_hands = None
mp_holistic = None
mp_drawing = None

try:
    import mediapipe as mp
    mp_version = getattr(mp, '__version__', 'unknown')
    
    if hasattr(mp, 'solutions'):
        # Old API (mediapipe 0.9.x) - use solutions
        mp_hands = mp.solutions.hands
        mp_holistic = mp.solutions.holistic
        mp_drawing = mp.solutions.drawing_utils
        USE_MEDIAPIPE = True
        USE_NEW_API = False
        print(f"✓ MediaPipe {mp_version} solutions API detected - using Holistic for hand tracking")
    elif hasattr(mp, 'tasks'):
        # New API (mediapipe 0.10+) - use Tasks API
        USE_MEDIAPIPE = True
        USE_NEW_API = True
        print(f"✓ MediaPipe {mp_version} Tasks API detected - using HandLandmarker for hand tracking")
    else:
        print(f"⚠ MediaPipe {mp_version} detected but API not recognized")
        USE_MEDIAPIPE = False
except ImportError:
    print("⚠ MediaPipe not installed")
    print("  Install with: pip install mediapipe")
except Exception as e:
    print(f"⚠ MediaPipe import failed: {e}")
    print("  Landmarks will be zeros - install MediaPipe for real data")

if not USE_MEDIAPIPE:
    print("\n⚠ WARNING: MediaPipe is disabled - landmarks will be zeros!")
    print("  For proper gesture recognition, you need:")
    print("  1. Python 3.10")
    print("  2. pip install mediapipe==0.9.1.0 tensorflow==2.10.1")
    print("  3. Then rerun this script\n")

# Hand connections for drawing (MediaPipe hand landmark indices)
HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],  # Thumb
    [0, 5], [5, 6], [6, 7], [7, 8],  # Index finger
    [0, 9], [9, 10], [10, 11], [11, 12],  # Middle finger
    [0, 13], [13, 14], [14, 15], [15, 16],  # Ring finger
    [0, 17], [17, 18], [18, 19], [19, 20],  # Pinky
    [5, 9], [9, 13], [13, 17],  # Across palm
]

def draw_hand_landmarks_manual(frame, landmarks_array, color):
    """
    Manually draw hand landmarks on frame.
    
    Args:
        frame: OpenCV frame (BGR)
        landmarks_array: Array of shape (63,) = 21 points * 3 coords (x, y, z)
        color: BGR color tuple for drawing
    """
    if len(landmarks_array) < 63:
        return
    
    height, width = frame.shape[:2]
    points = []
    
    # Extract 21 points from the 63-element array
    for i in range(21):
        x = landmarks_array[i * 3]
        y = landmarks_array[i * 3 + 1]
        # z = landmarks_array[i * 3 + 2]  # Not needed for 2D drawing
        
        # Convert normalized coordinates to pixel coordinates
        px = int(x * width)
        py = int(y * height)
        points.append((px, py))
    
    # Draw connections
    for connection in HAND_CONNECTIONS:
        if connection[0] < len(points) and connection[1] < len(points):
            pt1 = points[connection[0]]
            pt2 = points[connection[1]]
            cv2.line(frame, pt1, pt2, color, 2)
    
    # Draw points
    for point in points:
        cv2.circle(frame, point, 3, color, -1)

def extract_landmarks(image, holistic_or_landmarker, use_new_api=False):
    """Extract hand landmarks from image using MediaPipe or fallback."""
    # Return zeros immediately if no MediaPipe
    if holistic_or_landmarker is None:
        return np.zeros(126, dtype=np.float32), None
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    landmarks = []
    viz_data = None
    
    try:
        if use_new_api:
            # New API (MediaPipe 0.10+) - Tasks API
            from mediapipe import Image as MPImage
            from mediapipe.tasks.python import vision
            
            mp_image = MPImage(image_format=vision.ImageFormat.SRGB, data=image_rgb)
            detection_result = holistic_or_landmarker.detect(mp_image)
            
            # Process detected hands
            left_hand_found = False
            right_hand_found = False
            left_points = []
            right_points = []
            
            for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
                # Get handedness
                is_left = False
                if idx < len(detection_result.handedness):
                    handedness = detection_result.handedness[idx]
                    if handedness and len(handedness) > 0:
                        is_left = handedness[0].category_name == "Left"
                
                hand_points = []
                for landmark in hand_landmarks:
                    landmarks.extend([landmark.x, landmark.y, landmark.z])
                    hand_points.append({"x": float(landmark.x), "y": float(landmark.y), "z": float(landmark.z)})
                
                if is_left and not left_hand_found:
                    left_points = hand_points
                    left_hand_found = True
                elif not is_left and not right_hand_found:
                    right_points = hand_points
                    right_hand_found = True
            
            # Pad if hands not detected
            if not left_hand_found:
                landmarks.extend([0.0] * 63)
            if not right_hand_found:
                landmarks.extend([0.0] * 63)
            
            viz_data = {"left": left_points if left_points else None, "right": right_points if right_points else None}
        else:
            # Old API (MediaPipe 0.9.x) - Solutions API
            results = holistic_or_landmarker.process(image_rgb)
            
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
            
            viz_data = results
    except Exception:
        # Silently fail and return zeros (will trigger mediapipe_failed flag in caller)
        raise  # Re-raise so caller knows MediaPipe failed
    
    return np.array(landmarks, dtype=np.float32), viz_data

def collect_gesture_samples(gesture_name: str, num_samples: int):
    """Collect gesture samples from webcam."""
    # Try DirectShow backend first (most reliable on Windows)
    cap = None
    print("Attempting to open camera...")
    
    # Try DirectShow backend (CAP_DSHOW = 1400)
    for idx in [0, 1]:
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            if cap.isOpened():
                # Set some properties for better compatibility
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                # Test if we can actually read a frame
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    print(f"Camera opened successfully (index {idx}, DirectShow backend)")
                    break
                else:
                    cap.release()
                    cap = None
            else:
                if cap:
                    cap.release()
                cap = None
        except Exception as e:
            if cap:
                cap.release()
            cap = None
    
    # If DirectShow failed, try default backend
    if cap is None:
        print("DirectShow failed, trying default backend...")
        try:
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    print("Camera opened with default backend")
                else:
                    cap.release()
                    cap = None
        except Exception:
            cap = None
    
    if cap is None or not cap.isOpened():
        print("\nERROR: Could not open camera!")
        print("Please make sure:")
        print("  1. Your camera is not being used by another application (Zoom, Teams, etc.)")
        print("  2. Camera permissions are granted in Windows Settings")
        print("  3. Camera drivers are installed")
        print("  4. Try closing other applications that might be using the camera")
        return
    
    holistic = None
    hand_landmarker = None
    mediapipe_failed = False  # Track if MediaPipe fails during runtime
    
    if USE_MEDIAPIPE and not USE_NEW_API and mp_holistic:
        # Old API (MediaPipe 0.9.x)
        try:
            holistic = mp_holistic.Holistic(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        except Exception:
            # Silently disable MediaPipe if initialization fails
            holistic = None
            mediapipe_failed = True
    elif USE_MEDIAPIPE and USE_NEW_API:
        # New API (MediaPipe 0.10+)
        try:
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            
            base_options = python.BaseOptions(model_asset_path=None)  # Use default model
            options = vision.HandLandmarkerOptions(
                base_options=base_options,
                num_hands=2,
                min_hand_detection_confidence=0.5,
                min_hand_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            hand_landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as e:
            print(f"Failed to initialize MediaPipe HandLandmarker: {e}")
            hand_landmarker = None
            mediapipe_failed = True
    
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
    
    # Create the window before the loop
    cv2.namedWindow('Data Collection', cv2.WINDOW_NORMAL)
    cv2.moveWindow('Data Collection', 100, 100)  # Position window
    
    # Read a few frames to let camera stabilize
    for _ in range(5):
        ret, _ = cap.read()
        if not ret:
            break
    
    print("\nCamera window should be visible now. If not, check if it's behind other windows.")
    print("Starting collection loop...\n")
    
    while sample_count < num_samples:
        ret, frame = cap.read()
        if not ret or frame is None:
            # Try to reinitialize camera with DirectShow
            print("Warning: Failed to read frame, attempting to reconnect...")
            cap.release()
            import time
            time.sleep(0.5)  # Brief pause
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(0)  # Fallback to default
            if not cap.isOpened():
                print("ERROR: Camera disconnected. Exiting...")
                break
            continue
        
        # Ensure frame is valid
        if frame is None or frame.size == 0 or frame.shape[0] == 0 or frame.shape[1] == 0:
            print("Warning: Invalid frame received")
            continue
        
        # Create display frame (flipped for mirror effect)
        display_frame = cv2.flip(frame, 1)
        
        # Ensure display frame is valid
        if display_frame is None or display_frame.size == 0:
            print("Warning: Invalid display frame after flip")
            continue
        
        # Extract landmarks (use original unflipped frame for processing)
        viz_results = None
        if not mediapipe_failed and (holistic or hand_landmarker):
            try:
                if USE_NEW_API and hand_landmarker:
                    landmarks, viz_results = extract_landmarks(frame, hand_landmarker, use_new_api=True)
                elif holistic:
                    landmarks, viz_results = extract_landmarks(frame, holistic, use_new_api=False)
                else:
                    landmarks = np.zeros(126, dtype=np.float32)
            except Exception:
                # MediaPipe failed during landmark extraction - disable it
                mediapipe_failed = True
                if holistic and hasattr(holistic, 'close'):
                    try:
                        holistic.close()
                    except:
                        pass
                holistic = None
                hand_landmarker = None
                landmarks = np.zeros(126, dtype=np.float32)
        else:
            # MediaPipe failed or not available, use zeros
            landmarks = np.zeros(126, dtype=np.float32)
        
        # Draw landmarks on display frame
        # Try MediaPipe drawing first, fallback to manual drawing
        landmarks_drawn = False
        
        if not mediapipe_failed and USE_MEDIAPIPE and not USE_NEW_API and holistic and mp_drawing:
            # Old API drawing
            try:
                image_rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(image_rgb)
                
                if results.left_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        display_frame, results.left_hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )
                    landmarks_drawn = True
                if results.right_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        display_frame, results.right_hand_landmarks, mp_hands.HAND_CONNECTIONS
                    )
                    landmarks_drawn = True
            except Exception:
                # MediaPipe failed during processing - disable it for rest of session
                mediapipe_failed = True
                if holistic and hasattr(holistic, 'close'):
                    try:
                        holistic.close()
                    except:
                        pass
                holistic = None
        elif not mediapipe_failed and USE_MEDIAPIPE and USE_NEW_API and viz_results:
            # New API - use manual drawing with viz_results
            landmarks_drawn = False  # Will use manual drawing below
        
        # Manual landmark drawing (if MediaPipe didn't draw or using new API)
        if not landmarks_drawn:
            # Extract landmarks from the landmarks array we got earlier
            # landmarks is shape (126,) = 63 left + 63 right
            if landmarks is not None and len(landmarks) >= 126:
                # Left hand landmarks (first 63 values = 21 points * 3 coords)
                left_landmarks = landmarks[:63]
                if not np.all(left_landmarks == 0):
                    draw_hand_landmarks_manual(display_frame, left_landmarks, (0, 255, 0))  # Green for left
                    landmarks_drawn = True
                
                # Right hand landmarks (next 63 values)
                right_landmarks = landmarks[63:126]
                if not np.all(right_landmarks == 0):
                    draw_hand_landmarks_manual(display_frame, right_landmarks, (255, 0, 0))  # Blue for right
                    landmarks_drawn = True
        
        # Display status text on the display frame
        status_text = f"Sample: {sample_count}/{num_samples}"
        if collecting:
            status_text += f" | Recording: {frame_count}/{TIMESTEPS}"
        else:
            status_text += " | Press SPACE to record"
        
        # Draw text with background for better visibility
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7
        thickness = 2
        
        # Get text size for background
        (text_width1, text_height1), baseline1 = cv2.getTextSize(status_text, font, font_scale, thickness)
        (text_width2, text_height2), baseline2 = cv2.getTextSize(f"Gesture: {gesture_name}", font, font_scale, thickness)
        
        # Draw semi-transparent black background
        overlay = display_frame.copy()
        bg_height = text_height1 + text_height2 + baseline1 + baseline2 + 20
        bg_width = max(text_width1, text_width2) + 20
        cv2.rectangle(overlay, (5, 5), (bg_width, bg_height), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)
        
        # Draw text on display frame
        cv2.putText(display_frame, status_text, (10, 30), 
                   font, font_scale, (0, 255, 0), thickness)
        cv2.putText(display_frame, f"Gesture: {gesture_name}", (10, 60), 
                   font, font_scale, (255, 0, 0), thickness)
        
        # Resize frame if too large for display (maintain aspect ratio)
        height, width = display_frame.shape[:2]
        max_width, max_height = 1280, 720
        if width > max_width or height > max_height:
            scale = min(max_width / width, max_height / height)
            new_width = int(width * scale)
            new_height = int(height * scale)
            display_frame = cv2.resize(display_frame, (new_width, new_height), interpolation=cv2.INTER_LINEAR)
        
        # Display the frame
        cv2.imshow('Data Collection', display_frame)
        
        # Wait for key press (1ms delay for GUI update)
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
    if holistic and hasattr(holistic, 'close'):
        try:
            holistic.close()
        except:
            pass
    
    print(f"\nCollection complete! Saved {sample_count} samples to {gesture_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect sign language gesture samples")
    parser.add_argument("--gesture", type=str, required=True, 
                       help="Name of the gesture (e.g., HELLO)")
    parser.add_argument("--num-samples", type=int, default=50,
                       help="Number of samples to collect (default: 50)")
    
    args = parser.parse_args()
    collect_gesture_samples(args.gesture, args.num_samples)

