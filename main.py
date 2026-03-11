import time
import math
from typing import List, Tuple, Dict
import numpy as np
import cv2
import sounddevice as sd
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ---------- Config ----------
MODEL_PATH = "hand_landmarker.task"
CAM_INDEX = 0

SAMPLE_RATE = 44100
NOTE_DURATION = 0.5     # seconds
MASTER_VOL = 0.35

# fingertip ids (thumb, index, middle, ring, pinky)
FINGERTIPS = [4, 8, 12, 16, 20]

# smoothing/trigger params
SMOOTH_ALPHA = 0.6       # 0 < alpha < 1, larger = smoother
PRESS_VELOCITY = 0.01    # tuned for many webcams
COOLDOWN = 0.20          # seconds between retriggers per fingertip
SCALE_COOLDOWN = 1.0     # seconds between octave shifts

SCALE_SWITCHED = False

# ---------- PIANO FREQUENCIES GENERATOR ----------
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
piano_octaves = []

for octave in range(9):
    octave_notes = []
    base_key = 4 + (octave * 12)
    for step in range(12):
        key_number = base_key + step
        if 1 <= key_number <= 88:
            freq = 440.0 * (2.0 ** ((key_number - 49) / 12.0))
            name = f"{NOTE_NAMES[step]}{octave}"
            octave_notes.append((name, round(freq, 2)))
    if octave_notes:
        piano_octaves.append((f"OCTAVE {octave}", octave_notes))

# Determining the absolute maximum octave index
MAX_OCTAVE_IDX = len(piano_octaves) - 1

def get_major_scale(octave_idx: int) -> List[Tuple[str, float]]:
    """Extracts the Major scale for a given octave index."""
    octave_notes = piano_octaves[octave_idx][1]
    # C, D, E, F, G, A, B
    c_major = [octave_notes[i] for i in [0, 2, 4, 5, 7, 9, 11] if i < len(octave_notes)]
    
    # Try to add the closing C from the next octave
    if octave_idx + 1 < len(piano_octaves):
        # Prevent index errors if the next octave has no notes
        if len(piano_octaves[octave_idx + 1][1]) > 0:
            c_major.append(piano_octaves[octave_idx + 1][1][0])
    else:
        # If we are at the very top, mathematically fake the final C
        if len(c_major) > 0:
            c_major.append(("C9 (approx)", round(c_major[-1][1] * 1.05946 * 2, 2)))
    
    return c_major

# ---------- Audio helpers ----------
def make_wave(freq: float, duration: float = NOTE_DURATION, sr: int = SAMPLE_RATE, vol: float = MASTER_VOL):
    t = np.linspace(0, duration, int(sr * duration), False)
    wave = np.sin(2.0 * np.pi * freq * t).astype(np.float32)
    env = np.exp(-4.0 * t)
    return (wave * env * vol)

def play_key(idx: int, note_cache: Dict[int, np.ndarray]):
    if idx not in note_cache:
        return
    try:
        sd.play(note_cache[idx], SAMPLE_RATE, blocking=False)
    except Exception as e:
        print("Audio error:", e)

# ---------- MediaPipe detector & Hand Helpers ----------
def create_detector(model_path: str = MODEL_PATH, num_hands: int = 2):
    base_options = python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=num_hands,
        running_mode=vision.RunningMode.VIDEO
    )
    return vision.HandLandmarker.create_from_options(options)

def extract_fingertips(results) -> List[Tuple[int,int,float,float,float]]:
    fingers = []
    if not results.hand_landmarks:
        return fingers
    for h_i, hand in enumerate(results.hand_landmarks):
        for tip in FINGERTIPS:
            lm = hand[tip]
            fingers.append((h_i, tip, lm.x, lm.y, lm.z))
    fingers.sort(key=lambda x: (x[0], FINGERTIPS.index(x[1])))
    return fingers

def is_fist(hand_landmarks) -> bool:
    wrist = hand_landmarks[0]
    fingers_closed = 0
    # Pairs of (Fingertip, Knuckle/MCP) for Index, Middle, Ring, Pinky
    for tip_idx, mcp_idx in [(8, 5), (12, 9), (16, 13), (20, 17)]:
        tip = hand_landmarks[tip_idx]
        mcp = hand_landmarks[mcp_idx]
        
        # Calculate distance to wrist
        dist_tip = math.hypot(tip.x - wrist.x, tip.y - wrist.y)
        dist_mcp = math.hypot(mcp.x - wrist.x, mcp.y - wrist.y)
        
        # If the tip is closer to the wrist than the knuckle is, then the finger is curled
        if dist_tip < dist_mcp:
            fingers_closed += 1
            
    # It is a fist if all fingers, except thumb, are closed
    return fingers_closed == 4

# ---------- Main ----------

def main():
    detector = create_detector()
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        print("Cannot open camera")
        detector.close()
        return

    # Initialization of dynamic scale
    current_octave = 4
    PIANO_KEYS = get_major_scale(current_octave)
    NUM_KEYS = len(PIANO_KEYS)
    NOTE_CACHE = {idx: make_wave(f) for idx, (_, f) in enumerate(PIANO_KEYS)}

    frame_id = 0
    state: Dict[Tuple[int,int], List[float]] = {}
    last_scale_change_time = 0.0

    print("Simple Air Piano — ESC to quit")

    try:
        while True:
            SCALE_SWITCHED = False
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)  # Mirroring
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            results = detector.detect_for_video(mp_image, frame_id)
            frame_id += 1

            now = time.time()
            pressed_keys = []
            gesture_detected = False

            # 1. Gesture check to detect fists
            if results.hand_landmarks:
                for hand_landmarks in results.hand_landmarks:
                    if is_fist(hand_landmarks):
                        gesture_detected = True
                        
                        # Only shift if cooldown has passed
                        if (now - last_scale_change_time) > SCALE_COOLDOWN:
                            wrist_x = hand_landmarks[0].x
                            
                            # Check screen side where the fist is (left side < 0.5, right side >= 0.5)
                            if wrist_x < 0.5:
                                SCALE_SWITCHED = True if max(0, current_octave - 1) != current_octave else False
                                current_octave = max(0, current_octave - 1)
                            else:
                                SCALE_SWITCHED = True if min(MAX_OCTAVE_IDX, current_octave + 1) != current_octave else False
                                current_octave = min(MAX_OCTAVE_IDX, current_octave + 1)
                            
                            # Rebuild the scale and audio cache
                            PIANO_KEYS = get_major_scale(current_octave)
                            NUM_KEYS = len(PIANO_KEYS)
                            NOTE_CACHE = {idx: make_wave(f) for idx, (_, f) in enumerate(PIANO_KEYS)}
                            
                            last_scale_change_time = now
                            state.clear() # Clearing finger tracking to prevent stray notes during scale switch
                        break # Stopping the current iteration to process max one gesture per frame

            # 2. Playing notes if no scale switch is detected
            if not gesture_detected:
                fingers = extract_fingertips(results)

                for order_idx, (hand_i, tip_id, x, y, z) in enumerate(fingers):
                    key = (hand_i, tip_id)
                    if key not in state:
                        state[key] = [y, y, 0.0]

                    filtered_y, prev_y, last_t = state[key]
                    filtered_y = SMOOTH_ALPHA * filtered_y + (1.0 - SMOOTH_ALPHA) * y
                    velocity = filtered_y - prev_y
                    
                    # Ensure mapping doesn't break if scale length shifts
                    k_idx = int(x * NUM_KEYS)
                    k_idx = max(0, min(k_idx, NUM_KEYS - 1))

                    if velocity > PRESS_VELOCITY and (now - last_t) > COOLDOWN:
                        play_key(k_idx, NOTE_CACHE)
                        last_t = now
                        pressed_keys.append(k_idx)

                    state[key] = [filtered_y, filtered_y, last_t]

                    # Draw fingertip points
                    px = int(x * w)
                    py = int(filtered_y * h)
                    cv2.circle(frame, (px, py), 6, (0, 200, 0), 2)
                    name = PIANO_KEYS[k_idx][0]
                    cv2.putText(frame, name, (px + 6, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,255,200), 1)

            # 3. Rendering the text and keyboard
            # Draw standard UI text
            octave_name = piano_octaves[current_octave][0]
            ui_text = f"Current Scale: {octave_name} Major | Left Fist: Lower | Right Fist: Higher"
            cv2.putText(frame, ui_text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,0), 2)

            # Draw visual feedback if gesture is on cooldown
            if (now - last_scale_change_time) < (SCALE_COOLDOWN * 0.5) and SCALE_SWITCHED:
                cv2.putText(frame, "<< SCALE SHIFTED >>", (w//2 - 100, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # Draw Keyboard
            kh = int(h * 0.18)
            top = h - kh
            key_w = w / NUM_KEYS
            for i in range(NUM_KEYS):
                x0 = int(i * key_w)
                x1 = int((i + 1) * key_w)
                cv2.rectangle(frame, (x0, top), (x1, h), (255, 255, 255), -1)
                cv2.rectangle(frame, (x0, top), (x1, h), (0,0,0), 1)
            
            for i in pressed_keys:
                x0 = int(i * key_w)
                x1 = int((i + 1) * key_w)
                cv2.rectangle(frame, (x0, top), (x1, h), (0, 0, 255), -1)

            cv2.imshow("Air Piano", frame)
            if cv2.waitKey(1) & 0xFF == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        try:
            detector.close()
        except Exception:
            pass
        sd.stop()

if __name__ == "__main__":
    main()