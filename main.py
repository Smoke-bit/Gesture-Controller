import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from gesture_classifier import GestureEngine
from ui_renderer import MinimalHUDRenderer

# --- 1. INITIALIZE BACKEND & FRONTEND ---
MODEL_PATH = "hand_landmarker.task"

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
)
detector = vision.HandLandmarker.create_from_options(options)
engine = GestureEngine()
hud = MinimalHUDRenderer()

TOGGLE_POSE = "FIST"
TOGGLE_HOLD_SECONDS = 1.5


def on_gesture_event(event):
    """
    PLUG-IN HOOK FOR FUTURE PROJECTS:
    Receives clean, debounced gesture events only when SYSTEM is ACTIVE.
    """
    if event["motion"]:
        print(f"[EVENT] {event['hand']} Hand -> {event['motion']}")


def main():
    cap = cv2.VideoCapture(0)
    prev_time = 0

    is_active = True
    toggle_start_time = None
    toggle_cooldown_until = 0

    last_motion_text = None
    motion_banner_until = 0

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions.")

    print("Gesture Engine v2.0 running. Press 't' to toggle ON/OFF, 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        now = time.time()
        detection_result = detector.detect_for_video(mp_image, int(now * 1000))

        events = []
        if detection_result.hand_landmarks:
            for idx, hand_landmarks in enumerate(detection_result.hand_landmarks):
                handedness = detection_result.handedness[idx][0].category_name
                event = engine.process(hand_landmarks, handedness, now)
                events.append(event)

                if is_active:
                    on_gesture_event(event)
                    if event["motion"]:
                        last_motion_text = f"{event['hand'].upper()}  //  {event['motion']}"
                        motion_banner_until = now + 0.8

        # Hold-Fist Toggle State Machine
        poses = [e["pose"] for e in events]
        hold_progress = 0.0
        if TOGGLE_POSE in poses and now > toggle_cooldown_until:
            if toggle_start_time is None:
                toggle_start_time = now
            elapsed = now - toggle_start_time
            hold_progress = elapsed / TOGGLE_HOLD_SECONDS

            if elapsed >= TOGGLE_HOLD_SECONDS:
                is_active = not is_active
                toggle_start_time = None
                toggle_cooldown_until = now + 1.0
        else:
            toggle_start_time = None

        fps = 1 / (now - prev_time) if prev_time else 0
        prev_time = now

        banner = last_motion_text if now < motion_banner_until else None
        output_frame = hud.render(
            frame, detection_result, events, fps, is_active, hold_progress, banner
        )
        cv2.imshow("Gesture Engine", output_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("t"):
            is_active = not is_active

    cap.release()
    cv2.destroyAllWindows()
    detector.close()


if __name__ == "__main__":
    main()