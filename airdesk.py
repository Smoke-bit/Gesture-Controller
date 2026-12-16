import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from gesture_classifier import GestureEngine
from ui_renderer import MinimalHUDRenderer
from action_controller import ActionController

MODEL_PATH = "hand_landmarker.task"

base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.65,
    min_hand_presence_confidence=0.65,
    min_tracking_confidence=0.65,
)
detector = vision.HandLandmarker.create_from_options(options)
engine = GestureEngine()
hud = MinimalHUDRenderer()

LOCK_POSE = "FIST"
LOCK_HOLD_SECONDS = 1.5


def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FPS, 60)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions.")

    cam_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    cam_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    actions = ActionController(cam_width=cam_w, cam_height=cam_h, base_padding=0.16)

    prev_time = 0
    is_active = True
    lock_start_time = None
    lock_cooldown_until = 0

    last_toast_text = None
    toast_until = 0

    print("AirDesk v1.0 running.")
    print("Gestures: POINT (Move) | PINCH (Click/Drag) | PEACE (Scroll / Hold=Right-Click) | OPEN_PALM (Pause) | FIST 1.5s (Lock)")
    print("Keys: [t] Lock/Unlock | [q] Quit")

    try:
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
                        triggered = actions.execute(event)
                        if triggered:
                            last_toast_text = triggered
                            toast_until = now + 0.7

            # Hold-FIST Lock/Unlock State Machine
            poses = [e["pose"] for e in events]
            hold_progress = 0.0
            if LOCK_POSE in poses and now > lock_cooldown_until:
                if lock_start_time is None:
                    lock_start_time = now
                elapsed = now - lock_start_time
                hold_progress = elapsed / LOCK_HOLD_SECONDS

                if elapsed >= LOCK_HOLD_SECONDS:
                    is_active = not is_active
                    if not is_active:
                        actions.release_all()
                    lock_start_time = None
                    lock_cooldown_until = now + 1.0
                    last_toast_text = "AIRDESK UNLOCKED" if is_active else "AIRDESK LOCKED"
                    toast_until = now + 0.9
            else:
                lock_start_time = None

            fps = 1 / (now - prev_time) if prev_time else 0
            prev_time = now

            banner = last_toast_text if now < toast_until else None
            output_frame = hud.render(
                frame,
                events,
                fps,
                is_active,
                hold_progress,
                banner,
                margins=(actions.margin_x, actions.margin_y),
            )
            cv2.imshow("AirDesk - Touchless Desktop Controller", output_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("t"):
                is_active = not is_active
                if not is_active:
                    actions.release_all()
                last_toast_text = "AIRDESK UNLOCKED" if is_active else "AIRDESK LOCKED"
                toast_until = now + 0.9

    finally:
        actions.release_all()
        cap.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    main()