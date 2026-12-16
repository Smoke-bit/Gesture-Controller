import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ursina import (
    Ursina,
    Entity,
    Text,
    Texture,
    color,
    window,
    camera,
    DirectionalLight,
    AmbientLight,
    lerp,
    Vec3,
    application,
)
from gesture_classifier import GestureEngine
from holodesk_controller import HoloDeskController

MODEL_PATH = "hand_landmarker.task"

# 1. Initialize MediaPipe with 2-Hand Tracking
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.65,
    min_hand_presence_confidence=0.65,
    min_tracking_confidence=0.65,
)
detector = vision.HandLandmarker.create_from_options(options)
engine = GestureEngine()
holo = HoloDeskController()

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FPS, 60)
if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera permissions.")

# 2. Initialize Ursina 3D Workspace
app = Ursina(title="HoloDesk - 3D Spatial Object Manipulator", borderless=False)
window.color = color.rgb(12, 14, 20)
window.fps_counter.enabled = False

# Studio Lighting
key_light = DirectionalLight(y=4, z=-4, shadows=False)
key_light.look_at(Vec3(0, 0, 0))
AmbientLight(color=color.rgba(110, 140, 190, 0.55))

# Subtle Spatial Reference Grid Floor
grid_floor = Entity(
    model="plane",
    scale=(16, 1, 16),
    y=-2.6,
    color=color.rgba(30, 38, 55, 180),
)

# 3. Build 3D Holo-Assembly (Root Anchor + Visual Child Meshes)
holo_root = Entity(position=(0, 0, 0), rotation=(15, -25, 0), scale=1.6)

# Model Preset 1: Holo-Core (Inner Cube + Outer Wireframe Frame + Orbital Ring)
core_mesh = Entity(
    parent=holo_root,
    model="cube",
    scale=1.0,
    color=color.rgb(40, 195, 245),
)
cage_mesh = Entity(
    parent=holo_root,
    model="cube",
    scale=1.35,
    color=color.rgba(255, 255, 255, 70),
    wireframe=True,
)
ring_mesh = Entity(
    parent=holo_root,
    model="circle",
    scale=1.85,
    rotation=(70, 0, 0),
    color=color.rgb(255, 205, 65),
    double_sided=True,
)

# Model Preset 2 & 3 (Toggled via keys 1, 2, 3)
sphere_mesh = Entity(
    parent=holo_root,
    model="sphere",
    scale=1.35,
    color=color.rgb(95, 235, 165),
    enabled=False,
)
diamond_mesh = Entity(
    parent=holo_root,
    model="diamond",
    scale=1.55,
    color=color.rgb(245, 115, 165),
    enabled=False,
)

# 4. Minimalist 2D HUD Overlay inside Ursina
status_badge = Text(
    text="HOLODESK  //  INITIALIZING",
    position=(-0.84, 0.45),
    scale=1.05,
    color=color.rgb(235, 210, 75),
)
help_text = Text(
    text="1-Hand Pinch: Grab & Rotate   |   2-Hand Pinch: Scale & Twist   |   Hold Fist: Reset   |   [1/2/3]: Switch Model   |   [ESC]: Quit",
    position=(-0.84, 0.41),
    scale=0.72,
    color=color.rgba(190, 200, 215, 190),
)

# Corner Picture-in-Picture Webcam Texture
init_img = np.zeros((240, 320, 3), dtype=np.uint8)
pip_texture = Texture(init_img)
pip_panel = Entity(
    parent=camera.ui,
    model="quad",
    texture=pip_texture,
    scale=(0.34, 0.255),
    position=(0.68, -0.34),
)

CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS


def draw_pip_skeleton(frame, events):
    """Draws clean 1px skeleton lines onto the corner PiP webcam preview."""
    small = cv2.resize(frame, (320, 240))
    h, w, _ = small.shape
    for ev in events:
        pts = [(int(p[0] * w), int(p[1] * h)) for p in ev["smooth_landmarks"]]
        c = (50, 210, 245) if ev["pose"] == "PINCH" else (215, 220, 225)
        for conn in CONNECTIONS:
            cv2.line(small, pts[conn.start], pts[conn.end], c, 1, cv2.LINE_AA)
        for i in (4, 8):
            cv2.circle(small, pts[i], 3, (65, 220, 255), -1, cv2.LINE_AA)
    cv2.rectangle(small, (0, 0), (w - 1, h - 1), (80, 90, 110), 1)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def input(key):
    if key == "1":
        core_mesh.enabled = cage_mesh.enabled = ring_mesh.enabled = True
        sphere_mesh.enabled = diamond_mesh.enabled = False
    elif key == "2":
        core_mesh.enabled = cage_mesh.enabled = ring_mesh.enabled = False
        sphere_mesh.enabled = True
        diamond_mesh.enabled = False
    elif key == "3":
        core_mesh.enabled = cage_mesh.enabled = ring_mesh.enabled = False
        sphere_mesh.enabled = False
        diamond_mesh.enabled = True
    elif key == "r":
        holo.reset_transform()
    elif key == "escape":
        cleanup_and_exit()


def cleanup_and_exit():
    cap.release()
    detector.close()
    application.quit()


def update():
    ret, frame = cap.read()
    if not ret:
        return

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    now = time.time()
    result = detector.detect_for_video(mp_image, int(now * 1000))

    events = []
    if result.hand_landmarks:
        for idx, hand_landmarks in enumerate(result.hand_landmarks):
            handedness = result.handedness[idx][0].category_name
            events.append(engine.process(hand_landmarks, handedness, now))

    status_text, is_manipulating = holo.update(events, now)
    status_badge.text = status_text

    # Subtle idle turntable rotation when hands are released
    if not is_manipulating:
        holo.target_rot[1] += 14.0 * time.dt

    # Smooth exponential interpolation toward target 3D transform
    smooth_factor = min(12.0 * time.dt, 1.0)
    holo_root.position = lerp(holo_root.position, Vec3(*holo.target_pos), smooth_factor)
    holo_root.rotation = lerp(holo_root.rotation, Vec3(*holo.target_rot), smooth_factor)
    holo_root.scale = lerp(holo_root.scale, Vec3(holo.target_scale, holo.target_scale, holo.target_scale), smooth_factor)

    # Update corner PiP webcam feed
    pip_rgb = draw_pip_skeleton(frame, events)
    pip_texture.set_ram_image(np.flipud(pip_rgb).tobytes())


if __name__ == "__main__":
    try:
        app.run()
    finally:
        if cap.isOpened():
            cap.release()
        detector.close()