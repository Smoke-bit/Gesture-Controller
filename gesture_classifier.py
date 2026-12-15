import math
import time
from collections import deque, Counter


class GestureEngine:
    """
    REUSABLE BACKEND ENGINE:
    Converts raw MediaPipe landmarks into stabilized static poses,
    dynamic motion triggers (swipes), and continuous analog metrics.
    """

    FINGER_TIPS = [8, 12, 16, 20]
    FINGER_PIPS = [6, 10, 14, 18]

    def __init__(
        self,
        pinch_threshold=0.22,
        history_length=12,
        swipe_threshold=0.18,
        swipe_cooldown=0.65,
        debounce_frames=4,
    ):
        self.pinch_threshold = pinch_threshold
        self.swipe_threshold = swipe_threshold  # Minimum normalized screen distance
        self.swipe_cooldown = swipe_cooldown    # Seconds between swipe triggers
        self.debounce_frames = debounce_frames  # Frames required to confirm a pose

        # Per-hand temporal buffers (keyed by handedness: "Left" or "Right")
        self.wrist_history = {
            "Left": deque(maxlen=history_length),
            "Right": deque(maxlen=history_length),
        }
        self.pose_history = {
            "Left": deque(maxlen=debounce_frames),
            "Right": deque(maxlen=debounce_frames),
        }
        self.last_swipe_time = {"Left": 0.0, "Right": 0.0}

    @staticmethod
    def _distance(p1, p2):
        return math.hypot(p2.x - p1.x, p2.y - p1.y)

    def _detect_raw_pose(self, landmarks):
        """Evaluates single-frame geometry (scale-invariant)."""
        wrist = landmarks[0]
        thumb_tip = landmarks[4]
        index_tip = landmarks[8]
        middle_mcp = landmarks[9]

        palm_size = self._distance(wrist, middle_mcp)
        if palm_size == 0:
            return "UNKNOWN", 1.0

        pinch_ratio = self._distance(thumb_tip, index_tip) / palm_size
        if pinch_ratio < self.pinch_threshold:
            return "PINCH", pinch_ratio

        fingers_up = [
            landmarks[tip].y < landmarks[pip].y
            for tip, pip in zip(self.FINGER_TIPS, self.FINGER_PIPS)
        ]
        count = sum(fingers_up)

        if count == 4:
            return "OPEN_PALM", pinch_ratio
        elif count == 0:
            return "FIST", pinch_ratio
        elif fingers_up == [True, True, False, False]:
            return "PEACE", pinch_ratio
        elif fingers_up == [True, False, False, False]:
            return "POINT", pinch_ratio

        return "NEUTRAL", pinch_ratio

    def _detect_swipe(self, handedness, wrist_x, now):
        """Tracks horizontal velocity across recent frames to trigger Left/Right swipes."""
        history = self.wrist_history[handedness]
        history.append((now, wrist_x))

        if len(history) < history.maxlen:
            return None

        if (now - self.last_swipe_time[handedness]) < self.swipe_cooldown:
            return None

        oldest_time, oldest_x = history[0]
        dt = now - oldest_time
        dx = wrist_x - oldest_x

        # Require fast, deliberate horizontal travel within 0.45 seconds
        if dt > 0 and dt < 0.45 and abs(dx) > self.swipe_threshold:
            self.last_swipe_time[handedness] = now
            history.clear()  # Reset buffer so one swipe doesn't fire twice
            return "SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT"

        return None

    def process(self, landmarks, handedness="Right", now=None):
        """
        Main entry point per hand. Returns a clean event dictionary ready for
        any downstream action controller (pyautogui, media control, slides, etc.).
        """
        if now is None:
            now = time.time()

        # Ensure buffers exist if an unexpected label appears
        if handedness not in self.wrist_history:
            self.wrist_history[handedness] = deque(maxlen=12)
            self.pose_history[handedness] = deque(maxlen=self.debounce_frames)
            self.last_swipe_time[handedness] = 0.0

        # 1. Raw pose + Temporal Debouncing (eliminates 1-frame flicker)
        raw_pose, pinch_ratio = self._detect_raw_pose(landmarks)
        pose_buf = self.pose_history[handedness]
        pose_buf.append(raw_pose)
        stable_pose = Counter(pose_buf).most_common(1)[0][0]

        # 2. Dynamic Motion (only trigger swipes when hand isn't in a closed fist)
        wrist = landmarks[0]
        index_tip = landmarks[8]
        dynamic_motion = None
        if stable_pose != "FIST":
            dynamic_motion = self._detect_swipe(handedness, wrist.x, now)

        return {
            "hand": handedness,
            "pose": stable_pose,               # Stabilized static pose
            "motion": dynamic_motion,          # Event trigger: "SWIPE_LEFT", "SWIPE_RIGHT", or None
            "pointer": (index_tip.x, index_tip.y),  # Normalized (0..1) cursor coords
            "pinch_ratio": round(pinch_ratio, 3),   # Analog distance for sliders/volume
        }