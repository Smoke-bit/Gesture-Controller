import math
import time
from collections import deque, Counter
import numpy as np


class OneEuroFilter:
    """
    Adaptive velocity-based filter (Casiez et al.):
    - Dead-steady sub-pixel lock when hand is still (aiming/clicking)
    - Zero-lag responsiveness when hand moves quickly across screen
    """

    def __init__(self, min_cutoff=1.1, beta=0.045, d_cutoff=1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = None
        self.t_prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x, t):
        if self.t_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            self.t_prev = t
            return x.copy()

        dt = max(t - self.t_prev, 1e-5)
        self.t_prev = t

        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev

        speed = np.linalg.norm(dx_hat)
        cutoff = self.min_cutoff + self.beta * speed
        a = self._alpha(cutoff, dt)

        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


class GestureEngine:
    """
    PRECISION BACKEND v4.0:
    - 1€ Adaptive Landmark Filtering
    - True 3D Vector Joint-Angle finger curl detection (orientation-independent)
    - Schmitt-Trigger Hysteresis for rock-solid pinch stability
    """

    FINGER_JOINTS = [
        (5, 6, 8),
        (9, 10, 12),
        (13, 14, 16),
        (17, 18, 20),
    ]

    def __init__(self, pinch_enter=0.21, pinch_exit=0.28, debounce_frames=4):
        self.pinch_enter = pinch_enter
        self.pinch_exit = pinch_exit
        self.debounce_frames = debounce_frames

        self.filters = {}
        self.pose_history = {}
        self.is_pinched = {}
        self.pinch_start_time = {}

    @staticmethod
    def _joint_angle(a, b, c):
        """Returns interior angle (in degrees) at joint B formed by segments BA and BC."""
        ba = a - b
        bc = c - b
        norm_product = np.linalg.norm(ba) * np.linalg.norm(bc)
        if norm_product < 1e-6:
            return 180.0
        cosine = np.clip(np.dot(ba, bc) / norm_product, -1.0, 1.0)
        return math.degrees(math.acos(cosine))

    def _classify_geometry(self, pts, handedness):
        wrist = pts[0]
        thumb_tip = pts[4]
        index_tip = pts[8]
        middle_mcp = pts[9]

        palm_size = np.linalg.norm(wrist[:2] - middle_mcp[:2])
        if palm_size < 1e-5:
            return "UNKNOWN", 1.0

        # 1. Scale-Invariant Pinch Ratio with Hysteresis
        pinch_ratio = np.linalg.norm(thumb_tip[:2] - index_tip[:2]) / palm_size
        currently_pinched = self.is_pinched.get(handedness, False)

        if not currently_pinched and pinch_ratio < self.pinch_enter:
            self.is_pinched[handedness] = True
            return "PINCH", pinch_ratio
        elif currently_pinched and pinch_ratio < self.pinch_exit:
            return "PINCH", pinch_ratio
        else:
            self.is_pinched[handedness] = False

        # 2. Vector Joint Angles: straight finger ~160-180 deg; curled finger <105 deg
        angles = [
            self._joint_angle(pts[mcp], pts[pip], pts[tip])
            for mcp, pip, tip in self.FINGER_JOINTS
        ]
        extended = [ang > 142.0 for ang in angles]
        curled = [ang < 105.0 for ang in angles]

        if all(extended):
            return "OPEN_PALM", pinch_ratio
        elif all(curled):
            return "FIST", pinch_ratio
        elif extended == [True, True, False, False]:
            return "PEACE", pinch_ratio
        elif extended == [True, False, False, False]:
            return "POINT", pinch_ratio

        return "NEUTRAL", pinch_ratio

    def process(self, landmarks, handedness="Right", now=None):
        if now is None:
            now = time.time()

        raw_pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

        if handedness not in self.filters:
            self.filters[handedness] = OneEuroFilter(min_cutoff=1.1, beta=0.045)
            self.pose_history[handedness] = deque(maxlen=self.debounce_frames)
            self.is_pinched[handedness] = False
            self.pinch_start_time[handedness] = None

        # 1. Adaptive 1€ smoothing on all 21 landmarks
        smooth_pts = self.filters[handedness].filter(raw_pts, now)

        # 2. Pose classification + instant pinch release (zero-lag drop)
        raw_pose, pinch_ratio = self._classify_geometry(smooth_pts, handedness)
        pose_buf = self.pose_history[handedness]
        pose_buf.append(raw_pose)

        if self.pinch_start_time[handedness] is not None and raw_pose != "PINCH":
            # Exit pinch immediately on release so dragged items don't jump
            pose_buf.clear()
            pose_buf.append(raw_pose)
            stable_pose = raw_pose
        else:
            stable_pose = Counter(pose_buf).most_common(1)[0][0]
        # 3. Pinch Lifecycle & Hold Duration
        prev_pinch = self.pinch_start_time[handedness] is not None
        now_pinch = stable_pose == "PINCH"

        if now_pinch and not prev_pinch:
            pinch_state = "PINCH_START"
            self.pinch_start_time[handedness] = now
            pinch_duration = 0.0
        elif now_pinch and prev_pinch:
            pinch_state = "PINCH_HOLD"
            pinch_duration = now - self.pinch_start_time[handedness]
        elif not now_pinch and prev_pinch:
            pinch_state = "PINCH_END"
            pinch_duration = 0.0
            self.pinch_start_time[handedness] = None
        else:
            pinch_state = None
            pinch_duration = 0.0

        # Use 1€-smoothed Index Fingertip (8) for true 1:1 pointing accuracy
        index_tip = smooth_pts[8]

        return {
            "hand": handedness,
            "pose": stable_pose,
            "pinch_state": pinch_state,
            "pinch_duration": pinch_duration,
            "pinch_ratio": round(float(pinch_ratio), 3),
            "pointer": (float(index_tip[0]), float(index_tip[1])),
            "smooth_landmarks": smooth_pts,
        }