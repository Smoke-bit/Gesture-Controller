import math
import time
import numpy as np


class HoloDeskController:
    """
    HOLODESK 3D SPATIAL ENGINE:
    Converts 1-hand and 2-hand GestureEngine events into smooth 3D object transforms:
    - Single-hand PINCH: Grab, translate (X/Y), and rotate via wrist orientation
    - Dual-hand PINCH: Two-hand distance scaling + Z-axis roll twist
    - FIST hold (1.2s): Reset 3D object transform
    """

    RESET_HOLD_SECONDS = 1.2

    def __init__(self):
        self.target_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.target_rot = np.array([15.0, -25.0, 0.0], dtype=np.float32)
        self.target_scale = 1.6

        self.grabbing_hand = None
        self.grab_start_pointer = None
        self.grab_start_pos = None
        self.grab_start_angles = None
        self.grab_start_rot = None

        self.dual_pinching = False
        self.dual_start_dist = None
        self.dual_start_scale = None
        self.dual_start_angle = None
        self.dual_start_roll = None

        self.fist_start_time = None
        self.reset_progress = 0.0

    @staticmethod
    def _hand_orientation(pts):
        wrist = pts[0]
        index_mcp = pts[5]
        middle_mcp = pts[9]
        pinky_mcp = pts[17]

        forward = middle_mcp - wrist
        across = pinky_mcp - index_mcp

        yaw = math.degrees(math.atan2(forward[0], -forward[2] + 1e-5))
        pitch = math.degrees(math.atan2(-forward[1], math.hypot(forward[0], forward[2]) + 1e-5))
        roll = math.degrees(math.atan2(across[1], across[0]))
        return np.array([pitch, yaw, roll], dtype=np.float32)

    def reset_transform(self):
        self.target_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.target_rot = np.array([15.0, -25.0, 0.0], dtype=np.float32)
        self.target_scale = 1.6
        self.grabbing_hand = None
        self.dual_pinching = False

    def update(self, events, now=None):
        if now is None:
            now = time.time()

        status_text = "READY  //  PINCH TO GRAB"
        is_manipulating = False

        poses = [e["pose"] for e in events]
        if "FIST" in poses and not self.dual_pinching:
            if self.fist_start_time is None:
                self.fist_start_time = now
            elapsed = now - self.fist_start_time
            self.reset_progress = min(elapsed / self.RESET_HOLD_SECONDS, 1.0)
            status_text = "HOLD FIST  //  RESETTING..."
            if elapsed >= self.RESET_HOLD_SECONDS:
                self.reset_transform()
                self.fist_start_time = None
                self.reset_progress = 0.0
                return "TRANSFORM RESET", False
        else:
            self.fist_start_time = None
            self.reset_progress = 0.0

        pinched_hands = [e for e in events if e["pose"] == "PINCH"]

        # MODE A: TWO-HAND PINCH (SCALE + Z-TWIST)
        if len(pinched_hands) >= 2:
            self.grabbing_hand = None
            h1, h2 = pinched_hands[0], pinched_hands[1]
            p1 = np.array(h1["pointer"], dtype=np.float32)
            p2 = np.array(h2["pointer"], dtype=np.float32)

            dist = float(np.linalg.norm(p2 - p1))
            angle = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))

            if not self.dual_pinching:
                self.dual_pinching = True
                self.dual_start_dist = max(dist, 0.04)
                self.dual_start_scale = self.target_scale
                self.dual_start_angle = angle
                self.dual_start_roll = self.target_rot[2]
            else:
                scale_factor = dist / self.dual_start_dist
                self.target_scale = float(np.clip(self.dual_start_scale * scale_factor, 0.45, 4.2))
                delta_angle = angle - self.dual_start_angle
                self.target_rot[2] = self.dual_start_roll - delta_angle

            is_manipulating = True
            status_text = f"2-HAND SCALE  //  {self.target_scale:.2f}x"
            return status_text, is_manipulating

        else:
            self.dual_pinching = False

        # MODE B: SINGLE-HAND PINCH (GRAB, MOVE & WRIST ROTATE)
        if len(pinched_hands) == 1:
            active = pinched_hands[0]
            hand_id = active["hand"]
            ptr = np.array(active["pointer"], dtype=np.float32)
            angles = self._hand_orientation(active["smooth_landmarks"])

            if self.grabbing_hand != hand_id:
                self.grabbing_hand = hand_id
                self.grab_start_pointer = ptr
                self.grab_start_pos = self.target_pos.copy()
                self.grab_start_angles = angles
                self.grab_start_rot = self.target_rot.copy()
            else:
                dx = (ptr[0] - self.grab_start_pointer[0]) * 7.5
                dy = -(ptr[1] - self.grab_start_pointer[1]) * 5.0
                self.target_pos[0] = float(np.clip(self.grab_start_pos[0] + dx, -4.0, 4.0))
                self.target_pos[1] = float(np.clip(self.grab_start_pos[1] + dy, -2.5, 2.5))

                d_angles = angles - self.grab_start_angles
                self.target_rot[0] = self.grab_start_rot[0] + d_angles[0] * 1.4
                self.target_rot[1] = self.grab_start_rot[1] - d_angles[1] * 1.8
                self.target_rot[2] = self.grab_start_rot[2] - d_angles[2] * 1.2

            is_manipulating = True
            status_text = f"{hand_id.upper()} GRAB  //  MOVE & ROTATE"
        else:
            self.grabbing_hand = None

        return status_text, is_manipulating
