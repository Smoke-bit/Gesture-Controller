import cv2
import numpy as np
from mediapipe.tasks.python import vision


class LandmarkSmoother:
    """
    Applies an Exponential Moving Average (EMA) filter to all 21 landmarks.
    Eliminates neural network micro-jitter so hand tracking feels fluid and anchored.
    """

    def __init__(self, alpha=0.45):
        # Lower alpha = smoother/heavier feel; Higher alpha = snappier/rawer feel
        self.alpha = alpha
        self.smoothed_hands = {}

    def smooth(self, hand_landmarks, handedness):
        coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)

        if handedness not in self.smoothed_hands:
            self.smoothed_hands[handedness] = coords
        else:
            prev = self.smoothed_hands[handedness]
            # Jump reset if hand teleports across screen (e.g. re-entering frame)
            if np.mean(np.abs(coords - prev)) > 0.15:
                self.smoothed_hands[handedness] = coords
            else:
                self.smoothed_hands[handedness] = self.alpha * coords + (1.0 - self.alpha) * prev

        return self.smoothed_hands[handedness]

    def prune(self, active_handedness_list):
        """Clears memory for hands that have left the frame."""
        for key in list(self.smoothed_hands.keys()):
            if key not in active_handedness_list:
                del self.smoothed_hands[key]


class MinimalHUDRenderer:
    """
    FRONTEND RENDERER:
    Draws a sleek, minimalist monochrome & cyan HUD with hairline anti-aliased vectors,
    frosted glass overlays, and micro-typography.
    """

    CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS
    FINGERTIPS = {4, 8, 12, 16, 20}

    # Color Palette (BGR) - Minimalist Slate, Pure White & Electric Cyan
    COLOR_BONE = (210, 210, 210)         # Soft silver hairline
    COLOR_JOINT = (255, 255, 255)        # Crisp white
    COLOR_ACCENT = (235, 200, 50)        # Muted electric cyan/teal
    COLOR_PAUSED = (120, 120, 130)       # Cool muted gray
    COLOR_BG_DARK = (18, 18, 22)         # Deep obsidian glass

    def __init__(self):
        self.smoother = LandmarkSmoother(alpha=0.45)

    @staticmethod
    def _draw_glass_pill(frame, x1, y1, x2, y2, alpha=0.55):
        """Creates a translucent frosted-glass rectangle."""
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return
        roi = frame[y1:y2, x1:x2]
        overlay = np.full(roi.shape, MinimalHUDRenderer.COLOR_BG_DARK, dtype=np.uint8)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
        # Subtle 1px border
        cv2.rectangle(frame, (x1, y1), (x2, y2), (75, 75, 85), 1, cv2.LINE_AA)

    def render(self, frame, detection_result, events, fps, is_active, hold_progress, motion_banner):
        canvas = frame.copy()
        h, w, _ = canvas.shape

        # --- 1. TOP-LEFT SLEEK STATUS PILL ---
        self._draw_glass_pill(canvas, 16, 16, 230, 52, alpha=0.6)

        dot_color = self.COLOR_ACCENT if is_active else (90, 90, 220)
        status_label = "ACTIVE" if is_active else "PAUSED"
        cv2.circle(canvas, (32, 34), 4, dot_color, -1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"{status_label}   |   {int(fps)} FPS",
            (46, 38),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (235, 235, 240),
            1,
            cv2.LINE_AA,
        )

        # Ultra-thin 2px progress line along the bottom edge of the status pill when holding FIST
        if hold_progress > 0:
            prog_w = int(214 * min(hold_progress, 1.0))
            cv2.line(canvas, (16, 52), (16 + prog_w, 52), self.COLOR_ACCENT, 2, cv2.LINE_AA)

        # --- 2. CENTER-TOP MINIMAL MOTION TOAST ---
        if motion_banner:
            text_size = cv2.getTextSize(motion_banner, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0]
            bx1 = (w - text_size[0]) // 2 - 18
            bx2 = (w + text_size[0]) // 2 + 18
            self._draw_glass_pill(canvas, bx1, 16, bx2, 50, alpha=0.65)
            cv2.putText(
                canvas,
                motion_banner,
                (bx1 + 18, 37),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                self.COLOR_ACCENT,
                1,
                cv2.LINE_AA,
            )

        # --- 3. SMOOTHED HAIRLINE HAND SKELETON ---
        active_hands = []
        if detection_result.hand_landmarks:
            for idx, raw_landmarks in enumerate(detection_result.hand_landmarks):
                event = events[idx]
                handedness = event["hand"]
                active_hands.append(handedness)

                # Smooth the 21 landmarks to remove jitter
                pts_norm = self.smoother.smooth(raw_landmarks, handedness)
                pts_px = [(int(p[0] * w), int(p[1] * h)) for p in pts_norm]

                line_color = self.COLOR_BONE if is_active else self.COLOR_PAUSED

                # Draw 1px anti-aliased skeletal connections
                for conn in self.CONNECTIONS:
                    p1 = pts_px[conn.start]
                    p2 = pts_px[conn.end]
                    cv2.line(canvas, p1, p2, line_color, 1, cv2.LINE_AA)

                # Draw subtle micro-nodes (2px for joints, 3px ring for fingertips)
                for i, (px, py) in enumerate(pts_px):
                    if i in self.FINGERTIPS:
                        tip_color = self.COLOR_ACCENT if is_active else self.COLOR_PAUSED
                        cv2.circle(canvas, (px, py), 3, tip_color, -1, cv2.LINE_AA)
                    else:
                        cv2.circle(canvas, (px, py), 2, self.COLOR_JOINT, -1, cv2.LINE_AA)

                # Interactive Reticle on Index Tip (8) when Pointing or Pinching
                if is_active and event["pose"] in ("POINT", "PINCH"):
                    ix, iy = pts_px[8]
                    if event["pose"] == "PINCH":
                        cv2.circle(canvas, (ix, iy), 8, self.COLOR_ACCENT, -1, cv2.LINE_AA)
                        cv2.circle(canvas, (ix, iy), 13, self.COLOR_ACCENT, 1, cv2.LINE_AA)
                    else:
                        cv2.circle(canvas, (ix, iy), 10, self.COLOR_ACCENT, 1, cv2.LINE_AA)
                        cv2.circle(canvas, (ix, iy), 2, (255, 255, 255), -1, cv2.LINE_AA)

                # --- 4. FLOATING MICRO-TAG NEAR WRIST ---
                wx, wy = pts_px[0]
                tag_y = min(h - 20, wy + 28)
                pose_text = event["pose"] if (is_active or event["pose"] == "FIST") else "STANDBY"
                tag_str = f"{handedness.upper()}  //  {pose_text}"

                t_w = cv2.getTextSize(tag_str, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)[0][0]
                tx1 = max(10, wx - t_w // 2 - 10)
                tx2 = tx1 + t_w + 20

                self._draw_glass_pill(canvas, tx1, tag_y - 14, tx2, tag_y + 8, alpha=0.55)
                cv2.putText(
                    canvas,
                    tag_str,
                    (tx1 + 10, tag_y + 1),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (230, 230, 235) if is_active else (150, 150, 160),
                    1,
                    cv2.LINE_AA,
                )

        self.smoother.prune(active_hands)
        return canvas