import cv2
import numpy as np
from mediapipe.tasks.python import vision


class MinimalHUDRenderer:
    """
    FRONTEND RENDERER v4.0:
    Uses the backend's 1€-filtered landmarks directly and renders the exact
    aspect-ratio-matched monitor boundary + minimalist frosted-glass HUD.
    """

    CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS
    FINGERTIPS = {4, 8, 12, 16, 20}

    COLOR_BONE = (210, 210, 215)
    COLOR_JOINT = (255, 255, 255)
    COLOR_ACCENT = (235, 200, 50)
    COLOR_PAUSED = (110, 110, 120)
    COLOR_BG_DARK = (16, 16, 20)

    @staticmethod
    def _draw_glass_pill(frame, x1, y1, x2, y2, alpha=0.58):
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
        if x2 <= x1 or y2 <= y1:
            return
        roi = frame[y1:y2, x1:x2]
        overlay = np.full(roi.shape, MinimalHUDRenderer.COLOR_BG_DARK, dtype=np.uint8)
        cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 70, 80), 1, cv2.LINE_AA)

    @staticmethod
    def _draw_active_zone(canvas, margin_x=0.16, margin_y=0.24, is_active=True):
        """Draws the exact aspect-ratio-matched monitor boundary inside the camera view."""
        h, w, _ = canvas.shape
        x1, y1 = int(w * margin_x), int(h * margin_y)
        x2, y2 = int(w * (1.0 - margin_x)), int(h * (1.0 - margin_y))
        c = (110, 110, 125) if is_active else (55, 55, 60)
        tick = 16

        cv2.rectangle(canvas, (x1, y1), (x2, y2), (45, 45, 52), 1, cv2.LINE_AA)
        cv2.line(canvas, (x1, y1), (x1 + tick, y1), c, 1, cv2.LINE_AA)
        cv2.line(canvas, (x1, y1), (x1, y1 + tick), c, 1, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1), (x2 - tick, y1), c, 1, cv2.LINE_AA)
        cv2.line(canvas, (x2, y1), (x2, y1 + tick), c, 1, cv2.LINE_AA)
        cv2.line(canvas, (x1, y2), (x1 + tick, y2), c, 1, cv2.LINE_AA)
        cv2.line(canvas, (x1, y2), (x1, y2 - tick), c, 1, cv2.LINE_AA)
        cv2.line(canvas, (x2, y2), (x2 - tick, y2), c, 1, cv2.LINE_AA)
        cv2.line(canvas, (x2, y2), (x2, y2 - tick), c, 1, cv2.LINE_AA)

    def render(self, frame, events, fps, is_active, hold_progress, toast_banner, margins=(0.16, 0.24)):
        canvas = frame.copy()
        h, w, _ = canvas.shape

        self._draw_active_zone(canvas, margin_x=margins[0], margin_y=margins[1], is_active=is_active)

        # Top-Left Status Pill
        self._draw_glass_pill(canvas, 16, 16, 215, 50, alpha=0.62)
        dot_color = self.COLOR_ACCENT if is_active else (85, 85, 225)
        status_label = "ACTIVE" if is_active else "PAUSED"
        cv2.circle(canvas, (31, 33), 4, dot_color, -1, cv2.LINE_AA)
        cv2.putText(
            canvas,
            f"{status_label}  |  {int(fps)} FPS",
            (45, 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.41,
            (235, 235, 240),
            1,
            cv2.LINE_AA,
        )

        if hold_progress > 0:
            prog_w = int(199 * min(hold_progress, 1.0))
            cv2.line(canvas, (16, 50), (16 + prog_w, 50), self.COLOR_ACCENT, 2, cv2.LINE_AA)

        # Center-Top Action Toast
        if toast_banner:
            tw = cv2.getTextSize(toast_banner, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0][0]
            bx1 = (w - tw) // 2 - 16
            bx2 = (w + tw) // 2 + 16
            self._draw_glass_pill(canvas, bx1, 16, bx2, 48, alpha=0.65)
            cv2.putText(
                canvas,
                toast_banner,
                (bx1 + 16, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                self.COLOR_ACCENT,
                1,
                cv2.LINE_AA,
            )

        # Render Smoothed Skeletons
        for event in events:
            pts_norm = event["smooth_landmarks"]
            pts_px = [(int(p[0] * w), int(p[1] * h)) for p in pts_norm]
            line_color = self.COLOR_BONE if is_active else self.COLOR_PAUSED

            for conn in self.CONNECTIONS:
                cv2.line(canvas, pts_px[conn.start], pts_px[conn.end], line_color, 1, cv2.LINE_AA)

            for i, (px, py) in enumerate(pts_px):
                if i in self.FINGERTIPS:
                    c = self.COLOR_ACCENT if is_active else self.COLOR_PAUSED
                    cv2.circle(canvas, (px, py), 3, c, -1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, (px, py), 2, self.COLOR_JOINT, -1, cv2.LINE_AA)

            # Draw cursor anchor reticle on active pointer (Index Tip 8)
            ax, ay = int(event["pointer"][0] * w), int(event["pointer"][1] * h)
            if is_active and event["pose"] in ("POINT", "PINCH"):
                if event["pose"] == "PINCH":
                    cv2.circle(canvas, (ax, ay), 7, self.COLOR_ACCENT, -1, cv2.LINE_AA)
                    cv2.circle(canvas, (ax, ay), 12, self.COLOR_ACCENT, 1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, (ax, ay), 9, self.COLOR_ACCENT, 1, cv2.LINE_AA)
                    cv2.circle(canvas, (ax, ay), 2, (255, 255, 255), -1, cv2.LINE_AA)

            # Floating Wrist Micro-Badge
            wx, wy = pts_px[0]
            tag_y = min(h - 18, wy + 26)
            pose_text = event["pose"] if (is_active or event["pose"] == "FIST") else "STANDBY"
            tag_str = f"{event['hand'].upper()}  //  {pose_text}"
            tw = cv2.getTextSize(tag_str, cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1)[0][0]
            tx1 = max(10, wx - tw // 2 - 10)
            self._draw_glass_pill(canvas, tx1, tag_y - 13, tx1 + tw + 20, tag_y + 7, alpha=0.55)
            cv2.putText(
                canvas,
                tag_str,
                (tx1 + 10, tag_y + 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.37,
                (230, 230, 235) if is_active else (140, 140, 150),
                1,
                cv2.LINE_AA,
            )

        return canvas