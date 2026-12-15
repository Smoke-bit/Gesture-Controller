import platform
import ctypes
import time
import pyautogui

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0


def _enable_dpi_awareness():
    """Ensures Windows reports true physical screen resolution regardless of 125%/150% scaling."""
    if platform.system() == "Windows":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass


class ActionController:
    """
    AIRDESK SPATIAL CONTROLLER:
    - POINT: 1€-filtered aspect-ratio-synchronized air-mouse cursor
    - PINCH (<0.25s): Click-locked Left Click (zero pinch-pull drift)
    - PINCH (>0.25s): Smooth Click-and-Drag
    - PEACE (moving Y): Two-finger trackpad scroll
    - PEACE (held still 0.65s): Right Click
    - OPEN_PALM: Clutch pause (freezes cursor in place)
    """

    DRAG_ACTIVATION_DELAY = 0.25
    RIGHT_CLICK_HOLD = 0.65

    def __init__(self, cam_width=640, cam_height=480, base_padding=0.16, scroll_sensitivity=1600):
        _enable_dpi_awareness()
        self.screen_w, self.screen_h = pyautogui.size()
        self.cam_w = cam_width
        self.cam_h = cam_height
        self.scroll_sensitivity = scroll_sensitivity

        self.margin_x, self.margin_y = self._compute_aspect_margins(base_padding)

        self.is_dragging = False
        self.locked_pos = None
        self.prev_scroll_y = None

        # Right-click dwell state on stationary PEACE gesture
        self.peace_start_time = None
        self.peace_anchor_y = None
        self.right_clicked_this_hold = False

        print(
            f"[AIRDESK] Screen: {self.screen_w}x{self.screen_h} | "
            f"Cam: {self.cam_w}x{self.cam_h} | "
            f"Margins: X={self.margin_x:.2f}, Y={self.margin_y:.2f}"
        )

    def _compute_aspect_margins(self, base_padding):
        screen_aspect = self.screen_w / max(self.screen_h, 1)

        box_norm_w = 1.0 - (2.0 * base_padding)
        box_px_w = box_norm_w * self.cam_w
        box_px_h = box_px_w / screen_aspect
        box_norm_h = box_px_h / self.cam_h

        if box_norm_h > (1.0 - 2.0 * base_padding):
            box_norm_h = 1.0 - (2.0 * base_padding)
            box_px_h = box_norm_h * self.cam_h
            box_px_w = box_px_h * screen_aspect
            box_norm_w = box_px_w / self.cam_w

        margin_x = max(0.05, (1.0 - box_norm_w) / 2.0)
        margin_y = max(0.05, (1.0 - box_norm_h) / 2.0)
        return margin_x, margin_y

    def _map_to_screen(self, norm_x, norm_y):
        clamped_x = min(max(norm_x, self.margin_x), 1.0 - self.margin_x)
        clamped_y = min(max(norm_y, self.margin_y), 1.0 - self.margin_y)

        rx = (clamped_x - self.margin_x) / max(1.0 - 2.0 * self.margin_x, 1e-5)
        ry = (clamped_y - self.margin_y) / max(1.0 - 2.0 * self.margin_y, 1e-5)

        sx = int(round(rx * (self.screen_w - 1)))
        sy = int(round(ry * (self.screen_h - 1)))
        return sx, sy

    def _reset_peace_state(self):
        self.prev_scroll_y = None
        self.peace_start_time = None
        self.peace_anchor_y = None
        self.right_clicked_this_hold = False

    def release_all(self):
        """Safety cleanup when locking or exiting."""
        if self.is_dragging:
            pyautogui.mouseUp()
            self.is_dragging = False
        self.locked_pos = None
        self._reset_peace_state()

    def execute(self, event):
        now = time.time()
        pose = event["pose"]
        pinch_state = event["pinch_state"]
        pinch_duration = event["pinch_duration"]
        px, py = event["pointer"]

        # 1. PINCH -> Click-Locked Left Click & Delayed Drag
        if pinch_state == "PINCH_START":
            self.locked_pos = pyautogui.position()
            pyautogui.mouseDown()
            self.is_dragging = True
            self._reset_peace_state()
            return "LEFT CLICK"

        elif pinch_state == "PINCH_HOLD" and self.is_dragging:
            if pinch_duration >= self.DRAG_ACTIVATION_DELAY:
                sx, sy = self._map_to_screen(px, py)
                pyautogui.moveTo(sx, sy)
                return "DRAGGING"
            return None

        elif pinch_state == "PINCH_END" and self.is_dragging:
            pyautogui.mouseUp()
            self.is_dragging = False
            self.locked_pos = None
            return None

        if self.is_dragging and pose != "PINCH":
            self.release_all()

        # 2. POINT -> Move Cursor
        if pose == "POINT":
            self._reset_peace_state()
            sx, sy = self._map_to_screen(px, py)
            pyautogui.moveTo(sx, sy)
            return None

        # 3. PEACE -> Two-Finger Scroll OR Stationary Right-Click
        elif pose == "PEACE":
            if self.peace_start_time is None:
                self.peace_start_time = now
                self.peace_anchor_y = py
                self.prev_scroll_y = py
                return None

            dy = py - self.prev_scroll_y
            total_travel = abs(py - self.peace_anchor_y)

            if abs(dy) > 0.003:
                pyautogui.scroll(int(-dy * self.scroll_sensitivity))
                self.prev_scroll_y = py
                return None

            # If held steady without scrolling for 0.65s -> Right Click
            if (
                not self.right_clicked_this_hold
                and total_travel < 0.015
                and (now - self.peace_start_time) >= self.RIGHT_CLICK_HOLD
            ):
                pyautogui.rightClick()
                self.right_clicked_this_hold = True
                return "RIGHT CLICK"

            return None

        # 4. OPEN_PALM / NEUTRAL -> Pause Cursor (Clutch Disengage)
        else:
            self._reset_peace_state()
            return None