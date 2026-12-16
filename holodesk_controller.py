import math
import time
import numpy as np


class HoloDeskController:
    """
    HOLODESK SPATIAL WORKSHOP CONTROLLER (Phase 4 — Grid Snapping & Spatial Assembly):
    State Machine: IDLE -> HOVERING -> SELECTED -> GRABBED -> RELEASED
    - True 3D orthonormal palm-basis orientation (Pitch, Yaw, Roll)
    - Optional 0.5-unit 3D Grid Snapping + 15-degree rotation snapping
    - Proximity face-to-face magnetic snapping between workspace pieces
    - UI Priority Routing for Left Dock (Primitives), Right Dock (Actions/Assembly), & Color Bars
    - Full mouse hybrid cooperation (hand yields cleanly while mouse drags)
    - Hold FIST (1.5s) safety lock & OPEN_PALM clutch freeze
    """

    LOCK_HOLD_SECONDS = 1.5
    GRID_STEP = 0.5
    ROT_SNAP_DEG = 15.0
    PROXIMITY_SNAP_DIST = 0.95

    def __init__(self):
        self.state = "IDLE"  # IDLE | HOVERING | SELECTED | GRABBED | RELEASED

        self.target_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.target_rot = np.array([18.0, -28.0, 0.0], dtype=np.float32)
        self.target_scale = 1.4
        self.angular_vel = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # Phase 4: Snapping State
        self.grid_snap_enabled = False
        self.snap_candidate = None  # Nearest compatible Entity within snap range

        # Safety Lock & Clutch State
        self.is_locked = False
        self.fist_start_time = None
        self.lock_cooldown_until = 0.0
        self.lock_progress = 0.0

        # Toolbar UI Interaction Locks
        self.ui_pinch_hand = None
        self.color_scrub_hand = None
        self.color_scrub_target = None  # "hue" | "val"

        # Single-Hand Grab State
        self.grabbing_hand = None
        self.grab_start_pointer = None
        self.grab_start_depth = None
        self.grab_start_pos = None
        self.grab_start_angles = None
        self.grab_start_rot = None
        self.smoothed_angles = None

        # Dual-Hand Scale State
        self.dual_pinching = False
        self.dual_start_dist = None
        self.dual_start_scale = None
        self.dual_start_angle = None
        self.dual_start_roll = None

    @staticmethod
    def _hand_orientation(pts, handedness="Right"):
        wrist = pts[0]
        index_mcp = pts[5]
        middle_mcp = pts[9]
        pinky_mcp = pts[17]

        fwd = middle_mcp - wrist
        fwd_norm = np.linalg.norm(fwd)
        if fwd_norm < 1e-6:
            return np.zeros(3, dtype=np.float32)
        fwd = fwd / fwd_norm

        across = (pinky_mcp - index_mcp) if handedness == "Right" else (index_mcp - pinky_mcp)
        across_norm = np.linalg.norm(across)
        if across_norm < 1e-6:
            return np.zeros(3, dtype=np.float32)
        across = across / across_norm

        normal = np.cross(fwd, across)
        n_norm = np.linalg.norm(normal)
        if n_norm < 1e-6:
            return np.zeros(3, dtype=np.float32)
        normal = normal / n_norm

        pitch = math.degrees(math.asin(np.clip(-fwd[1], -1.0, 1.0)))
        yaw = math.degrees(math.atan2(normal[0] * 0.75 + fwd[0] * 0.5, -normal[2] + 1e-5))
        roll = math.degrees(math.atan2(across[1], across[0]))

        return np.array([pitch, yaw, roll], dtype=np.float32)

    @staticmethod
    def _wrap_angle_delta(delta):
        return (delta + 180.0) % 360.0 - 180.0

    def apply_snapping(self, pos, rot, selected_object=None, other_objects=None):
        """
        Applies optional 3D grid snapping and face-to-face proximity snapping
        between compatible workspace objects.
        """
        out_pos = pos.copy()
        out_rot = rot.copy()
        self.snap_candidate = None

        # 1. Grid Snapping (0.5 unit grid + 15 deg rotation increments)
        if self.grid_snap_enabled:
            out_pos = np.round(out_pos / self.GRID_STEP) * self.GRID_STEP
            out_rot = np.round(out_rot / self.ROT_SNAP_DEG) * self.ROT_SNAP_DEG

        # 2. Distance-Based Face-to-Face Proximity Snapping
        if selected_object is not None and other_objects:
            sel_r = float(selected_object.scale_x) * 0.5
            best_dist = self.PROXIMITY_SNAP_DIST
            best_snap_pos = None
            best_partner = None

            for other in other_objects:
                if other is selected_object:
                    continue
                other_pos = np.array([other.x, other.y, other.z], dtype=np.float32)
                other_r = float(other.scale_x) * 0.5
                contact_dist = sel_r + other_r

                # 6 cardinal face-to-face socket offsets around the neighbor object
                sockets = [
                    other_pos + np.array([contact_dist, 0.0, 0.0], dtype=np.float32),
                    other_pos + np.array([-contact_dist, 0.0, 0.0], dtype=np.float32),
                    other_pos + np.array([0.0, contact_dist, 0.0], dtype=np.float32),
                    other_pos + np.array([0.0, -contact_dist, 0.0], dtype=np.float32),
                    other_pos + np.array([0.0, 0.0, contact_dist], dtype=np.float32),
                    other_pos + np.array([0.0, 0.0, -contact_dist], dtype=np.float32),
                ]
                for sock in sockets:
                    d = float(np.linalg.norm(out_pos - sock))
                    if d < best_dist:
                        best_dist = d
                        best_snap_pos = sock
                        best_partner = other

            if best_snap_pos is not None:
                # Magnetic pull toward socket + flush rotation alignment
                if best_dist < 0.45:
                    out_pos = best_snap_pos
                    out_rot = np.array(
                        [best_partner.rotation_x, best_partner.rotation_y, best_partner.rotation_z],
                        dtype=np.float32,
                    )
                self.snap_candidate = best_partner

        return out_pos, out_rot

    def sync_from_entity(self, entity):
        self.target_pos = np.array([entity.x, entity.y, entity.z], dtype=np.float32)
        self.target_rot = np.array(
            [entity.rotation_x, entity.rotation_y, entity.rotation_z], dtype=np.float32
        )
        self.target_scale = float(entity.scale_x)
        self.angular_vel[:] = 0.0
        self.grabbing_hand = None
        self.dual_pinching = False
        self.smoothed_angles = None
        self.snap_candidate = None

    def reset_transform(self):
        self.target_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self.target_rot = np.array([18.0, -28.0, 0.0], dtype=np.float32)
        self.target_scale = 1.35
        self.angular_vel[:] = 0.0
        self.grabbing_hand = None
        self.dual_pinching = False

    def toggle_grid_snap(self):
        self.grid_snap_enabled = not self.grid_snap_enabled
        return self.grid_snap_enabled

    def toggle_lock(self):
        self.is_locked = not self.is_locked
        self.grabbing_hand = None
        self.dual_pinching = False
        self.ui_pinch_hand = None
        self.color_scrub_hand = None
        self.state = "IDLE"

    def update(
        self,
        events,
        hovered_button=None,
        hovered_action=None,
        color_hover_info=None,
        hovered_object=None,
        selected_object=None,
        other_objects=None,
        mouse_active=False,
        now=None,
    ):
        if now is None:
            now = time.time()

        if mouse_active:
            self.grabbing_hand = None
            self.dual_pinching = False
            self.state = "GRABBED"
            self.target_pos, self.target_rot = self.apply_snapping(
                self.target_pos, self.target_rot, selected_object, other_objects
            )
            snap_tag = f"  [SNAP -> {self.snap_candidate.name}]" if self.snap_candidate else ""
            return f"MOUSE CONTROL{snap_tag}", True, None

        poses = [e["pose"] for e in events]

        # 1. GLOBAL SAFETY LOCK (Hold FIST for 1.5s)
        if "FIST" in poses and not self.dual_pinching and now > self.lock_cooldown_until:
            if self.fist_start_time is None:
                self.fist_start_time = now
            elapsed = now - self.fist_start_time
            self.lock_progress = min(elapsed / self.LOCK_HOLD_SECONDS, 1.0)
            pct = int(self.lock_progress * 100)
            lock_action = "UNLOCKING" if self.is_locked else "LOCKING"
            if elapsed >= self.LOCK_HOLD_SECONDS:
                self.toggle_lock()
                self.fist_start_time = None
                self.lock_progress = 0.0
                self.lock_cooldown_until = now + 1.0
                return (
                    "SAFETY LOCK ENGAGED" if self.is_locked else "WORKSPACE UNLOCKED",
                    False,
                    None,
                )
            return f"HOLD FIST  //  {lock_action} ({pct}%)", False, None
        else:
            self.fist_start_time = None
            self.lock_progress = 0.0

        if self.is_locked:
            self.state = "IDLE"
            return "LOCKED  //  HOLD FIST 1.5s OR PRESS [T]", False, None

        # Clear single-shot UI pinch lock once that hand opens
        if self.ui_pinch_hand is not None:
            still_pinching = any(
                e["hand"] == self.ui_pinch_hand and e["pose"] == "PINCH" for e in events
            )
            if not still_pinching:
                self.ui_pinch_hand = None
            else:
                return "TOOLBAR  //  RELEASE PINCH", False, None

        # 2A. CONTINUOUS COLOR SPECTRUM SCRUBBING
        if self.color_scrub_hand is not None:
            active_scrub = next(
                (e for e in events if e["hand"] == self.color_scrub_hand and e["pose"] == "PINCH"),
                None,
            )
            if active_scrub is None:
                self.color_scrub_hand = None
                self.color_scrub_target = None
            else:
                if color_hover_info is not None:
                    return (
                        f"CUSTOM COLOR  //  {int(color_hover_info['ratio'] * 100)}%",
                        False,
                        {
                            "type": "color_pick",
                            "bar": self.color_scrub_target,
                            "ratio": color_hover_info["ratio"],
                        },
                    )
                return "CUSTOM COLOR  //  SCRUBBING", False, None

        if (
            color_hover_info is not None
            and self.grabbing_hand is None
            and not self.dual_pinching
        ):
            self.state = "HOVERING"
            if selected_object is None:
                return "SELECT AN OBJECT FIRST TO PICK COLOR", False, None
            for ev in events:
                if ev["hand"] == color_hover_info["hand"] and ev["pinch_state"] == "PINCH_START":
                    self.color_scrub_hand = ev["hand"]
                    self.color_scrub_target = color_hover_info["bar"]
                    return (
                        f"CUSTOM COLOR  //  {int(color_hover_info['ratio'] * 100)}%",
                        False,
                        {
                            "type": "color_pick",
                            "bar": color_hover_info["bar"],
                            "ratio": color_hover_info["ratio"],
                        },
                    )
            bar_label = "HUE SPECTRUM" if color_hover_info["bar"] == "hue" else "BRIGHTNESS"
            return f"COLOR PICKER  //  PINCH & SLIDE {bar_label}", False, None

        # 2B. LEFT DOCK PRIORITY: Primitive Spawner
        if hovered_button is not None and self.grabbing_hand is None and not self.dual_pinching:
            self.state = "HOVERING"
            for ev in events:
                if ev["pinch_state"] == "PINCH_START":
                    self.ui_pinch_hand = ev["hand"]
                    return (
                        f"SPAWNED  //  {hovered_button.upper()}",
                        False,
                        {"type": "spawn", "value": hovered_button},
                    )
            return f"CREATE  //  PINCH TO SPAWN {hovered_button.upper()}", False, None

        # 2C. RIGHT DOCK PRIORITY: Object & Assembly Actions
        if hovered_action is not None and self.grabbing_hand is None and not self.dual_pinching:
            self.state = "HOVERING"
            if selected_object is None and hovered_action != "Grid Snap":
                return "SELECT AN OBJECT FIRST TO MODIFY", False, None
            for ev in events:
                if ev["pinch_state"] == "PINCH_START":
                    self.ui_pinch_hand = ev["hand"]
                    return (
                        f"ACTION  //  {hovered_action.upper()}",
                        False,
                        {"type": "modify", "value": hovered_action},
                    )
            return f"ACTION  //  PINCH TO {hovered_action.upper()}", False, None

        # 3. OPEN-PALM CLUTCH PAUSE
        if "OPEN_PALM" in poses and not any(e["pose"] == "PINCH" for e in events):
            self.grabbing_hand = None
            self.dual_pinching = False
            self.state = "SELECTED" if selected_object else "IDLE"
            return "CLUTCH PAUSED  //  OPEN PALM", False, None

        pinched_hands = [e for e in events if e["pose"] == "PINCH"]

        # 4. TWO-HAND PINCH (SCALE + Z-ROLL)
        if len(pinched_hands) >= 2 and selected_object is not None:
            self.grabbing_hand = None
            self.state = "GRABBED"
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
                self.target_scale = float(np.clip(self.dual_start_scale * scale_factor, 0.4, 3.8))
                delta_angle = self._wrap_angle_delta(angle - self.dual_start_angle)
                self.target_rot[2] = self.dual_start_roll - delta_angle * 1.25

            return f"2-HAND SCALE  //  {self.target_scale:.2f}x", True, None
        else:
            self.dual_pinching = False

        # 5. SINGLE-HAND PINCH (Select hovered piece if needed, then responsive 6-DoF grab + snap)
        if len(pinched_hands) == 1:
            active = pinched_hands[0]
            hand_id = active["hand"]
            pts = active["smooth_landmarks"]
            ptr = np.array(active["pointer"], dtype=np.float32)
            palm_depth = float(np.linalg.norm(pts[0][:2] - pts[9][:2]))
            raw_angles = self._hand_orientation(pts, hand_id)

            if self.grabbing_hand is None:
                if hovered_object is not None and hovered_object is not selected_object:
                    return (
                        f"SELECTED  //  {hovered_object.name}",
                        False,
                        {"type": "select", "obj": hovered_object},
                    )
                if selected_object is None:
                    return "POINT AT A PIECE & PINCH TO GRAB", False, None

                self.grabbing_hand = hand_id
                self.grab_start_pointer = ptr
                self.grab_start_depth = palm_depth
                self.grab_start_pos = self.target_pos.copy()
                self.smoothed_angles = raw_angles.copy()
                self.grab_start_angles = raw_angles.copy()
                self.grab_start_rot = self.target_rot.copy()
                self.angular_vel[:] = 0.0
                self.state = "GRABBED"

            if self.grabbing_hand == hand_id and selected_object is not None:
                self.state = "GRABBED"
                dx = (ptr[0] - self.grab_start_pointer[0]) * 7.4
                dy = -(ptr[1] - self.grab_start_pointer[1]) * 5.0
                dz = -(palm_depth - self.grab_start_depth) * 14.0

                raw_pos = np.array(
                    [
                        float(np.clip(self.grab_start_pos[0] + dx, -3.2, 3.2)),
                        float(np.clip(self.grab_start_pos[1] + dy, -2.0, 2.3)),
                        float(np.clip(self.grab_start_pos[2] + dz, -3.0, 2.8)),
                    ],
                    dtype=np.float32,
                )

                self.smoothed_angles = 0.55 * raw_angles + 0.45 * self.smoothed_angles
                d_angles = np.array(
                    [
                        self._wrap_angle_delta(self.smoothed_angles[0] - self.grab_start_angles[0]),
                        self._wrap_angle_delta(self.smoothed_angles[1] - self.grab_start_angles[1]),
                        self._wrap_angle_delta(self.smoothed_angles[2] - self.grab_start_angles[2]),
                    ],
                    dtype=np.float32,
                )
                d_angles = np.where(np.abs(d_angles) < 1.0, 0.0, d_angles - np.sign(d_angles) * 1.0)

                raw_rot = np.array(
                    [
                        self.grab_start_rot[0] + d_angles[0] * 2.1,
                        self.grab_start_rot[1] - d_angles[1] * 2.3,
                        self.grab_start_rot[2] - d_angles[2] * 1.9,
                    ],
                    dtype=np.float32,
                )

                snapped_pos, snapped_rot = self.apply_snapping(
                    raw_pos, raw_rot, selected_object, other_objects
                )
                self.angular_vel = np.clip((snapped_rot - self.target_rot) * 8.0, -75.0, 75.0)
                self.target_pos = snapped_pos
                self.target_rot = snapped_rot

                snap_msg = f"  //  SNAP: {self.snap_candidate.name}" if self.snap_candidate else ""
                return f"GRABBED  //  {selected_object.name}{snap_msg}", True, None

        # 6. RELEASED / HOVERING / IDLE
        # 6. RELEASED / HOVERING / IDLE (Auto-stick if released while magnetically snapped)
        if self.grabbing_hand is not None:
            self.grabbing_hand = None
            self.state = "RELEASED"
            if self.snap_candidate is not None and selected_object is not None:
                partner = self.snap_candidate
                self.snap_candidate = None
                return (
                    f"STUCK TO  //  {partner.name}",
                    False,
                    {"type": "stick", "partner": partner},
                )

        if hovered_object is not None:
            self.state = "HOVERING"
            if hovered_object is not selected_object:
                return f"HOVERING  //  {hovered_object.name} (PINCH TO SELECT)", False, None
            return f"READY TO GRAB  //  {hovered_object.name}", False, None

        self.state = "SELECTED" if selected_object is not None else "IDLE"
        if selected_object is not None:
            return f"SELECTED: {selected_object.name}  //  READY", False, None
        return "READY  //  SPAWN A PRIMITIVE TO BEGIN", False, None