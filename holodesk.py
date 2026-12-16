import json
import os
import colorsys
import math
import time
import cv2
import numpy as np
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ursina import (
    Ursina,
    Entity,
    Mesh,
    Text,
    Texture,
    Button,
    color,
    window,
    camera,
    mouse,
    held_keys,
    scene,
    DirectionalLight,
    AmbientLight,
    lerp,
    Vec2,
    Vec3,
    application,
    destroy,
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
app = Ursina(
    title="HoloDesk - Spatial Workshop",
    borderless=False,
    development_mode=False,
)
window.color = color.rgb32(11, 14, 22)
window.fps_counter.enabled = False
window.exit_button.visible = False

# Studio Lighting
key_light = DirectionalLight(shadows=False)
key_light.look_at(Vec3(1, -1.2, 1))
key_light.color = color.rgb32(255, 255, 255)

fill_light = DirectionalLight(shadows=False)
fill_light.look_at(Vec3(-1, 0.5, -0.5))
fill_light.color = color.rgb32(95, 145, 210)

AmbientLight(color=color.rgb32(95, 110, 145))


# 3. Clean 3D Studio Reference Floor Grid
def build_grid_mesh(size=16, step=0.5):
    verts = []
    half = size * 0.5
    count = int(size / step) + 1
    for i in range(count):
        coord = -half + i * step
        verts.append(Vec3(coord, 0, -half))
        verts.append(Vec3(coord, 0, half))
        verts.append(Vec3(-half, 0, coord))
        verts.append(Vec3(half, 0, coord))
    return Mesh(vertices=verts, mode="line", thickness=1)


floor_base = Entity(
    model="plane",
    scale=(16, 1, 16),
    y=-2.45,
    color=color.rgb32(16, 20, 32),
)
floor_grid = Entity(
    model=build_grid_mesh(size=16, step=0.5),
    y=-2.44,
    color=color.rgba32(65, 95, 145, 65),
)


# 4. Procedural Lightweight 3D Primitive Mesh Builders
def build_pyramid_mesh():
    verts = [
        Vec3(-0.55, -0.5, -0.55),
        Vec3(0.55, -0.5, -0.55),
        Vec3(0.55, -0.5, 0.55),
        Vec3(-0.55, -0.5, 0.55),
        Vec3(0.0, 0.6, 0.0),
    ]
    tris = [
        (0, 1, 4),
        (1, 2, 4),
        (2, 3, 4),
        (3, 0, 4),
        (0, 3, 2),
        (0, 2, 1),
    ]
    mesh = Mesh(vertices=verts, triangles=tris, mode="triangle")
    mesh.generate_normals()
    return mesh


def build_cylinder_mesh(segments=28, radius=0.48, height=1.05):
    half_h = height * 0.5
    verts, tris = [], []
    for i in range(segments):
        ang = (2.0 * math.pi * i) / segments
        x, z = math.cos(ang) * radius, math.sin(ang) * radius
        verts.append(Vec3(x, half_h, z))
        verts.append(Vec3(x, -half_h, z))
    top_c = len(verts)
    verts.append(Vec3(0, half_h, 0))
    bot_c = len(verts)
    verts.append(Vec3(0, -half_h, 0))

    for i in range(segments):
        nxt = (i + 1) % segments
        t0, b0 = i * 2, i * 2 + 1
        t1, b1 = nxt * 2, nxt * 2 + 1
        tris.extend([(t0, t1, b1), (t0, b1, b0), (top_c, t1, t0), (bot_c, b0, b1)])

    mesh = Mesh(vertices=verts, triangles=tris, mode="triangle")
    mesh.generate_normals()
    return mesh


def build_torus_mesh(major_r=0.48, minor_r=0.17, major_seg=28, minor_seg=16):
    verts, tris = [], []
    for i in range(major_seg):
        theta = (2.0 * math.pi * i) / major_seg
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        for j in range(minor_seg):
            phi = (2.0 * math.pi * j) / minor_seg
            cos_p, sin_p = math.cos(phi), math.sin(phi)
            r = major_r + minor_r * cos_p
            verts.append(Vec3(r * cos_t, minor_r * sin_p, r * sin_t))

    for i in range(major_seg):
        i_next = (i + 1) % major_seg
        for j in range(minor_seg):
            j_next = (j + 1) % minor_seg
            a = i * minor_seg + j
            b = i_next * minor_seg + j
            c = i_next * minor_seg + j_next
            d = i * minor_seg + j_next
            tris.extend([(a, b, c), (a, c, d)])

    mesh = Mesh(vertices=verts, triangles=tris, mode="triangle")
    mesh.generate_normals()
    return mesh


def create_primitive_model(prim_type):
    if prim_type == "Cube":
        return "cube"
    elif prim_type == "Sphere":
        return "sphere"
    elif prim_type == "Pyramid":
        return build_pyramid_mesh()
    elif prim_type == "Cylinder":
        return build_cylinder_mesh()
    elif prim_type == "Torus":
        return build_torus_mesh()
    return "cube"


def build_hue_gradient_texture(width=256, height=16):
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for x in range(width):
        h = x / max(width - 1, 1)
        r, g, b = colorsys.hsv_to_rgb(h, 0.90, 1.0)
        arr[:, x] = (int(r * 255), int(g * 255), int(b * 255))
    return Texture(Image.fromarray(arr))


def build_tone_gradient_texture(hue=0.55, width=256, height=16):
    arr = np.zeros((height, width, 3), dtype=np.uint8)
    for x in range(width):
        t = x / max(width - 1, 1)
        if t < 0.5:
            sat = 0.92
            val = 0.15 + (t / 0.5) * 0.85
        else:
            sat = 0.92 * (1.0 - ((t - 0.5) / 0.5) * 0.85)
            val = 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        arr[:, x] = (int(r * 255), int(g * 255), int(b * 255))
    return Texture(Image.fromarray(arr))


def hsv_tone_to_rgb32(hue, tone):
    if tone < 0.5:
        sat = 0.92
        val = 0.15 + (tone / 0.5) * 0.85
    else:
        sat = 0.92 * (1.0 - ((tone - 0.5) / 0.5) * 0.85)
        val = 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
    rgb_tuple = (int(round(r * 255)), int(round(g * 255)), int(round(b * 255)))
    return color.rgb32(*rgb_tuple), rgb_tuple


PRIMITIVE_SPECS = {
    "Cube": {"hue": 0.55, "tone": 0.50, "color": color.rgb32(56, 189, 248), "scale": 1.25},
    "Sphere": {"hue": 0.42, "tone": 0.50, "color": color.rgb32(52, 211, 153), "scale": 1.35},
    "Pyramid": {"hue": 0.11, "tone": 0.50, "color": color.rgb32(251, 191, 36), "scale": 1.35},
    "Cylinder": {"hue": 0.72, "tone": 0.52, "color": color.rgb32(167, 139, 250), "scale": 1.3},
    "Torus": {"hue": 0.91, "tone": 0.52, "color": color.rgb32(244, 114, 182), "scale": 1.35},
}

# 5. Workspace Object Registry, Metadata & Assembly Helpers
workspace_objects = []
object_meta = {}
selected_object = None
hovered_object = None
spawn_counter = 0

selection_ring = Entity(
    model="circle",
    scale=1.9,
    rotation=(90, 0, 0),
    color=color.rgb32(250, 204, 21),
    double_sided=True,
    enabled=False,
)
hover_ring = Entity(
    model="circle",
    scale=1.8,
    rotation=(90, 0, 0),
    color=color.rgba32(56, 189, 248, 170),
    double_sided=True,
    enabled=False,
)
snap_tether = Entity(
    model="cube",
    scale=(0.028, 0.028, 1.0),
    color=color.rgb32(52, 211, 153),
    enabled=False,
)


def get_top_level_objects():
    """Returns only unattached root workspace objects (excludes grouped child parts)."""
    return [obj for obj in workspace_objects if obj.parent == scene]


def get_attached_members(root_obj):
    """Returns workspace objects attached as children of root_obj."""
    return [c for c in root_obj.children if c in workspace_objects]


def apply_custom_color(target_obj, hue=None, tone=None):
    if target_obj is None:
        return
    meta = object_meta.get(target_obj)
    if meta is None:
        return

    if hue is not None:
        meta["hue"] = float(np.clip(hue, 0.0, 1.0))
        tone_bar.texture = build_tone_gradient_texture(meta["hue"])
    if tone is not None:
        meta["tone"] = float(np.clip(tone, 0.0, 1.0))

    new_col, rgb_tuple = hsv_tone_to_rgb32(meta["hue"], meta["tone"])

    if meta.get("core_child") is not None:
        meta["core_child"].color = new_col
    else:
        target_obj.color = new_col

    color_swatch.color = new_col
    rgb_readout.text = f"RGB({rgb_tuple[0]}, {rgb_tuple[1]}, {rgb_tuple[2]})"
    hue_cursor.x = -0.48 + meta["hue"] * 0.96
    tone_cursor.x = -0.48 + meta["tone"] * 0.96


def refresh_action_dock_state():
    has_sel = selected_object is not None
    members = get_attached_members(selected_object) if has_sel else []
    grp_tag = f" [+{len(members)}]" if members else ""

    action_dock_title.text = (
        f"MODIFY: {selected_object.name.upper()}{grp_tag}" if has_sel else "OBJECT ACTIONS"
    )
    action_dock_title.color = (
        color.rgb32(250, 204, 21) if has_sel else color.rgb32(100, 116, 139)
    )
    for item in action_buttons:
        btn = item["btn"]
        act = item["name"]
        if act == "Grid Snap":
            btn.color = (
                color.rgb32(24, 92, 118) if holo.grid_snap_enabled else color.rgb32(28, 36, 56)
            )
            item["label"].text = "Grid Snap: ON" if holo.grid_snap_enabled else "Grid Snap: OFF"
            item["label"].color = color.rgb32(241, 245, 249)
            continue

        if not has_sel:
            btn.color = color.rgb32(20, 25, 38)
            item["label"].color = color.rgb32(100, 116, 139)
        else:
            if not btn.hovered:
                btn.color = color.rgb32(28, 36, 56)
            item["label"].color = color.rgb32(241, 245, 249)

    if has_sel and selected_object in object_meta:
        meta = object_meta[selected_object]
        apply_custom_color(selected_object, meta["hue"], meta["tone"])


def select_object(obj):
    global selected_object
    # If user clicked a grouped child piece, select its top-level assembly parent
    if obj is not None and obj.parent in workspace_objects:
        obj = obj.parent

    selected_object = obj
    if obj is not None:
        holo.sync_from_entity(obj)
        members = get_attached_members(obj)
        grp_info = f" (Group of {1 + len(members)})" if members else ""
        active_obj_label.text = (
            f"SELECTED: {obj.name}{grp_info}   |   SCENE PARTS: {len(workspace_objects)}"
        )
    else:
        active_obj_label.text = f"SELECTED: NONE   |   SCENE PARTS: {len(workspace_objects)}"
    refresh_action_dock_state()


# Starter Holo-Core Piece
starter_root = Entity(
    name="HoloCore_0",
    position=(0.0, 0.0, 0.0),
    rotation=(18, -28, 0),
    scale=1.4,
    collider="box",
)
starter_core = Entity(parent=starter_root, model="cube", scale=1.0, color=color.rgb32(56, 189, 248))
starter_cage = Entity(
    parent=starter_root, model="cube", scale=1.34, color=color.rgba32(255, 255, 255, 75), wireframe=True
)
starter_ring = Entity(
    parent=starter_root,
    model="circle",
    scale=1.85,
    rotation=(72, 0, 0),
    color=color.rgb32(250, 204, 21),
    double_sided=True,
)
workspace_objects.append(starter_root)
object_meta[starter_root] = {
    "prim_type": "HoloCore",
    "hue": 0.55,
    "tone": 0.50,
    "wireframe": False,
    "core_child": starter_core,
}


def spawn_primitive(prim_type):
    global spawn_counter
    spawn_counter += 1
    spec = PRIMITIVE_SPECS[prim_type]

    angle = (spawn_counter - 1) * 1.15
    radius = 1.25 if len(workspace_objects) > 0 else 0.0
    spawn_x = math.cos(angle) * radius
    spawn_y = 0.15 + math.sin(angle) * (radius * 0.5)

    start_col, _ = hsv_tone_to_rgb32(spec["hue"], spec["tone"])
    obj = Entity(
        name=f"{prim_type}_{spawn_counter}",
        model=create_primitive_model(prim_type),
        position=(spawn_x, spawn_y, 0.0),
        rotation=(18, -28, 0),
        scale=spec["scale"],
        color=start_col,
        wireframe=False,
        collider="box",
    )
    workspace_objects.append(obj)
    object_meta[obj] = {
        "prim_type": prim_type,
        "hue": spec["hue"],
        "tone": spec["tone"],
        "wireframe": False,
        "core_child": None,
    }
    select_object(obj)
    return obj


# 6. MODULE C & D: Object Modification + Grid Snap + Group Attachment
def attach_selected_to_nearest():
    """Attaches selected_object as a child of the nearest root assembly using world_parent."""
    if selected_object is None:
        return

    # Prefer active snap candidate, otherwise find nearest top-level object within 2.4 units
    target_parent = holo.snap_candidate
    if target_parent is None or target_parent is selected_object:
        best_dist = 2.4
        for candidate in get_top_level_objects():
            if candidate is selected_object:
                continue
            d = (candidate.world_position - selected_object.world_position).length()
            if d < best_dist:
                best_dist = d
                target_parent = candidate

    if target_parent is None:
        status_badge.text = "ATTACH  //  MOVE CLOSER TO ANOTHER PIECE FIRST"
        return

    child_piece = selected_object
    # Preserve exact world position, rotation, and scale when parenting
    child_piece.world_parent = target_parent
    select_object(target_parent)
    status_badge.text = f"GROUPED  //  {child_piece.name} ATTACHED TO {target_parent.name}"


def ungroup_selected():
    """Detaches all grouped workspace members back into independent root objects."""
    if selected_object is None:
        return
    members = get_attached_members(selected_object)
    if not members:
        status_badge.text = f"UNGROUP  //  {selected_object.name} HAS NO ATTACHED PARTS"
        return

    count = len(members)
    for member in members:
        member.world_parent = scene
    select_object(selected_object)
    status_badge.text = f"UNGROUPED  //  RELEASED {count} PART(S)"


def modify_selected_object(action_name):
    global spawn_counter

    if action_name == "Grid Snap":
        enabled = holo.toggle_grid_snap()
        floor_grid.color = (
            color.rgba32(56, 189, 248, 125) if enabled else color.rgba32(65, 95, 145, 65)
        )
        refresh_action_dock_state()
        status_badge.text = f"GRID SNAP  //  {'ENABLED (0.5u)' if enabled else 'OFF'}"
        return
    if action_name == "Save":
        scene_data = []
        for idx, obj in enumerate(workspace_objects):
            m = object_meta.get(obj, {})
            parent_idx = workspace_objects.index(obj.parent) if obj.parent in workspace_objects else None
            scene_data.append({
                "name": obj.name,
                "prim_type": m.get("prim_type", "Cube"),
                "pos": [round(obj.x, 4), round(obj.y, 4), round(obj.z, 4)],
                "rot": [round(obj.rotation_x, 2), round(obj.rotation_y, 2), round(obj.rotation_z, 2)],
                "scale": round(obj.scale_x, 4),
                "hue": m.get("hue", 0.55),
                "tone": m.get("tone", 0.50),
                "wireframe": m.get("wireframe", False),
                "parent_idx": parent_idx,
            })
        with open("workshop_scene.json", "w", encoding="utf-8") as f:
            json.dump(scene_data, f, indent=2)
        status_badge.text = f"SAVED  //  {len(scene_data)} PARTS -> workshop_scene.json"
        return

    if action_name == "Load":
        if not os.path.exists("workshop_scene.json"):
            status_badge.text = "LOAD  //  NO workshop_scene.json FOUND YET"
            return
        for obj in list(workspace_objects):
            destroy(obj)
        workspace_objects.clear()
        object_meta.clear()

        with open("workshop_scene.json", "r", encoding="utf-8") as f:
            scene_data = json.load(f)

        loaded_objs = []
        for item in scene_data:
            pt = item["prim_type"]
            col, _ = hsv_tone_to_rgb32(item["hue"], item["tone"])
            if pt == "HoloCore":
                obj = Entity(name=item["name"], position=tuple(item["pos"]), rotation=tuple(item["rot"]), scale=item["scale"], collider="box")
                c_core = Entity(parent=obj, model="cube", scale=1.0, color=col, wireframe=item["wireframe"])
                Entity(parent=obj, model="cube", scale=1.34, color=color.rgba32(255, 255, 255, 75), wireframe=True)
                Entity(parent=obj, model="circle", scale=1.85, rotation=(72, 0, 0), color=color.rgb32(250, 204, 21), double_sided=True)
                meta = {"prim_type": "HoloCore", "hue": item["hue"], "tone": item["tone"], "wireframe": item["wireframe"], "core_child": c_core}
            else:
                obj = Entity(name=item["name"], model=create_primitive_model(pt), position=tuple(item["pos"]), rotation=tuple(item["rot"]), scale=item["scale"], color=col, wireframe=item["wireframe"], collider="box")
                meta = {"prim_type": pt, "hue": item["hue"], "tone": item["tone"], "wireframe": item["wireframe"], "core_child": None}
            workspace_objects.append(obj)
            object_meta[obj] = meta
            loaded_objs.append((obj, item["parent_idx"]))

        for obj, p_idx in loaded_objs:
            if p_idx is not None and 0 <= p_idx < len(workspace_objects):
                obj.parent = workspace_objects[p_idx]

        roots = get_top_level_objects()
        select_object(roots[-1] if roots else None)
        status_badge.text = f"LOADED  //  {len(workspace_objects)} PARTS FROM JSON"
        return
    if selected_object is None:
        return

    if action_name == "Attach":
        attach_selected_to_nearest()
        return

    if action_name == "Ungroup":
        ungroup_selected()
        return

    meta = object_meta.get(selected_object)
    if meta is None:
        return

    if action_name == "Clone":
        spawn_counter += 1
        prim_type = meta["prim_type"]
        offset_pos = (
            float(np.clip(selected_object.x + 0.65, -3.0, 3.0)),
            float(np.clip(selected_object.y - 0.35, -1.9, 2.2)),
            selected_object.z,
        )
        cur_col, _ = hsv_tone_to_rgb32(meta["hue"], meta["tone"])
        if prim_type == "HoloCore":
            clone = Entity(
                name=f"HoloCore_{spawn_counter}",
                position=offset_pos,
                rotation=selected_object.rotation,
                scale=selected_object.scale,
                collider="box",
            )
            c_core = Entity(
                parent=clone, model="cube", scale=1.0, color=cur_col, wireframe=meta["wireframe"]
            )
            Entity(
                parent=clone,
                model="cube",
                scale=1.34,
                color=color.rgba32(255, 255, 255, 75),
                wireframe=True,
            )
            Entity(
                parent=clone,
                model="circle",
                scale=1.85,
                rotation=(72, 0, 0),
                color=color.rgb32(250, 204, 21),
                double_sided=True,
            )
            clone_meta = dict(meta)
            clone_meta["core_child"] = c_core
        else:
            clone = Entity(
                name=f"{prim_type}_{spawn_counter}",
                model=create_primitive_model(prim_type),
                position=offset_pos,
                rotation=selected_object.rotation,
                scale=selected_object.scale,
                color=cur_col,
                wireframe=meta["wireframe"],
                collider="box",
            )
            clone_meta = dict(meta)
            clone_meta["core_child"] = None

        workspace_objects.append(clone)
        object_meta[clone] = clone_meta
        select_object(clone)
        status_badge.text = f"CLONED  //  {clone.name}"

    elif action_name == "Delete":
        target = selected_object
        deleted_name = target.name
        # Clean up any grouped workspace members inside this assembly
        for member in get_attached_members(target):
            if member in workspace_objects:
                workspace_objects.remove(member)
            object_meta.pop(member, None)
        if target in workspace_objects:
            workspace_objects.remove(target)
        object_meta.pop(target, None)
        destroy(target)
        roots = get_top_level_objects()
        next_obj = roots[-1] if roots else None
        select_object(next_obj)
        status_badge.text = f"DELETED  //  {deleted_name}"

    elif action_name == "Wireframe":
        meta["wireframe"] = not meta["wireframe"]
        wf = meta["wireframe"]
        if meta.get("core_child") is not None:
            meta["core_child"].wireframe = wf
        else:
            selected_object.wireframe = wf
        for member in get_attached_members(selected_object):
            member.wireframe = wf
        status_badge.text = f"WIREFRAME  //  {'ON' if wf else 'OFF'} ({selected_object.name})"

    elif action_name == "Reset":
        holo.reset_transform()
        status_badge.text = f"RESET  //  {selected_object.name}"


# 7. LEFT DOCK (Create Primitive) & RIGHT DOCK (Color Spectrum + Actions + Assembly)
LEFT_DOCK_X = -0.76
RIGHT_DOCK_X = 0.75
DOCK_W = 0.23
BTN_H = 0.041
BTN_GAP = 0.049

# Left Dock: Primitives
PRIMITIVE_NAMES = ["Cube", "Sphere", "Pyramid", "Cylinder", "Torus"]
left_dock = Entity(
    parent=camera.ui,
    model="quad",
    position=(LEFT_DOCK_X, 0.04),
    scale=(DOCK_W + 0.03, 0.43),
    color=color.rgba32(18, 24, 38, 225),
)
Entity(
    parent=left_dock,
    model="quad",
    position=(0, 0, 0.01),
    scale=(1.015, 1.01),
    color=color.rgba32(70, 95, 140, 120),
)
Text(
    parent=camera.ui,
    text="CREATE PRIMITIVE",
    position=(LEFT_DOCK_X - 0.102, 0.226),
    scale=0.70,
    color=color.rgb32(148, 163, 184),
)

toolbar_buttons = []
start_ui_y = 0.162
for idx, name in enumerate(PRIMITIVE_NAMES):
    by = start_ui_y - idx * 0.066
    accent_col = PRIMITIVE_SPECS[name]["color"]
    btn = Button(
        parent=camera.ui,
        position=(LEFT_DOCK_X, by),
        scale=(DOCK_W, 0.054),
        color=color.rgb32(28, 36, 56),
        highlight_color=color.rgb32(42, 56, 86),
        pressed_color=color.rgb32(56, 189, 248),
        on_click=lambda n=name: spawn_primitive(n),
    )
    Entity(
        parent=btn,
        model="quad",
        position=(-0.455, 0, -0.01),
        scale=(0.032, 0.72),
        color=accent_col,
    )
    Text(
        parent=btn,
        text=name,
        position=(-0.36, 0.14, -0.02),
        scale=(3.5, 14.8),
        color=color.rgb32(241, 245, 249),
    )
    toolbar_buttons.append(
        {
            "name": name,
            "btn": btn,
            "x": LEFT_DOCK_X,
            "y": by,
            "half_w": DOCK_W * 0.54,
            "half_h": 0.054 * 0.56,
        }
    )

# Right Dock: Custom HSV Color Picker + Object & Assembly Actions
right_dock = Entity(
    parent=camera.ui,
    model="quad",
    position=(RIGHT_DOCK_X, 0.08),
    scale=(DOCK_W + 0.03, 0.65),
    color=color.rgba32(18, 24, 38, 225),
)
Entity(
    parent=right_dock,
    model="quad",
    position=(0, 0, 0.01),
    scale=(1.015, 1.01),
    color=color.rgba32(70, 95, 140, 120),
)
action_dock_title = Text(
    parent=camera.ui,
    text="OBJECT ACTIONS",
    position=(RIGHT_DOCK_X - 0.104, 0.382),
    scale=0.64,
    color=color.rgb32(250, 204, 21),
)

color_swatch = Entity(
    parent=camera.ui,
    model="quad",
    position=(RIGHT_DOCK_X - 0.088, 0.346),
    scale=(0.032, 0.024),
    color=color.rgb32(56, 189, 248),
)
rgb_readout = Text(
    parent=camera.ui,
    text="RGB(56, 189, 248)",
    position=(RIGHT_DOCK_X - 0.062, 0.352),
    scale=0.56,
    color=color.rgb32(203, 213, 225),
)

HUE_BAR_Y = 0.310
TONE_BAR_Y = 0.270
BAR_W = DOCK_W
BAR_H = 0.026

hue_bar = Button(
    parent=camera.ui,
    position=(RIGHT_DOCK_X, HUE_BAR_Y),
    scale=(BAR_W, BAR_H),
    texture=build_hue_gradient_texture(),
    color=color.white,
    highlight_color=color.white,
    pressed_color=color.white,
)
hue_cursor = Entity(
    parent=hue_bar,
    model="quad",
    position=(0.05, 0, -0.02),
    scale=(0.024, 1.25),
    color=color.white,
)

tone_bar = Button(
    parent=camera.ui,
    position=(RIGHT_DOCK_X, TONE_BAR_Y),
    scale=(BAR_W, BAR_H),
    texture=build_tone_gradient_texture(0.55),
    color=color.white,
    highlight_color=color.white,
    pressed_color=color.white,
)
tone_cursor = Entity(
    parent=tone_bar,
    model="quad",
    position=(0.0, 0, -0.02),
    scale=(0.024, 1.25),
    color=color.white,
)

ACTION_SPECS = [
    ("Grid Snap", color.rgb32(56, 189, 248)),
    ("Attach", color.rgb32(45, 212, 191)),
    ("Ungroup", color.rgb32(148, 163, 184)),
    ("Clone", color.rgb32(52, 211, 153)),
    ("Wireframe", color.rgb32(167, 139, 250)),
    ("Save", color.rgb32(96, 165, 250)),
    ("Load", color.rgb32(129, 140, 248)),
    ("Reset", color.rgb32(251, 191, 36)),
    ("Delete", color.rgb32(248, 113, 113)),
]

action_buttons = []
action_start_y = 0.214
for idx, (act_name, act_col) in enumerate(ACTION_SPECS):
    by = action_start_y - idx * BTN_GAP
    btn = Button(
        parent=camera.ui,
        position=(RIGHT_DOCK_X, by),
        scale=(DOCK_W, BTN_H),
        color=color.rgb32(28, 36, 56),
        highlight_color=color.rgb32(42, 56, 86),
        pressed_color=act_col,
        on_click=lambda a=act_name: modify_selected_object(a),
    )
    Entity(
        parent=btn,
        model="quad",
        position=(-0.455, 0, -0.01),
        scale=(0.032, 0.72),
        color=act_col,
    )
    lbl = Text(
        parent=btn,
        text="Grid Snap: OFF" if act_name == "Grid Snap" else act_name,
        position=(-0.36, 0.14, -0.02),
        scale=(3.4, 18.2),
        color=color.rgb32(241, 245, 249),
    )
    action_buttons.append(
        {
            "name": act_name,
            "btn": btn,
            "label": lbl,
            "x": RIGHT_DOCK_X,
            "y": by,
            "half_w": DOCK_W * 0.54,
            "half_h": BTN_H * 0.56,
        }
    )


def check_docks_hover(hand_events_ui):
    color_hover_info = None
    for hand_name, hx, hy in hand_events_ui:
        if abs(hx - RIGHT_DOCK_X) <= (BAR_W * 0.54):
            ratio = float(np.clip((hx - (RIGHT_DOCK_X - BAR_W * 0.5)) / BAR_W, 0.0, 1.0))
            if abs(hy - HUE_BAR_Y) <= (BAR_H * 0.75):
                color_hover_info = {"bar": "hue", "ratio": ratio, "hand": hand_name}
                break
            elif abs(hy - TONE_BAR_Y) <= (BAR_H * 0.75):
                color_hover_info = {"bar": "val", "ratio": ratio, "hand": hand_name}
                break

    hovered_spawn = None
    for item in toolbar_buttons:
        btn = item["btn"]
        hand_hit = any(
            abs(hx - item["x"]) <= item["half_w"] and abs(hy - item["y"]) <= item["half_h"]
            for _, hx, hy in hand_events_ui
        )
        if hand_hit:
            hovered_spawn = item["name"]
            btn.color = color.rgb32(45, 65, 102)
        elif not btn.hovered:
            btn.color = color.rgb32(28, 36, 56)

    hovered_act = None
    for item in action_buttons:
        btn = item["btn"]
        act = item["name"]
        hand_hit = any(
            abs(hx - item["x"]) <= item["half_w"] and abs(hy - item["y"]) <= item["half_h"]
            for _, hx, hy in hand_events_ui
        )
        if hand_hit:
            hovered_act = act
            if selected_object is not None or act == "Grid Snap":
                btn.color = color.rgb32(45, 65, 102)
        elif not btn.hovered:
            if act == "Grid Snap":
                btn.color = (
                    color.rgb32(24, 92, 118) if holo.grid_snap_enabled else color.rgb32(28, 36, 56)
                )
            elif selected_object is not None:
                btn.color = color.rgb32(28, 36, 56)

    return hovered_spawn, hovered_act, color_hover_info


# 8. Hand Cursors (2D UI Reticles + 3D Depth Indicators)
ui_hand_reticles = {
    "Left": Entity(
        parent=camera.ui,
        model="circle",
        scale=0.018,
        color=color.rgb32(56, 189, 248),
        enabled=False,
    ),
    "Right": Entity(
        parent=camera.ui,
        model="circle",
        scale=0.018,
        color=color.rgb32(56, 189, 248),
        enabled=False,
    ),
}
hand_cursors_3d = {
    "Left": Entity(model="sphere", scale=0.11, color=color.rgba32(56, 189, 248, 180), enabled=False),
    "Right": Entity(model="sphere", scale=0.11, color=color.rgba32(56, 189, 248, 180), enabled=False),
}
scale_tether = Entity(model="cube", scale=(0.025, 0.025, 1.0), color=color.rgb32(250, 204, 21), enabled=False)

# 9. Clean Top & Bottom Studio Status Bars
top_bar = Entity(
    parent=camera.ui,
    model="quad",
    position=(0, 0.455),
    scale=(1.76, 0.055),
    color=color.rgba32(16, 21, 34, 215),
)
status_badge = Text(
    parent=camera.ui,
    text="HOLODESK STUDIO  //  READY",
    position=(-0.85, 0.464),
    scale=0.84,
    color=color.rgb32(250, 204, 21),
)
active_obj_label = Text(
    parent=camera.ui,
    text="SELECTED: HoloCore_0   |   SCENE PARTS: 1",
    position=(-0.10, 0.464),
    scale=0.74,
    color=color.rgb32(148, 226, 213),
)
hand_readout = Text(
    parent=camera.ui,
    text="HANDS: STANDBY",
    position=(0.54, 0.464),
    scale=0.72,
    color=color.rgb32(125, 211, 252),
)

help_text = Text(
    parent=camera.ui,
    text="ASSEMBLY: [G] Grid Snap  [A] Attach Group  [U] Ungroup   |   EDIT: [D] Clone  [W] Wire  [R] Reset  [Del] Delete   |   MOUSE: Drag / Right-Drag / Scroll",
    position=(-0.85, -0.465),
    scale=0.60,
    color=color.rgb32(148, 163, 184),
)

# Corner Picture-in-Picture Webcam Feed (Bottom-Right below Actions Dock)
init_img = Image.fromarray(np.zeros((180, 240, 3), dtype=np.uint8))
pip_panel = Entity(
    parent=camera.ui,
    model="quad",
    texture=Texture(init_img),
    scale=(0.22, 0.16),
    position=(RIGHT_DOCK_X, -0.355),
)
last_pip_update = 0.0

CONNECTIONS = vision.HandLandmarksConnections.HAND_CONNECTIONS

mouse_drag_mode = None
mouse_drag_offset = Vec3(0, 0, 0)

select_object(starter_root)


def draw_pip_skeleton(frame, events):
    small = cv2.resize(frame, (240, 180))
    h, w, _ = small.shape
    for ev in events:
        pts = [(int(p[0] * w), int(p[1] * h)) for p in ev["smooth_landmarks"]]
        c = (56, 189, 248) if ev["pose"] == "PINCH" else (210, 220, 235)
        for conn in CONNECTIONS:
            cv2.line(small, pts[conn.start], pts[conn.end], c, 1, cv2.LINE_AA)
        for i in (4, 8):
            cv2.circle(small, pts[i], 3, (250, 204, 21), -1, cv2.LINE_AA)
    cv2.rectangle(small, (0, 0), (w - 1, h - 1), (65, 85, 120), 1)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


def cleanup_and_exit():
    if cap.isOpened():
        cap.release()
    try:
        detector.close()
    except Exception:
        pass
    application.quit()


def find_closest_object_to_world_xy(wx, wy, max_radius=1.15):
    best_obj = None
    best_dist = max_radius
    for obj in workspace_objects:
        wp = obj.world_position
        d = math.hypot(wp.x - wx, wp.y - wy)
        if d < best_dist:
            best_dist = d
            best_obj = obj
    return best_obj


def input(key):
    global mouse_drag_mode, mouse_drag_offset

    if key == "left mouse down":
        if mouse.hovered_entity == hue_bar and selected_object is not None:
            mouse_drag_mode = "hue"
            ratio = float(np.clip((mouse.x - (RIGHT_DOCK_X - BAR_W * 0.5)) / BAR_W, 0.0, 1.0))
            apply_custom_color(selected_object, hue=ratio)
        elif mouse.hovered_entity == tone_bar and selected_object is not None:
            mouse_drag_mode = "val"
            ratio = float(np.clip((mouse.x - (RIGHT_DOCK_X - BAR_W * 0.5)) / BAR_W, 0.0, 1.0))
            apply_custom_color(selected_object, tone=ratio)
        elif mouse.hovered_entity in workspace_objects:
            select_object(mouse.hovered_entity)
            mouse_drag_mode = "move"
            wx = mouse.x * 8.2
            wy = mouse.y * 5.0
            mouse_drag_offset = Vec3(selected_object.x - wx, selected_object.y - wy, 0)

    elif key == "left mouse up":
        was_moving = mouse_drag_mode == "move"
        if mouse_drag_mode in ("move", "hue", "val"):
            mouse_drag_mode = None
        if was_moving and holo.snap_candidate is not None:
            attach_selected_to_nearest()

    elif key == "right mouse down":
        if selected_object is not None:
            mouse_drag_mode = "rotate"

    elif key == "right mouse up":
        if mouse_drag_mode == "rotate":
            mouse_drag_mode = None

    elif key == "scroll up" and selected_object is not None:
        if held_keys["shift"]:
            holo.target_pos[2] = float(np.clip(holo.target_pos[2] + 0.35, -3.0, 2.8))
        else:
            holo.target_scale = float(np.clip(holo.target_scale + 0.12, 0.4, 3.8))

    elif key == "scroll down" and selected_object is not None:
        if held_keys["shift"]:
            holo.target_pos[2] = float(np.clip(holo.target_pos[2] - 0.35, -3.0, 2.8))
        else:
            holo.target_scale = float(np.clip(holo.target_scale - 0.12, 0.4, 3.8))

    elif key == "g":
        modify_selected_object("Grid Snap")

    elif key == "a":
        modify_selected_object("Attach")

    elif key == "u":
        modify_selected_object("Ungroup")

    elif key == "d":
        modify_selected_object("Clone")

    elif key in ("delete", "backspace"):
        modify_selected_object("Delete")

    elif key == "w":
        modify_selected_object("Wireframe")

    elif key == "r":
        modify_selected_object("Reset")

    elif key == "t":
        holo.toggle_lock()

    elif key == "escape":
        cleanup_and_exit()


def update():
    global hovered_object, last_pip_update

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

    if events:
        hand_readout.text = "  |  ".join(f"{e['hand'].upper()}: {e['pose']}" for e in events)
    else:
        hand_readout.text = "HANDS: STANDBY"

    # 1. Mouse Dragging / Rotation / Spectrum Scrubbing
    if mouse_drag_mode == "move" and selected_object is not None:
        wx = mouse.x * 8.2 + mouse_drag_offset.x
        wy = mouse.y * 5.0 + mouse_drag_offset.y
        holo.target_pos[0] = float(np.clip(wx, -3.2, 3.2))
        holo.target_pos[1] = float(np.clip(wy, -2.0, 2.3))
    elif mouse_drag_mode == "rotate" and selected_object is not None:
        holo.target_rot[1] -= mouse.velocity[0] * 260.0
        holo.target_rot[0] += mouse.velocity[1] * 260.0
    elif mouse_drag_mode == "hue" and selected_object is not None:
        ratio = float(np.clip((mouse.x - (RIGHT_DOCK_X - BAR_W * 0.5)) / BAR_W, 0.0, 1.0))
        apply_custom_color(selected_object, hue=ratio)
    elif mouse_drag_mode == "val" and selected_object is not None:
        ratio = float(np.clip((mouse.x - (RIGHT_DOCK_X - BAR_W * 0.5)) / BAR_W, 0.0, 1.0))
        apply_custom_color(selected_object, tone=ratio)

    # 2. Update 2D UI Reticles & 3D Hand Cursors
    hand_events_ui = []
    pinched_3d_points = []
    primary_world_xy = None

    for side in ("Left", "Right"):
        ui_hand_reticles[side].enabled = False
        hand_cursors_3d[side].enabled = False

    for ev in events:
        side = ev["hand"]
        px, py = ev["pointer"]
        is_p = ev["pose"] == "PINCH"

        ui_x = (px - 0.5) * window.aspect_ratio
        ui_y = -(py - 0.5)
        hand_events_ui.append((side, ui_x, ui_y))

        if side in ui_hand_reticles:
            reticle = ui_hand_reticles[side]
            reticle.enabled = True
            reticle.position = Vec2(ui_x, ui_y)
            reticle.color = color.rgb32(250, 204, 21) if is_p else color.rgb32(56, 189, 248)
            reticle.scale = 0.024 if is_p else 0.015

        wx = (px - 0.5) * 8.2
        wy = -(py - 0.5) * 5.0
        if primary_world_xy is None:
            primary_world_xy = (wx, wy)

        if side in hand_cursors_3d:
            hc = hand_cursors_3d[side]
            hc.enabled = True
            hc.position = Vec3(wx, wy, -1.2)
            hc.color = color.rgb32(250, 204, 21) if is_p else color.rgba32(56, 189, 248, 175)
            hc.scale = 0.16 if is_p else 0.09
            if is_p:
                pinched_3d_points.append(hc.position)

    # 3. Check Left/Right Dock Hover, Color Spectrum Bars, & 3D Piece Hover
    if not holo.is_locked:
        hovered_button, hovered_action, color_hover_info = check_docks_hover(hand_events_ui)
    else:
        hovered_button, hovered_action, color_hover_info = None, None, None

    hovered_object = None
    if (
        hovered_button is None
        and hovered_action is None
        and color_hover_info is None
        and holo.color_scrub_hand is None
        and not holo.is_locked
    ):
        if mouse.hovered_entity in workspace_objects:
            hovered_object = mouse.hovered_entity
        elif primary_world_xy is not None:
            hovered_object = find_closest_object_to_world_xy(*primary_world_xy)

        if hovered_object is not None and hovered_object.parent in workspace_objects:
            hovered_object = hovered_object.parent

    # 4. Run Interaction State Machine (passing top-level objects for proximity snapping)
    status_text, is_manipulating, action = holo.update(
        events=events,
        hovered_button=hovered_button,
        hovered_action=hovered_action,
        color_hover_info=color_hover_info,
        hovered_object=hovered_object,
        selected_object=selected_object,
        other_objects=get_top_level_objects(),
        mouse_active=(mouse_drag_mode is not None),
        now=now,
    )
    status_badge.text = status_text
    status_badge.color = (
        color.rgb32(248, 113, 113) if holo.is_locked else color.rgb32(250, 204, 21)
    )

    if action is not None:
        if action["type"] == "spawn":
            spawn_primitive(action["value"])
        elif action["type"] == "modify":
            modify_selected_object(action["value"])
        elif action["type"] == "select":
            select_object(action["obj"])
        elif action["type"] == "stick":
            holo.snap_candidate = action["partner"]
            attach_selected_to_nearest()
        elif action["type"] == "color_pick" and selected_object is not None:
            if action["bar"] == "hue":
                apply_custom_color(selected_object, hue=action["ratio"])
            else:
                apply_custom_color(selected_object, tone=action["ratio"])

    if not is_manipulating and not holo.is_locked:
        if np.linalg.norm(holo.angular_vel) > 3.0:
            holo.target_rot += holo.angular_vel * time.dt
            holo.angular_vel *= max(0.0, 1.0 - 6.0 * time.dt)
        else:
            holo.angular_vel[:] = 0.0

    # Two-Hand Scale Laser Tether
    if (
        len(pinched_3d_points) >= 2
        and hovered_button is None
        and hovered_action is None
        and color_hover_info is None
        and not holo.is_locked
    ):
        p1, p2 = pinched_3d_points[0], pinched_3d_points[1]
        scale_tether.enabled = True
        scale_tether.position = (p1 + p2) * 0.5
        scale_tether.look_at(p2)
        scale_tether.scale = (0.025, 0.025, (p2 - p1).length())
    else:
        scale_tether.enabled = False

    # 5. Interpolate Selected Object & Update Selection / Hover / Snap Indicators
    if selected_object is not None:
        smooth = min(16.0 * time.dt, 1.0)
        selected_object.position = lerp(selected_object.position, Vec3(*holo.target_pos), smooth)
        selected_object.rotation = lerp(selected_object.rotation, Vec3(*holo.target_rot), smooth)
        selected_object.scale = lerp(
            selected_object.scale,
            Vec3(holo.target_scale, holo.target_scale, holo.target_scale),
            smooth,
        )
        selection_ring.enabled = True
        selection_ring.position = Vec3(
            selected_object.x, selected_object.y - selected_object.scale_y * 0.62, selected_object.z
        )
        ring_scale = selected_object.scale_x * 1.45
        selection_ring.scale = Vec3(ring_scale, ring_scale, ring_scale)

        # Magnetic Snap Tether between selected piece and snap_candidate
        if holo.snap_candidate is not None and is_manipulating:
            p1, p2 = selected_object.world_position, holo.snap_candidate.world_position
            snap_tether.enabled = True
            snap_tether.position = (p1 + p2) * 0.5
            snap_tether.look_at(p2)
            snap_tether.scale = (0.025, 0.025, (p2 - p1).length())
        else:
            snap_tether.enabled = False
    else:
        selection_ring.enabled = False
        snap_tether.enabled = False

    if hovered_object is not None and hovered_object is not selected_object:
        hover_ring.enabled = True
        hover_ring.position = Vec3(
            hovered_object.x, hovered_object.y - hovered_object.scale_y * 0.62, hovered_object.z
        )
        h_scale = hovered_object.scale_x * 1.4
        hover_ring.scale = Vec3(h_scale, h_scale, h_scale)
    else:
        hover_ring.enabled = False

    # 6. Refresh PiP Webcam Preview at 30 FPS
    if (now - last_pip_update) >= (1.0 / 30.0):
        last_pip_update = now
        pip_rgb = draw_pip_skeleton(frame, events)
        pip_panel.texture = Texture(Image.fromarray(pip_rgb))


if __name__ == "__main__":
    try:
        app.run()
    finally:
        if cap.isOpened():
            cap.release()
        try:
            detector.close()
        except Exception:
            pass