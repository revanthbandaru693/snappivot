bl_info = {
    "name": "SnapPivot",
    "author": "revanthbandaru693",
    "version": (1, 1, 0),
    "blender": (4, 0, 0),
    "location": "View3D > Sidebar > SnapPivot",
    "description": "Precision local and in-place manual pivot tools with live Vertex/Edge/Face snapping (Blender 4 & 5)",
    "category": "Object",
}

import math
import bpy
import bmesh
import blf
import gpu
from bpy.app.handlers import persistent
from bpy_extras import view3d_utils
from gpu_extras.batch import batch_for_shader
from mathutils import Vector, geometry
from mathutils.bvhtree import BVHTree


# =========================================================
# CONSTANTS & LIVE MANUAL PIVOT STATE
# =========================================================

HANDLER_KEY = "_snappivot_draw_handler"
LOAD_KEY = "_snappivot_load_post"

SNAP_MODES = (
    ('VERTEX', "Vertex", 'SNAP_VERTEX'),
    ('EDGE', "Edge", 'SNAP_EDGE'),
    ('FACE', "Face", 'SNAP_FACE'),
    ('EDGE_MIDPOINT', "Mid", 'SNAP_MIDPOINT'),
)

SNAP_MODE_LABELS = {
    'VERTEX': "VERTEX",
    'EDGE': "EDGE",
    'FACE': "FACE",
    'EDGE_MIDPOINT': "MID",
}

UI_REGION_TYPES = {
    'UI',
    'HEADER',
    'TOOL_HEADER',
    'TOOLS',
    'ASSET_SHELF',
    'ASSET_SHELF_HEADER',
}

SNAP_PIXEL_RADIUS = 18.0
MAX_FULL_SCAN_VERTS = 15000

_state = {
    "active": False,
    "target_name": None,
    "orig_mode": "OBJECT",
    "orig_pos": Vector((0.0, 0.0, 0.0)),
    "pivot_pos": Vector((0.0, 0.0, 0.0)),
    "rot_mat": None,
    "hover": None,          # 'CENTER' | 'X' | 'Y' | 'Z' | None
    "drag_mode": None,      # 'SNAP' | 'X' | 'Y' | 'Z' | None
    "axis_grab_offset": 0.0,
    "axis_drag_origin": None,
    "axis_drag_dir": None,
    "snap_hit_pos": None,
    "snap_hit_type": None,  # 'VERTEX' | 'EDGE' | 'EDGE_MIDPOINT' | 'FACE' | None
    "snap_hit_edge": None,  # (Vector, Vector) or None
    "cache": None,
}


# =========================================================
# REGION, SNAP & HELPER UTILITIES
# =========================================================

def valid_object(obj):
    return obj and obj.type in {
        'MESH',
        'CURVE',
        'SURFACE',
        'META',
        'FONT',
    }


def is_manual_active():
    return bool(_state["active"])


def get_target_obj():
    name = _state["target_name"]
    return bpy.data.objects.get(name) if name else None


def get_valid_snap_enums(tool_settings):
    prop = tool_settings.bl_rna.properties.get("snap_elements")
    if prop is None:
        return {'VERTEX', 'EDGE', 'FACE', 'EDGE_MIDPOINT'}
    return {item.identifier for item in prop.enum_items}


def set_snap_elements(tool_settings, elements):
    valid = get_valid_snap_enums(tool_settings)
    filtered = set(elements) & valid
    if filtered:
        tool_settings.snap_elements = filtered


def tag_redraw_view3d():
    wm = bpy.context.window_manager
    if not wm:
        return
    for window in wm.windows:
        screen = window.screen
        if not screen:
            continue
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def get_view3d_window_region_and_rv3d(context):
    area = context.area
    if not area or area.type != 'VIEW_3D':
        return None, None
    win_region = next((r for r in area.regions if r.type == 'WINDOW'), None)
    space = area.spaces.active
    rv3d = space.region_3d if space and space.type == 'VIEW_3D' else context.region_data
    return win_region, rv3d


def mouse_over_overlapping_ui(area, mouse_x, mouse_y):
    """Return True if global mouse coords are over Sidebar, Header, or Toolbar."""
    if not area:
        return False
    for r in area.regions:
        if r.type in UI_REGION_TYPES and r.width > 0 and r.height > 0:
            if r.x <= mouse_x <= (r.x + r.width) and r.y <= mouse_y <= (r.y + r.height):
                return True
    return False


def get_usable_viewport_span(area, win_region):
    """Compute horizontal (left_x, right_x) of the uncovered 3D viewport area."""
    left_x = 0.0
    right_x = float(win_region.width)
    if not area:
        return left_x, right_x

    mid_y = win_region.y + win_region.height * 0.5
    for r in area.regions:
        if r.type in {'TOOLS', 'UI'} and r.width > 1 and r.height > 1:
            if not (r.y <= mid_y <= r.y + r.height):
                continue
            rel_x = r.x - win_region.x
            rel_right = rel_x + r.width
            if rel_x + r.width * 0.5 < win_region.width * 0.5:
                left_x = max(left_x, rel_right)
            else:
                right_x = min(right_x, rel_x)

    if right_x <= left_x + 120.0:
        return 0.0, float(win_region.width)
    return left_x, right_x


def ensure_object_mode(context):
    active = context.active_object
    prev_mode = active.mode if active else 'OBJECT'
    if active and active.mode != 'OBJECT':
        bpy.ops.object.mode_set(mode='OBJECT')
    return prev_mode


def restore_mode(obj, mode_name, context):
    if not obj or obj.name not in bpy.data.objects:
        return
    if obj.name not in context.view_layer.objects:
        return
    if mode_name == 'EDIT' and obj.type in {'MESH', 'CURVE', 'SURFACE', 'META', 'FONT'}:
        try:
            bpy.ops.object.select_all(action='DESELECT')
            obj.select_set(True)
            context.view_layer.objects.active = obj
            if obj.mode != 'EDIT':
                bpy.ops.object.mode_set(mode='EDIT')
        except RuntimeError:
            pass


def _point_to_segment_dist_2d(px, py, ax, ay, bx, by):
    dx = bx - ax
    dy = by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-8:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len_sq))
    cx = ax + t * dx
    cy = ay + t * dy
    return math.hypot(px - cx, py - cy)


# =========================================================
# SNAP CACHE & RAYCASTING (WORKS LIVE IN EDIT MODE!)
# =========================================================

def build_snap_cache(obj):
    if not obj or obj.type != 'MESH':
        return None

    mw = obj.matrix_world.copy()
    mw_inv = mw.inverted_safe()
    mw_inv_3 = mw_inv.to_3x3()

    is_edit = (obj.mode == 'EDIT')
    if is_edit:
        bm = bmesh.from_edit_mesh(obj.data)
    else:
        bm = bmesh.new()
        bm.from_mesh(obj.data)

    try:
        bm.verts.ensure_lookup_table()
        bm.edges.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        bm.verts.index_update()

        verts_world = [mw @ v.co for v in bm.verts]
        edges_idx = [(e.verts[0].index, e.verts[1].index) for e in bm.edges]
        face_verts = [[v.index for v in f.verts] for f in bm.faces]
        face_edges = [
            [(e.verts[0].index, e.verts[1].index) for e in f.edges]
            for f in bm.faces
        ]
        bvh = BVHTree.FromBMesh(bm) if len(bm.faces) > 0 else None
    finally:
        if not is_edit:
            bm.free()

    return {
        "obj_name": obj.name,
        "mw": mw,
        "mw_inv": mw_inv,
        "mw_inv_3": mw_inv_3,
        "verts_world": verts_world,
        "edges_idx": edges_idx,
        "face_verts": face_verts,
        "face_edges": face_edges,
        "bvh": bvh,
    }


def _closest_vertex_snap(region, rv3d, mx, my, verts_world, indices, max_px):
    best_pt = None
    best_d = max_px
    for idx in indices:
        v = verts_world[idx]
        p = view3d_utils.location_3d_to_region_2d(region, rv3d, v)
        if p is None:
            continue
        d = math.hypot(p.x - mx, p.y - my)
        if d < best_d:
            best_d = d
            best_pt = v
    return best_pt, best_d


def _closest_midpoint_snap(region, rv3d, mx, my, verts_world, edge_pairs, max_px):
    best_pt = None
    best_edge = None
    best_d = max_px
    for i0, i1 in edge_pairs:
        a = verts_world[i0]
        b = verts_world[i1]
        mid = (a + b) * 0.5
        p = view3d_utils.location_3d_to_region_2d(region, rv3d, mid)
        if p is None:
            continue
        d = math.hypot(p.x - mx, p.y - my)
        if d < best_d:
            best_d = d
            best_pt = mid
            best_edge = (a, b)
    return best_pt, best_edge, best_d


def _closest_edge_snap(region, rv3d, mx, my, ray_orig, ray_end, verts_world, edge_pairs, max_px):
    best_pt = None
    best_edge = None
    best_d = max_px
    for i0, i1 in edge_pairs:
        a = verts_world[i0]
        b = verts_world[i1]
        pa = view3d_utils.location_3d_to_region_2d(region, rv3d, a)
        pb = view3d_utils.location_3d_to_region_2d(region, rv3d, b)
        if pa is None or pb is None:
            continue
        d2d = _point_to_segment_dist_2d(mx, my, pa.x, pa.y, pb.x, pb.y)
        if d2d < best_d:
            res = geometry.intersect_line_line(ray_orig, ray_end, a, b)
            if res is not None:
                _, p_edge = res
                ab = b - a
                len_sq = ab.length_squared
                t = ((p_edge - a).dot(ab) / len_sq) if len_sq > 1e-10 else 0.0
                t = max(0.0, min(1.0, t))
                pt3d = a + ab * t
            else:
                pt3d = (a + b) * 0.5
            best_d = d2d
            best_pt = pt3d
            best_edge = (a, b)
    return best_pt, best_edge, best_d


def compute_snap_point(context, region, rv3d, mx, my):
    ts = context.tool_settings
    snap_elems = set(ts.snap_elements)
    use_snap = bool(ts.use_snap) and bool(snap_elems & {'VERTEX', 'EDGE', 'FACE', 'EDGE_MIDPOINT'})

    view_vec = view3d_utils.region_2d_to_vector_3d(region, rv3d, (mx, my))
    if view_vec.length > 1e-8:
        view_vec = view_vec.normalized()
    ray_orig = view3d_utils.region_2d_to_origin_3d(region, rv3d, (mx, my))
    ray_end = ray_orig + view_vec

    cache = _state["cache"]
    face_hit_world = None
    face_idx = None

    if cache is not None and cache["bvh"] is not None:
        local_orig = cache["mw_inv"] @ ray_orig
        local_dir = cache["mw_inv_3"] @ view_vec
        if local_dir.length > 1e-8:
            local_dir.normalize()
            hit_loc, _hit_norm, f_idx, _dist = cache["bvh"].ray_cast(local_orig, local_dir)
            if hit_loc is not None:
                face_hit_world = cache["mw"] @ hit_loc
                face_idx = f_idx

    if not use_snap:
        hit = geometry.intersect_line_plane(ray_orig, ray_end, _state["pivot_pos"], view_vec)
        return (hit, None, None) if hit is not None else (_state["pivot_pos"].copy(), None, None)

    if cache is not None:
        verts_world = cache["verts_world"]
        full_scan = len(verts_world) <= MAX_FULL_SCAN_VERTS

        if face_idx is not None and not full_scan:
            cand_verts = cache["face_verts"][face_idx]
            cand_edges = cache["face_edges"][face_idx]
        else:
            cand_verts = cache["face_verts"][face_idx] if face_idx is not None else range(len(verts_world))
            cand_edges = cache["face_edges"][face_idx] if face_idx is not None else cache["edges_idx"]

        if 'VERTEX' in snap_elems:
            pt, _ = _closest_vertex_snap(region, rv3d, mx, my, verts_world, cand_verts, SNAP_PIXEL_RADIUS)
            if pt is None and face_idx is not None and full_scan:
                pt, _ = _closest_vertex_snap(region, rv3d, mx, my, verts_world, range(len(verts_world)), SNAP_PIXEL_RADIUS)
            if pt is not None:
                return pt, 'VERTEX', None

        if 'EDGE_MIDPOINT' in snap_elems:
            pt, edge, _ = _closest_midpoint_snap(region, rv3d, mx, my, verts_world, cand_edges, SNAP_PIXEL_RADIUS)
            if pt is None and face_idx is not None and full_scan:
                pt, edge, _ = _closest_midpoint_snap(region, rv3d, mx, my, verts_world, cache["edges_idx"], SNAP_PIXEL_RADIUS)
            if pt is not None:
                return pt, 'EDGE_MIDPOINT', edge

        if 'EDGE' in snap_elems:
            pt, edge, _ = _closest_edge_snap(region, rv3d, mx, my, ray_orig, ray_end, verts_world, cand_edges, SNAP_PIXEL_RADIUS - 2.0)
            if pt is None and face_idx is not None and full_scan:
                pt, edge, _ = _closest_edge_snap(region, rv3d, mx, my, ray_orig, ray_end, verts_world, cache["edges_idx"], SNAP_PIXEL_RADIUS - 2.0)
            if pt is not None:
                return pt, 'EDGE', edge

        if 'FACE' in snap_elems and face_hit_world is not None:
            return face_hit_world, 'FACE', None

    if 'FACE' in snap_elems:
        depsgraph = context.evaluated_depsgraph_get()
        hit, loc, _norm, _idx, hit_obj, _mat = context.scene.ray_cast(depsgraph, ray_orig, view_vec)
        if hit and hit_obj and hit_obj.name != _state["target_name"]:
            return loc, 'FACE', None

    plane_hit = geometry.intersect_line_plane(ray_orig, ray_end, _state["pivot_pos"], view_vec)
    return (plane_hit, None, None) if plane_hit is not None else (_state["pivot_pos"].copy(), None, None)


# =========================================================
# AXIS GIZMO GEOMETRY & HIT TESTING
# =========================================================

def _get_axis_screen_data(region, rv3d, ui_scale):
    pivot_world = _state["pivot_pos"]
    p_pivot = view3d_utils.location_3d_to_region_2d(region, rv3d, pivot_world)
    if p_pivot is None:
        return None, []

    rot_mat = _state["rot_mat"]
    if rot_mat is None:
        return p_pivot, []

    axis_px = 68.0 * ui_scale
    p_right = view3d_utils.location_3d_to_region_2d(
        region, rv3d, pivot_world + rv3d.view_rotation @ Vector((1.0, 0.0, 0.0))
    )
    world_unit_px = (p_right - p_pivot).length if p_right is not None else 0.0
    if world_unit_px <= 1e-4:
        return p_pivot, []

    world_len = axis_px / world_unit_px
    defs = (
        ('X', rot_mat @ Vector((1.0, 0.0, 0.0)), (0.98, 0.24, 0.24, 1.0)),
        ('Y', rot_mat @ Vector((0.0, 1.0, 0.0)), (0.28, 0.90, 0.30, 1.0)),
        ('Z', rot_mat @ Vector((0.0, 0.0, 1.0)), (0.24, 0.58, 1.0, 1.0)),
    )

    items = []
    for axis_id, axis_dir, color in defs:
        p_tip = view3d_utils.location_3d_to_region_2d(region, rv3d, pivot_world + axis_dir * world_len)
        if p_tip is None:
            continue
        seg = p_tip - p_pivot
        seg_len = seg.length
        if seg_len < 8.0:
            continue
        if seg_len > axis_px:
            p_tip = p_pivot + seg.normalized() * axis_px
        items.append((axis_id, axis_dir, p_tip, color))

    return p_pivot, items


def hit_test_gizmo(region, rv3d, mx, my, settings):
    p_pivot, axes = _get_axis_screen_data(region, rv3d, settings.gizmo_size)
    if p_pivot is None:
        return None

    ui_scale = settings.gizmo_size
    if math.hypot(mx - p_pivot.x, my - p_pivot.y) <= 13.0 * ui_scale:
        return 'CENTER'

    if settings.show_axes:
        best_axis = None
        best_d = 10.0 * ui_scale
        for axis_id, _dir, p_tip, _color in axes:
            d = _point_to_segment_dist_2d(mx, my, p_pivot.x, p_pivot.y, p_tip.x, p_tip.y)
            if d < best_d:
                best_d = d
                best_axis = axis_id
        if best_axis is not None:
            return best_axis

    return None


# =========================================================
# CUSTOM HIGH-VISIBILITY GPU DRAWING (OPENGL / METAL / VULKAN)
# =========================================================

def _quad_tris_2d(p1, p2, thickness):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 1e-4:
        return []
    half = thickness * 0.5
    nx = (-dy / length) * half
    ny = (dx / length) * half
    a = (float(p1[0] + nx), float(p1[1] + ny), 0.0)
    b = (float(p1[0] - nx), float(p1[1] - ny), 0.0)
    c = (float(p2[0] - nx), float(p2[1] - ny), 0.0)
    d = (float(p2[0] + nx), float(p2[1] + ny), 0.0)
    return [a, b, c, a, c, d]


def _dashed_line_tris_2d(p1, p2, thickness, dash=8.0, gap=6.0):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    length = math.hypot(dx, dy)
    if length < 1e-4:
        return []
    ux = dx / length
    uy = dy / length
    verts = []
    dist = 0.0
    step = dash + gap
    while dist < length:
        end = min(dist + dash, length)
        s = (p1[0] + ux * dist, p1[1] + uy * dist)
        e = (p1[0] + ux * end, p1[1] + uy * end)
        verts.extend(_quad_tris_2d(s, e, thickness))
        dist += step
    return verts


def _circle_tris_2d(cx, cy, radius, segments=28):
    verts = []
    center = (float(cx), float(cy), 0.0)
    step = (2.0 * math.pi) / segments
    for i in range(segments):
        a0 = i * step
        a1 = (i + 1) * step
        verts.extend([
            center,
            (float(cx + math.cos(a0) * radius), float(cy + math.sin(a0) * radius), 0.0),
            (float(cx + math.cos(a1) * radius), float(cy + math.sin(a1) * radius), 0.0),
        ])
    return verts


def _ring_tris_2d(cx, cy, inner_r, outer_r, segments=28):
    verts = []
    step = (2.0 * math.pi) / segments
    for i in range(segments):
        a0 = i * step
        a1 = (i + 1) * step
        c0, s0 = math.cos(a0), math.sin(a0)
        c1, s1 = math.cos(a1), math.sin(a1)
        i0 = (float(cx + c0 * inner_r), float(cy + s0 * inner_r), 0.0)
        o0 = (float(cx + c0 * outer_r), float(cy + s0 * outer_r), 0.0)
        o1 = (float(cx + c1 * outer_r), float(cy + s1 * outer_r), 0.0)
        i1 = (float(cx + c1 * inner_r), float(cy + s1 * inner_r), 0.0)
        verts.extend([i0, o0, o1, i0, o1, i1])
    return verts


def _diamond_tris_2d(cx, cy, r):
    top = (float(cx), float(cy + r), 0.0)
    right = (float(cx + r), float(cy), 0.0)
    bot = (float(cx), float(cy - r), 0.0)
    left = (float(cx - r), float(cy), 0.0)
    return [top, right, bot, top, bot, left]


def _arrow_tris_2d(p1, p2, length, width):
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-4:
        return []
    ux = dx / dist
    uy = dy / dist
    nx = -uy
    ny = ux
    bx = p2[0] - ux * length
    by = p2[1] - uy * length
    hw = width * 0.5
    return [
        (float(p2[0]), float(p2[1]), 0.0),
        (float(bx + nx * hw), float(by + ny * hw), 0.0),
        (float(bx - nx * hw), float(by - ny * hw), 0.0),
    ]


def _rect_tris_2d(x, y, w, h):
    a = (float(x), float(y), 0.0)
    b = (float(x + w), float(y), 0.0)
    c = (float(x + w), float(y + h), 0.0)
    d = (float(x), float(y + h), 0.0)
    return [a, b, c, a, c, d]


def _draw_tris(shader, verts, color):
    if not verts:
        return
    batch = batch_for_shader(shader, 'TRIS', {"pos": verts})
    shader.bind()
    shader.uniform_float("color", color)
    batch.draw(shader)


def _draw_blf_text(font_id, x, y, text, size, color, shadow=True):
    blf.size(font_id, int(size))
    blf.color(font_id, *color)
    blf.position(font_id, float(x), float(y), 0.0)
    if shadow:
        blf.enable(font_id, blf.SHADOW)
        blf.shadow(font_id, 3, 0.0, 0.0, 0.0, 0.95)
        blf.shadow_offset(font_id, 1, -1)
    blf.draw(font_id, text)
    if shadow:
        blf.disable(font_id, blf.SHADOW)


def _draw_pivot_overlay():
    if not _state["active"] or bpy.app.background:
        return

    context = bpy.context
    region = context.region
    rv3d = context.region_data
    area = context.area
    if not region or not rv3d or not area or area.type != 'VIEW_3D':
        return

    settings = context.scene.snappivot_settings
    ui_scale = settings.gizmo_size
    pivot_world = _state["pivot_pos"]
    orig_world = _state["orig_pos"]
    offset_dist = (pivot_world - orig_world).length

    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    prev_blend = gpu.state.blend_get()
    prev_depth = gpu.state.depth_test_get()
    gpu.state.blend_set('ALPHA')
    gpu.state.depth_test_set('NONE')

    font_id = 0
    labels = []

    try:
        p_pivot, axes = _get_axis_screen_data(region, rv3d, ui_scale)

        # 1. Guide line & original pivot hollow marker
        if settings.show_guide and offset_dist > 1e-4:
            p_orig = view3d_utils.location_3d_to_region_2d(region, rv3d, orig_world)
            if p_orig is not None and p_pivot is not None:
                _draw_tris(shader, _dashed_line_tris_2d(p_orig, p_pivot, 3.8), (0.0, 0.0, 0.0, 0.78))
                _draw_tris(shader, _dashed_line_tris_2d(p_orig, p_pivot, 1.9), (1.0, 0.72, 0.25, 0.98))
            if p_orig is not None:
                r = 6.5 * ui_scale
                _draw_tris(shader, _circle_tris_2d(p_orig.x, p_orig.y, r + 1.5), (0.0, 0.0, 0.0, 0.85))
                _draw_tris(shader, _ring_tris_2d(p_orig.x, p_orig.y, r - 2.0, r), (0.94, 0.94, 0.94, 1.0))

        # 2. Live snap highlight (Vertex / Edge / Midpoint / Face)
        snap_pos = _state["snap_hit_pos"]
        snap_type = _state["snap_hit_type"]
        snap_edge = _state["snap_hit_edge"]

        if snap_edge is not None and snap_type in {'EDGE', 'EDGE_MIDPOINT'}:
            pa = view3d_utils.location_3d_to_region_2d(region, rv3d, snap_edge[0])
            pb = view3d_utils.location_3d_to_region_2d(region, rv3d, snap_edge[1])
            if pa is not None and pb is not None:
                edge_col = (1.0, 0.30, 0.95, 0.95) if snap_type == 'EDGE_MIDPOINT' else (1.0, 0.90, 0.18, 0.95)
                _draw_tris(shader, _quad_tris_2d(pa, pb, 5.2), (0.0, 0.0, 0.0, 0.75))
                _draw_tris(shader, _quad_tris_2d(pa, pb, 2.8), edge_col)

        if snap_pos is not None and snap_type is not None:
            ps = view3d_utils.location_3d_to_region_2d(region, rv3d, snap_pos)
            if ps is not None:
                sr = 8.0 * ui_scale
                if snap_type == 'VERTEX':
                    scol = (0.12, 0.95, 1.0, 1.0)
                    _draw_tris(shader, _rect_tris_2d(ps.x - sr - 1.8, ps.y - sr - 1.8, (sr + 1.8) * 2, (sr + 1.8) * 2), (0.0, 0.0, 0.0, 0.95))
                    _draw_tris(shader, _rect_tris_2d(ps.x - sr, ps.y - sr, sr * 2, sr * 2), scol)
                elif snap_type == 'EDGE_MIDPOINT':
                    scol = (1.0, 0.32, 0.95, 1.0)
                    _draw_tris(shader, _diamond_tris_2d(ps.x, ps.y, sr + 3.0), (0.0, 0.0, 0.0, 0.95))
                    _draw_tris(shader, _diamond_tris_2d(ps.x, ps.y, sr + 1.0), scol)
                elif snap_type == 'EDGE':
                    scol = (1.0, 0.90, 0.18, 1.0)
                    _draw_tris(shader, _circle_tris_2d(ps.x, ps.y, sr + 2.0, 20), (0.0, 0.0, 0.0, 0.95))
                    _draw_tris(shader, _ring_tris_2d(ps.x, ps.y, sr - 2.6, sr, 20), scol)
                else:
                    scol = (0.28, 0.98, 0.42, 1.0)
                    _draw_tris(shader, _circle_tris_2d(ps.x, ps.y, sr + 2.0, 20), (0.0, 0.0, 0.0, 0.95))
                    _draw_tris(shader, _ring_tris_2d(ps.x, ps.y, sr - 2.6, sr, 20), scol)
                labels.append((SNAP_MODE_LABELS[snap_type], ps.x + 14 * ui_scale, ps.y + 12 * ui_scale, 11, scol))

        # 3. Axis lock guide line when dragging X / Y / Z
        drag_mode = _state["drag_mode"]
        if drag_mode in {'X', 'Y', 'Z'} and _state["axis_drag_dir"] is not None:
            d = _state["axis_drag_dir"]
            pa = view3d_utils.location_3d_to_region_2d(region, rv3d, pivot_world - d * 100.0)
            pb = view3d_utils.location_3d_to_region_2d(region, rv3d, pivot_world + d * 100.0)
            if pa is not None and pb is not None:
                axis_col = {'X': (0.98, 0.24, 0.24, 0.65), 'Y': (0.28, 0.90, 0.30, 0.65), 'Z': (0.24, 0.58, 1.0, 0.65)}[drag_mode]
                _draw_tris(shader, _quad_tris_2d(pa, pb, 1.8), axis_col)

        # 4. Bold X / Y / Z arrows
        if p_pivot is not None and settings.show_axes:
            active_axis = drag_mode if drag_mode in {'X', 'Y', 'Z'} else _state["hover"]
            for axis_id, _dir, p_tip, color in axes:
                is_hi = (active_axis == axis_id)
                line_w = (4.8 if is_hi else 3.4) * ui_scale
                head_len = (15.0 if is_hi else 13.0) * ui_scale
                head_w = (12.0 if is_hi else 10.0) * ui_scale
                draw_col = (1.0, 0.95, 0.60, 1.0) if is_hi else color
                dir_2d = (p_tip - p_pivot).normalized()
                p_shaft_end = p_tip - dir_2d * (head_len * 0.62)

                _draw_tris(shader, _quad_tris_2d(p_pivot, p_shaft_end, line_w + 3.0), (0.04, 0.04, 0.04, 0.95))
                _draw_tris(shader, _arrow_tris_2d(p_pivot, p_tip, head_len + 2.4, head_w + 3.6), (0.04, 0.04, 0.04, 0.95))
                _draw_tris(shader, _quad_tris_2d(p_pivot, p_shaft_end, line_w), draw_col)
                _draw_tris(shader, _arrow_tris_2d(p_pivot, p_tip, head_len, head_w), draw_col)

                lbl_pos = p_tip + dir_2d * (13.0 * ui_scale)
                labels.append((axis_id, lbl_pos.x, lbl_pos.y, int(14 * max(0.85, ui_scale)), draw_col))

        # 5. Solid opaque orange pivot handle
        if p_pivot is not None:
            center_hi = (_state["hover"] == 'CENTER' or drag_mode == 'SNAP')
            outer_r = (11.5 if center_hi else 10.0) * ui_scale
            fill_col = (1.0, 0.62, 0.08, 1.0) if center_hi else (1.0, 0.44, 0.0, 1.0)
            _draw_tris(shader, _circle_tris_2d(p_pivot.x, p_pivot.y, outer_r + 2.4), (0.04, 0.04, 0.04, 1.0))
            _draw_tris(shader, _circle_tris_2d(p_pivot.x, p_pivot.y, outer_r), fill_col)
            _draw_tris(shader, _ring_tris_2d(p_pivot.x, p_pivot.y, outer_r - 2.1, outer_r - 0.5), (1.0, 0.85, 0.45, 1.0))
            _draw_tris(shader, _circle_tris_2d(p_pivot.x, p_pivot.y, 2.4 * ui_scale), (1.0, 1.0, 1.0, 1.0))

        # 6. Bottom HUD bar centered in the UNCOVERED viewport area
        if settings.show_hud:
            ts = context.tool_settings
            target_name = _state["target_name"] or "Object"
            active_snaps = [
                SNAP_MODE_LABELS[e]
                for e in ('VERTEX', 'EDGE', 'FACE', 'EDGE_MIDPOINT')
                if e in ts.snap_elements
            ]
            snap_str = " + ".join(active_snaps) if active_snaps else "NONE"
            snap_state = f"SNAP ON: {snap_str}" if ts.use_snap else f"SNAP OFF ({snap_str})"

            mode_label = "EDIT MODE" if _state["orig_mode"] == 'EDIT' else "OBJECT MODE"
            line1 = f"SNAPPIVOT ({mode_label}): {target_name}   |   {snap_state}   |   Offset: {offset_dist:.3f} m"
            line2 = "Click/Drag = Snap V/E/F  •  Drag X/Y/Z = Lock axis  •  [V][E][F][M] [S]nap [R]eset [Enter] Save [Esc] Cancel"

            blf.size(font_id, 12)
            w1, h1 = blf.dimensions(font_id, line1)
            blf.size(font_id, 11)
            w2, h2 = blf.dimensions(font_id, line2)

            pad_x = 14
            pad_y = 7
            gap_y = 5
            box_w = max(w1, w2) + pad_x * 2 + 16
            box_h = h1 + h2 + gap_y + pad_y * 2

            left_x, right_x = get_usable_viewport_span(area, region)
            avail_w = right_x - left_x
            box_x = left_x + max(10.0, (avail_w - box_w) * 0.5)
            box_y = 16

            _draw_tris(shader, _rect_tris_2d(box_x, box_y, box_w, box_h), (0.06, 0.06, 0.08, 0.94))
            _draw_tris(shader, _rect_tris_2d(box_x, box_y + box_h - 3.0, box_w, 3.0), (1.0, 0.44, 0.0, 1.0))

            dot_color = (0.28, 0.92, 0.35, 1.0) if ts.use_snap else (0.60, 0.60, 0.64, 1.0)
            _draw_tris(shader, _circle_tris_2d(box_x + pad_x + 4, box_y + pad_y + h2 + gap_y + h1 * 0.45, 4.5, 16), dot_color)

            _draw_blf_text(font_id, box_x + pad_x + 16, box_y + pad_y + h2 + gap_y, line1, 12, (1.0, 1.0, 1.0, 1.0), shadow=False)
            _draw_blf_text(font_id, box_x + pad_x + 16, box_y + pad_y, line2, 11, (0.80, 0.82, 0.86, 1.0), shadow=False)

        for text, lx, ly, sz, col in labels:
            blf.size(font_id, int(sz))
            lw, lh = blf.dimensions(font_id, text)
            _draw_blf_text(font_id, lx - lw * 0.5, ly - lh * 0.5, text, int(sz), col)
    finally:
        gpu.state.blend_set(prev_blend)
        gpu.state.depth_test_set(prev_depth)


def remove_draw_handler():
    handler = bpy.app.driver_namespace.pop(HANDLER_KEY, None)
    if handler is not None:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(handler, 'WINDOW')
        except (ValueError, ReferenceError):
            pass
    tag_redraw_view3d()


def ensure_draw_handler():
    if HANDLER_KEY not in bpy.app.driver_namespace and not bpy.app.background:
        bpy.app.driver_namespace[HANDLER_KEY] = bpy.types.SpaceView3D.draw_handler_add(
            _draw_pivot_overlay, (), 'WINDOW', 'POST_PIXEL'
        )
    tag_redraw_view3d()


def finish_manual_state(save, context):
    target = get_target_obj()
    orig_mode = _state["orig_mode"]
    final_pos = _state["pivot_pos"].copy()

    _state["active"] = False
    _state["drag_mode"] = None
    _state["hover"] = None
    _state["snap_hit_pos"] = None
    _state["snap_hit_type"] = None
    _state["snap_hit_edge"] = None
    _state["cache"] = None
    remove_draw_handler()

    if save and target and target.name in bpy.data.objects:
        ensure_object_mode(context)
        set_origin_at(target, final_pos)
        context.view_layer.update()
        restore_mode(target, orig_mode, context)

    tag_redraw_view3d()


@persistent
def _on_load_post(_dummy):
    _state["active"] = False
    _state["cache"] = None
    remove_draw_handler()


# =========================================================
# SETTINGS PROPERTY GROUP
# =========================================================

class SNAPPIVOT_PG_settings(bpy.types.PropertyGroup):

    gizmo_size: bpy.props.FloatProperty(
        name="Gizmo Size",
        description="Scale of the solid manual pivot gizmo",
        default=1.0,
        min=0.5,
        max=2.2,
        update=lambda self, ctx: tag_redraw_view3d(),
    )

    show_axes: bpy.props.BoolProperty(
        name="Axes",
        description="Show bold local X/Y/Z axis arrows",
        default=True,
        update=lambda self, ctx: tag_redraw_view3d(),
    )

    show_guide: bpy.props.BoolProperty(
        name="Guide",
        description="Show dashed line from original pivot to new pivot",
        default=True,
        update=lambda self, ctx: tag_redraw_view3d(),
    )

    show_hud: bpy.props.BoolProperty(
        name="HUD",
        description="Show status bar at the bottom of the 3D Viewport",
        default=True,
        update=lambda self, ctx: tag_redraw_view3d(),
    )

    auto_enable_snap: bpy.props.BoolProperty(
        name="Auto-Enable Snap",
        description="Turn on Vertex/Edge/Face snapping when entering Manual Pivot Mode",
        default=True,
    )


# =========================================================
# BOUNDING BOX & LOCAL PIVOT POSITION
# =========================================================

def get_local_bounds(obj):
    corners = [Vector(c) for c in obj.bound_box]
    return (
        min(v.x for v in corners),
        max(v.x for v in corners),
        min(v.y for v in corners),
        max(v.y for v in corners),
        min(v.z for v in corners),
        max(v.z for v in corners),
    )


def get_local_pivot(obj, position):
    min_x, max_x, min_y, max_y, min_z, max_z = get_local_bounds(obj)
    cx = (min_x + max_x) / 2
    cy = (min_y + max_y) / 2
    cz = (min_z + max_z) / 2

    if position == "BOTTOM":
        local = Vector((cx, cy, min_z))
    elif position == "TOP":
        local = Vector((cx, cy, max_z))
    elif position == "LEFT":
        local = Vector((min_x, cy, cz))
    elif position == "RIGHT":
        local = Vector((max_x, cy, cz))
    elif position == "FRONT":
        local = Vector((cx, min_y, cz))
    elif position == "BACK":
        local = Vector((cx, max_y, cz))
    else:
        local = Vector((cx, cy, cz))

    return obj.matrix_world @ local


def set_origin_at(obj, world_position):
    previous_selection = list(bpy.context.selected_objects)
    previous_active = bpy.context.view_layer.objects.active
    previous_cursor = bpy.context.scene.cursor.location.copy()

    try:
        bpy.ops.object.select_all(action='DESELECT')
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj

        bpy.context.scene.cursor.location = world_position
        bpy.ops.object.origin_set(type='ORIGIN_CURSOR', center='MEDIAN')
    finally:
        bpy.context.scene.cursor.location = previous_cursor
        bpy.ops.object.select_all(action='DESELECT')
        for item in previous_selection:
            if item and item.name in bpy.data.objects:
                item.select_set(True)
        if previous_active and previous_active.name in bpy.data.objects:
            bpy.context.view_layer.objects.active = previous_active


def process_objects(position):
    context = bpy.context
    active = context.active_object
    prev_mode = ensure_object_mode(context)
    context.view_layer.update()

    objects = [obj for obj in context.selected_objects if valid_object(obj)]
    if not objects:
        restore_mode(active, prev_mode, context)
        return

    positions = [(obj, get_local_pivot(obj, position)) for obj in objects]
    for obj, position_world in positions:
        set_origin_at(obj, position_world)

    context.view_layer.update()
    restore_mode(active, prev_mode, context)


# =========================================================
# AUTOMATIC PIVOT OPERATORS
# =========================================================

class SNAPPIVOT_OT_bottom(bpy.types.Operator):
    bl_idname = "snappivot.bottom"
    bl_label = "Bottom"

    def execute(self, context):
        process_objects("BOTTOM")
        return {'FINISHED'}


class SNAPPIVOT_OT_top(bpy.types.Operator):
    bl_idname = "snappivot.top"
    bl_label = "Top"

    def execute(self, context):
        process_objects("TOP")
        return {'FINISHED'}


class SNAPPIVOT_OT_left(bpy.types.Operator):
    bl_idname = "snappivot.left"
    bl_label = "Left"

    def execute(self, context):
        process_objects("LEFT")
        return {'FINISHED'}


class SNAPPIVOT_OT_right(bpy.types.Operator):
    bl_idname = "snappivot.right"
    bl_label = "Right"

    def execute(self, context):
        process_objects("RIGHT")
        return {'FINISHED'}


class SNAPPIVOT_OT_front(bpy.types.Operator):
    bl_idname = "snappivot.front"
    bl_label = "Front"

    def execute(self, context):
        process_objects("FRONT")
        return {'FINISHED'}


class SNAPPIVOT_OT_back(bpy.types.Operator):
    bl_idname = "snappivot.back"
    bl_label = "Back"

    def execute(self, context):
        process_objects("BACK")
        return {'FINISHED'}


class SNAPPIVOT_OT_center(bpy.types.Operator):
    bl_idname = "snappivot.center"
    bl_label = "Center"

    def execute(self, context):
        process_objects("CENTER")
        return {'FINISHED'}


# =========================================================
# SNAPPING OPERATORS
# =========================================================

class SNAPPIVOT_OT_toggle_snap(bpy.types.Operator):
    bl_idname = "snappivot.toggle_snap"
    bl_label = "Toggle Snapping"
    bl_description = "Turn snapping ON or OFF"

    def execute(self, context):
        context.tool_settings.use_snap = not context.tool_settings.use_snap
        tag_redraw_view3d()
        return {'FINISHED'}


class SNAPPIVOT_OT_set_snap(bpy.types.Operator):
    bl_idname = "snappivot.set_snap"
    bl_label = "Set Snap Mode"
    bl_description = "Click to solo this snap mode. Shift+Click to combine multiple modes"

    mode: bpy.props.EnumProperty(
        name="Snap Mode",
        items=[
            ('VERTEX', "Vertex", "Snap to vertices"),
            ('EDGE', "Edge", "Snap to edges"),
            ('FACE', "Face", "Snap to faces"),
            ('EDGE_MIDPOINT', "Edge Midpoint", "Snap to edge midpoints"),
            ('ALL', "All (V+E+F)", "Enable Vertex, Edge, and Face snapping together"),
        ],
        default='VERTEX',
    )

    additive: bpy.props.BoolProperty(default=False, options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        self.additive = event.shift
        return self.execute(context)

    def execute(self, context):
        ts = context.tool_settings
        if self.mode == 'ALL':
            set_snap_elements(ts, {'VERTEX', 'EDGE', 'FACE'})
            ts.use_snap = True
        elif self.additive:
            current = set(ts.snap_elements)
            if self.mode in current:
                current.discard(self.mode)
            else:
                current.add(self.mode)
            if current:
                set_snap_elements(ts, current)
                ts.use_snap = True
            else:
                ts.use_snap = False
        else:
            set_snap_elements(ts, {self.mode})
            ts.use_snap = True

        tag_redraw_view3d()
        return {'FINISHED'}


# =========================================================
# IN-PLACE MANUAL PIVOT MODAL OPERATOR (NO EMPTY, NO MESH EDIT!)
# =========================================================

class SNAPPIVOT_OT_edit_manual(bpy.types.Operator):
    bl_idname = "snappivot.edit_manual"
    bl_label = "Edit Manual Pivot"
    bl_description = "Edit the pivot directly in Edit Mode or Object Mode without editing the mesh"

    def _apply_snap_key(self, context, mode, additive):
        ts = context.tool_settings
        if additive:
            current = set(ts.snap_elements)
            if mode in current:
                current.discard(mode)
            else:
                current.add(mode)
            if current:
                set_snap_elements(ts, current)
                ts.use_snap = True
            else:
                ts.use_snap = False
        else:
            set_snap_elements(ts, {mode})
            ts.use_snap = True
        tag_redraw_view3d()

    def invoke(self, context, event):
        if _state["active"]:
            self.report({'INFO'}, "SnapPivot manual mode is already active")
            return {'CANCELLED'}

        obj = context.active_object
        if not valid_object(obj):
            self.report({'WARNING'}, "Select a mesh object first")
            return {'CANCELLED'}

        context.view_layer.update()

        settings = context.scene.snappivot_settings
        ts = context.tool_settings
        if settings.auto_enable_snap:
            ts.use_snap = True
            if not (set(ts.snap_elements) & {'VERTEX', 'EDGE', 'FACE', 'EDGE_MIDPOINT'}):
                set_snap_elements(ts, {'VERTEX', 'EDGE', 'FACE'})

        orig_loc, orig_rot, _scale = obj.matrix_world.decompose()
        _state["active"] = True
        _state["target_name"] = obj.name
        _state["orig_mode"] = obj.mode
        _state["orig_pos"] = orig_loc.copy()
        _state["pivot_pos"] = orig_loc.copy()
        _state["rot_mat"] = orig_rot.to_matrix()
        _state["hover"] = None
        _state["drag_mode"] = None
        _state["snap_hit_pos"] = None
        _state["snap_hit_type"] = None
        _state["snap_hit_edge"] = None
        _state["cache"] = build_snap_cache(obj)

        ensure_draw_handler()
        context.window_manager.modal_handler_add(self)
        self.report({'INFO'}, "SnapPivot active — click/drag to snap, drag X/Y/Z arrows to lock axis, Enter to save")
        return {'RUNNING_MODAL'}

    def modal(self, context, event):
        if not _state["active"]:
            return {'FINISHED'}

        area = context.area
        win_region, rv3d = get_view3d_window_region_and_rv3d(context)
        if not win_region or not rv3d:
            return {'PASS_THROUGH'}

        if event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM'} or \
           event.type.startswith('NUMPAD_'):
            return {'PASS_THROUGH'}

        if event.type in {'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            finish_manual_state(save=True, context=context)
            self.report({'INFO'}, "Pivot saved")
            return {'FINISHED'}

        if event.type in {'ESC', 'RIGHTMOUSE'} and event.value == 'PRESS':
            finish_manual_state(save=False, context=context)
            self.report({'INFO'}, "Pivot edit cancelled")
            return {'CANCELLED'}

        if event.type == 'R' and event.value == 'PRESS':
            _state["pivot_pos"] = _state["orig_pos"].copy()
            tag_redraw_view3d()
            return {'RUNNING_MODAL'}

        if event.type == 'S' and event.value == 'PRESS':
            context.tool_settings.use_snap = not context.tool_settings.use_snap
            tag_redraw_view3d()
            return {'RUNNING_MODAL'}

        if event.value == 'PRESS' and event.type in {'V', 'E', 'F', 'M'}:
            key_map = {'V': 'VERTEX', 'E': 'EDGE', 'F': 'FACE', 'M': 'EDGE_MIDPOINT'}
            self._apply_snap_key(context, key_map[event.type], event.shift)
            return {'RUNNING_MODAL'}

        if event.type == 'TAB':
            return {'RUNNING_MODAL'}

        mx = event.mouse_x - win_region.x
        my = event.mouse_y - win_region.y
        in_window = (0 <= mx <= win_region.width) and (0 <= my <= win_region.height)
        over_ui = mouse_over_overlapping_ui(area, event.mouse_x, event.mouse_y)

        if (_state["drag_mode"] is None) and (over_ui or not in_window):
            if _state["snap_hit_pos"] is not None or _state["hover"] is not None:
                _state["snap_hit_pos"] = None
                _state["snap_hit_type"] = None
                _state["snap_hit_edge"] = None
                _state["hover"] = None
                tag_redraw_view3d()
            return {'PASS_THROUGH'}

        settings = context.scene.snappivot_settings

        if event.type == 'MOUSEMOVE':
            drag_mode = _state["drag_mode"]
            if drag_mode in {'X', 'Y', 'Z'}:
                view_vec = view3d_utils.region_2d_to_vector_3d(win_region, rv3d, (mx, my))
                ray_orig = view3d_utils.region_2d_to_origin_3d(win_region, rv3d, (mx, my))
                axis_orig = _state["axis_drag_origin"]
                axis_dir = _state["axis_drag_dir"]
                res = geometry.intersect_line_line(axis_orig, axis_orig + axis_dir, ray_orig, ray_orig + view_vec)
                if res is not None:
                    p_axis, _ = res
                    delta = (p_axis - axis_orig).dot(axis_dir) - _state["axis_grab_offset"]
                    _state["pivot_pos"] = axis_orig + axis_dir * delta
                _state["snap_hit_pos"] = None
                _state["snap_hit_type"] = None
                _state["snap_hit_edge"] = None
            elif drag_mode == 'SNAP':
                pt, stype, sedge = compute_snap_point(context, win_region, rv3d, mx, my)
                _state["pivot_pos"] = pt
                _state["snap_hit_pos"] = pt if stype else None
                _state["snap_hit_type"] = stype
                _state["snap_hit_edge"] = sedge
            else:
                hover = hit_test_gizmo(win_region, rv3d, mx, my, settings)
                _state["hover"] = hover
                if hover is None:
                    pt, stype, sedge = compute_snap_point(context, win_region, rv3d, mx, my)
                    _state["snap_hit_pos"] = pt if stype else None
                    _state["snap_hit_type"] = stype
                    _state["snap_hit_edge"] = sedge
                else:
                    _state["snap_hit_pos"] = None
                    _state["snap_hit_type"] = None
                    _state["snap_hit_edge"] = None

            tag_redraw_view3d()
            return {'RUNNING_MODAL'}

        if event.type == 'LEFTMOUSE':
            if event.value == 'PRESS':
                hit = hit_test_gizmo(win_region, rv3d, mx, my, settings)
                if hit in {'X', 'Y', 'Z'}:
                    view_vec = view3d_utils.region_2d_to_vector_3d(win_region, rv3d, (mx, my))
                    ray_orig = view3d_utils.region_2d_to_origin_3d(win_region, rv3d, (mx, my))
                    axis_idx = {'X': 0, 'Y': 1, 'Z': 2}[hit]
                    axis_vec = Vector((1.0 if i == axis_idx else 0.0 for i in range(3)))
                    axis_dir = (_state["rot_mat"] @ axis_vec).normalized()
                    axis_orig = _state["pivot_pos"].copy()
                    res = geometry.intersect_line_line(axis_orig, axis_orig + axis_dir, ray_orig, ray_orig + view_vec)
                    grab_off = (res[0] - axis_orig).dot(axis_dir) if res is not None else 0.0
                    _state["drag_mode"] = hit
                    _state["axis_drag_origin"] = axis_orig
                    _state["axis_drag_dir"] = axis_dir
                    _state["axis_grab_offset"] = grab_off
                else:
                    _state["drag_mode"] = 'SNAP'
                    pt, stype, sedge = compute_snap_point(context, win_region, rv3d, mx, my)
                    _state["pivot_pos"] = pt
                    _state["snap_hit_pos"] = pt if stype else None
                    _state["snap_hit_type"] = stype
                    _state["snap_hit_edge"] = sedge

                tag_redraw_view3d()
                return {'RUNNING_MODAL'}

            if event.value == 'RELEASE':
                _state["drag_mode"] = None
                tag_redraw_view3d()
                return {'RUNNING_MODAL'}

        return {'RUNNING_MODAL'}


class SNAPPIVOT_OT_reset_manual(bpy.types.Operator):
    bl_idname = "snappivot.reset_manual"
    bl_label = "Reset"
    bl_description = "Return the pivot preview back to the object's original pivot"

    def execute(self, context):
        if not _state["active"]:
            return {'CANCELLED'}
        _state["pivot_pos"] = _state["orig_pos"].copy()
        tag_redraw_view3d()
        return {'FINISHED'}


class SNAPPIVOT_OT_save_manual(bpy.types.Operator):
    bl_idname = "snappivot.save_manual"
    bl_label = "Save Pivot"
    bl_description = "Save the pivot to the object origin without moving the mesh"

    def execute(self, context):
        if not _state["active"]:
            self.report({'WARNING'}, "No manual pivot is being edited")
            return {'CANCELLED'}
        finish_manual_state(save=True, context=context)
        self.report({'INFO'}, "Pivot saved")
        return {'FINISHED'}


class SNAPPIVOT_OT_cancel_manual(bpy.types.Operator):
    bl_idname = "snappivot.cancel_manual"
    bl_label = "Cancel"
    bl_description = "Cancel manual pivot editing"

    def execute(self, context):
        if not _state["active"]:
            return {'CANCELLED'}
        finish_manual_state(save=False, context=context)
        return {'FINISHED'}


# =========================================================
# APPLY ROTATION + SCALE (WORKS IN EDIT MODE TOO)
# =========================================================

class SNAPPIVOT_OT_apply(bpy.types.Operator):
    bl_idname = "snappivot.apply"
    bl_label = "Apply Rotation + Scale"

    def execute(self, context):
        active = context.active_object
        prev_mode = ensure_object_mode(context)

        objects = [obj for obj in context.selected_objects if valid_object(obj)]
        if not objects:
            restore_mode(active, prev_mode, context)
            return {'CANCELLED'}

        skipped = []
        for obj in objects:
            bpy.ops.object.select_all(action='DESELECT')
            obj.select_set(True)
            context.view_layer.objects.active = obj
            try:
                bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
            except RuntimeError:
                skipped.append(obj.name)

        bpy.ops.object.select_all(action='DESELECT')
        for obj in objects:
            if obj.name in bpy.data.objects:
                obj.select_set(True)
        context.view_layer.objects.active = active if active in objects else objects[0]

        context.view_layer.update()
        restore_mode(context.view_layer.objects.active, prev_mode, context)

        if skipped:
            self.report({'WARNING'}, f"Skipped multi-user object(s): {', '.join(skipped)}")
        return {'FINISHED'}


# =========================================================
# PANEL
# =========================================================

class SNAPPIVOT_PT_panel(bpy.types.Panel):
    bl_label = "SnapPivot"
    bl_idname = "SNAPPIVOT_PT_PANEL"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "SnapPivot"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.snappivot_settings
        ts = context.tool_settings
        active_manual = is_manual_active()

        # =================================================
        # HEADER
        # =================================================

        box = layout.box()
        box.row().label(text="SNAPPIVOT", icon='OBJECT_ORIGIN')
        box.label(text="Pivot-Only Mode (Mesh Locked)" if active_manual else "Object & Edit Mode • Blender 4 & 5")

        # =================================================
        # AUTOMATIC PIVOT
        # =================================================

        box = layout.box()
        box.enabled = not active_manual
        box.label(text="Pivot Position", icon='PIVOT_MEDIAN')

        row = box.row()
        row.alignment = 'CENTER'
        row.operator("snappivot.top", text="▲ TOP")

        row = box.row(align=True)
        row.operator("snappivot.left", text="◀ LEFT")
        row.operator("snappivot.center", text="● CENTER")
        row.operator("snappivot.right", text="RIGHT ▶")

        row = box.row(align=True)
        row.operator("snappivot.front", text="FRONT")
        row.operator("snappivot.back", text="BACK")

        row = box.row()
        row.alignment = 'CENTER'
        row.operator("snappivot.bottom", text="▼ BOTTOM")

        # =================================================
        # MANUAL PIVOT
        # =================================================

        box = layout.box()
        box.label(text="Manual Pivot", icon='PIVOT_CURSOR')

        if not active_manual:
            box.prop(settings, "auto_enable_snap")
            row = box.row()
            row.scale_y = 1.35
            row.operator("snappivot.edit_manual", text="Edit Manual Pivot", icon='PIVOT_CURSOR')
        else:
            mode_label = "Edit Mode" if _state["orig_mode"] == 'EDIT' else "Object Mode"
            box.label(text=f"Target: {_state['target_name']} ({mode_label})", icon='LOCKED')

            snap_box = box.box()
            row = snap_box.row(align=True)
            row.operator(
                "snappivot.toggle_snap",
                text="Snap: ON" if ts.use_snap else "Snap: OFF",
                icon='SNAP_ON' if ts.use_snap else 'SNAP_OFF',
                depress=ts.use_snap,
            )
            op_all = row.operator(
                "snappivot.set_snap",
                text="All (V+E+F)",
                depress={'VERTEX', 'EDGE', 'FACE'}.issubset(ts.snap_elements) and ts.use_snap,
            )
            op_all.mode = 'ALL'

            grid = snap_box.grid_flow(row_major=True, columns=2, even_columns=True, align=True)
            for enum_id, label, icon in SNAP_MODES:
                op = grid.operator(
                    "snappivot.set_snap",
                    text=label,
                    icon=icon,
                    depress=(enum_id in ts.snap_elements) and ts.use_snap,
                )
                op.mode = enum_id

            snap_box.label(text="Click = solo  •  Shift+Click = combine")

            vis_box = box.box()
            vis_box.label(text="Gizmo Display", icon='GIZMO')
            vis_box.prop(settings, "gizmo_size", slider=True)
            row = vis_box.row(align=True)
            row.prop(settings, "show_axes", toggle=True)
            row.prop(settings, "show_guide", toggle=True)
            row.prop(settings, "show_hud", toggle=True)

            row = box.row()
            row.scale_y = 1.4
            row.operator("snappivot.save_manual", text="Save Pivot", icon='CHECKMARK')

            row = box.row(align=True)
            row.operator("snappivot.reset_manual", text="Reset", icon='LOOP_BACK')
            row.operator("snappivot.cancel_manual", text="Cancel", icon='X')

        # =================================================
        # EXPORT PREP
        # =================================================

        box = layout.box()
        box.enabled = not active_manual
        box.label(text="Export Prep", icon='EXPORT')
        box.operator("snappivot.apply", text="Apply Rotation + Scale")

        # =================================================
        # LOCAL AXIS INFO
        # =================================================

        box = layout.box()
        box.label(text="Local Axis", icon='ORIENTATION_GIMBAL')
        box.label(text="Top / Bottom = Local Z")
        box.label(text="Left / Right = Local X")
        box.label(text="Front / Back = Local Y")
        box.label(text="1 Blender Unit = 1 Meter")


# =========================================================
# REGISTER
# =========================================================

classes = (
    SNAPPIVOT_PG_settings,

    SNAPPIVOT_OT_bottom,
    SNAPPIVOT_OT_top,
    SNAPPIVOT_OT_left,
    SNAPPIVOT_OT_right,
    SNAPPIVOT_OT_front,
    SNAPPIVOT_OT_back,
    SNAPPIVOT_OT_center,

    SNAPPIVOT_OT_toggle_snap,
    SNAPPIVOT_OT_set_snap,

    SNAPPIVOT_OT_edit_manual,
    SNAPPIVOT_OT_reset_manual,
    SNAPPIVOT_OT_save_manual,
    SNAPPIVOT_OT_cancel_manual,

    SNAPPIVOT_OT_apply,

    SNAPPIVOT_PT_panel,
)


def register():
    remove_draw_handler()

    old_load = bpy.app.driver_namespace.pop(LOAD_KEY, None)
    if old_load and old_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(old_load)

    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Scene.snappivot_settings = bpy.props.PointerProperty(type=SNAPPIVOT_PG_settings)

    bpy.app.handlers.load_post.append(_on_load_post)
    bpy.app.driver_namespace[LOAD_KEY] = _on_load_post


def unregister():
    _state["active"] = False
    _state["cache"] = None
    remove_draw_handler()

    old_load = bpy.app.driver_namespace.pop(LOAD_KEY, None)
    if old_load and old_load in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(old_load)
    if _on_load_post in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_on_load_post)

    if hasattr(bpy.types.Scene, "snappivot_settings"):
        del bpy.types.Scene.snappivot_settings

    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)


if __name__ == "__main__":
    register()