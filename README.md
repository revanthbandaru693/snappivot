# snappivot
Blender add-on for setting object origins: one-click bounding-box pivots and manual placement with live vertex, edge, midpoint and face snapping.

# SnapPivot

A Blender add-on for placing an object's pivot (origin) quickly and precisely, without moving the mesh.

## Features

- **One-click pivots:** Top, Bottom, Left, Right, Front, Back or Center of the local bounding box, for one or many selected objects
- **Manual pivot mode:** click or drag to place the pivot on the active object
- **Live snapping (meshes):** vertex, edge, edge midpoint and face
- **Axis lock:** drag the X, Y or Z arrow to move along a local axis
- **Visual guides:** pivot gizmo, snap highlights, guide line and status bar
- **Object and Edit Mode** support
- **Export prep:** apply rotation and scale in one click

## Requirements

Blender 4.2 or newer

## Installation

1. Download `snappivot-1.1.0.zip` from Releases (don't unzip it).
2. In Blender, open **Edit → Preferences → Get Extensions**.
3. Open the menu at the top right and choose **Install from Disk…**
4. Select the zip.

## Usage

Press **N** in the 3D Viewport and open the **SnapPivot** tab. Select an object, then use a position button or **Edit Manual Pivot**.

### Manual mode controls

| Input | Action |
|---|---|
| Left click / drag | Place pivot with snapping |
| Drag X / Y / Z arrow | Move along that axis |
| V / E / F / M | Snap to vertex / edge / face / midpoint |
| Shift + V / E / F / M | Combine snap modes |
| S | Turn snapping on or off |
| R | Reset to the original pivot |
| Enter | Save |
| Esc / Right click | Cancel |

## License

GPL-3.0-or-later
