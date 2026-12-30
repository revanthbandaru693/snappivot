# SnapPivot

Set an object's pivot (origin) in Blender in one click, or place it exactly with live snapping. The mesh doesn't move.

**[⬇ Download the latest release](../../releases/latest)** · Blender 4.2 or newer

![Manual pivot mode with face snapping](manual-mode.png)

## Install

1. Download `snappivot-1.1.0.zip` from the release page. **Don't unzip it.**
2. In Blender, open **Edit → Preferences → Get Extensions**.
3. Open the menu at the top right and choose **Install from Disk…**
4. Select the zip.
5. In the 3D Viewport, press **N** and open the **SnapPivot** tab.

## One-click pivot

Select one or more objects and press a button. Positions come from each object's local bounding box, so the pivot can sit just outside the mesh.

![The seven pivot positions](pivot-positions.png)

## Manual pivot

1. Select an object and click **Edit Manual Pivot**.
2. Click or drag to place the pivot, or drag an X / Y / Z arrow to move along one axis.
3. Press **Enter** to save or **Esc** to cancel.

### Snapping

![Vertex, edge and face snapping](snap-modes.png)

Edge midpoint snapping is also available. Snapping works on mesh objects.

| Key | Action |
|---|---|
| V / E / F / M | Snap to vertex / edge / face / midpoint |
| Shift + V / E / F / M | Combine snap modes |
| S | Turn snapping on or off |
| R | Reset to the original pivot |
| Enter | Save |
| Esc / Right click | Cancel |

## Export prep

**Apply Rotation + Scale** applies both to the selected objects before export.

## Author

[revanthbandaru693](https://github.com/revanthbandaru693) · revanthbandaru11@gmail.com

## License

[GPL-3.0-or-later](LICENSE)
