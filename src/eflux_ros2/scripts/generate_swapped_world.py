from pathlib import Path
import xml.etree.ElementTree as ET

PACKAGE_DIR = Path.home() / "eflux_ws/src/eflux_ros2"

SOURCE_WORLD = PACKAGE_DIR / "worlds/combined.sdf"
OUTPUT_WORLD = PACKAGE_DIR / "worlds/swapped.sdf"

tree = ET.parse(SOURCE_WORLD)
root = tree.getroot()

world = root.find("world")

# Rename the world.
world.set("name", "swapped")

moved = 0

# Swap obstacles based on their original X positions.
for model in world.findall("model"):

    pose = model.find("pose")

    if pose is None:
        continue

    values = [float(v) for v in pose.text.split()]

    x = values[0]
    y = values[1]

    # Exclude boundary walls and non-obstacle models.
    if model.findtext("static", "").strip().lower() not in ("true", "1"):
        continue

    if model.find(".//collision/geometry/box") is None:
        continue

    if abs(y) >= 4.0:
        continue

    if abs(x - 0.0) < 1e-6:
        values[0] = 5.0

    elif abs(x - 5.0) < 1e-6:
        values[0] = 0.0

    else:
        continue

    pose.text = " ".join(str(v) for v in values)

    moved += 1

    print(
        f"{model.get('name')}: "
        f"x = {x} -> {values[0]}"
    )

if moved != 3:
    raise RuntimeError(
        f"Expected to move 3 obstacle models, moved {moved}."
    )

ET.indent(tree, space="  ")

tree.write(
    OUTPUT_WORLD,
    encoding="utf-8",
    xml_declaration=True
)

print(f"\nSaved new world: {OUTPUT_WORLD}")
