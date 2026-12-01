
#!/usr/bin/env python3

from pathlib import Path
import xml.etree.ElementTree as ET


# Locate the worlds directory
WORLD_DIR = Path(__file__).resolve().parent.parent / "worlds"

INPUT_FILE = WORLD_DIR / "empty_test.sdf"
OUTPUT_FILE = WORLD_DIR / "combined.sdf"

# Load the original empty environment
tree = ET.parse(INPUT_FILE)
root = tree.getroot()
world = root.find("world")

world.set("name", "combined")

# Environment parameters
WORLD_LENGTH = 20.0
WORLD_WIDTH = 8.0

WALL_HEIGHT = 0.5
WALL_THICKNESS = 0.2

OBSTACLE_LENGTH = 2.0

WIDE_GAP = 1.20
NARROW_GAP = 0.45
BYPASS_GAP = 0.45


# Resize ground plane
for size in world.findall(".//plane/size"):
    size.text = f"{WORLD_LENGTH} {WORLD_WIDTH}"


# Function to create a rectangular obstacle
def add_box(name, x, y, length, width,
            height=0.5, color="0.5 0.5 0.5 1"):

    model = ET.SubElement(world, "model", name=name)

    ET.SubElement(model, "static").text = "true"

    ET.SubElement(model, "pose").text = (
        f"{x} {y} {height / 2} 0 0 0"
    )

    link = ET.SubElement(model, "link", name="link")

    # Collision geometry
    collision = ET.SubElement(
        link, "collision", name="collision"
    )

    geometry = ET.SubElement(collision, "geometry")
    box = ET.SubElement(geometry, "box")

    ET.SubElement(box, "size").text = (
        f"{length} {width} {height}"
    )

    # Visual geometry
    visual = ET.SubElement(
        link, "visual", name="visual"
    )

    geometry = ET.SubElement(visual, "geometry")
    box = ET.SubElement(geometry, "box")

    ET.SubElement(box, "size").text = (
        f"{length} {width} {height}"
    )

    # Obstacle color
    material = ET.SubElement(visual, "material")

    ET.SubElement(material, "ambient").text = color
    ET.SubElement(material, "diffuse").text = color


# ==========================================
# 1. Environment boundary walls
# ==========================================

wall_color = "0.6 0.6 0.6 1"

add_box(
    "north_wall",
    0, WORLD_WIDTH / 2 + WALL_THICKNESS / 2,
    WORLD_LENGTH + 2 * WALL_THICKNESS,
    WALL_THICKNESS,
    WALL_HEIGHT, wall_color
)

add_box(
    "south_wall",
    0, -WORLD_WIDTH / 2 - WALL_THICKNESS / 2,
    WORLD_LENGTH + 2 * WALL_THICKNESS,
    WALL_THICKNESS,
    WALL_HEIGHT, wall_color
)

add_box(
    "east_wall",
    WORLD_LENGTH / 2 + WALL_THICKNESS / 2, 0,
    WALL_THICKNESS, WORLD_WIDTH,
    WALL_HEIGHT, wall_color
)

add_box(
    "west_wall",
    -WORLD_LENGTH / 2 - WALL_THICKNESS / 2, 0,
    WALL_THICKNESS, WORLD_WIDTH,
    WALL_HEIGHT, wall_color
)


# ==========================================
# 2. Preserve region: wide corridor
# ==========================================

def add_corridor(name, x, gap, color):

    obstacle_width = (WORLD_WIDTH - gap) / 2

    y_offset = gap / 2 + obstacle_width / 2

    add_box(
        name + "_north",
        x, y_offset,
        OBSTACLE_LENGTH,
        obstacle_width,
        WALL_HEIGHT, color
    )

    add_box(
        name + "_south",
        x, -y_offset,
        OBSTACLE_LENGTH,
        obstacle_width,
        WALL_HEIGHT, color
    )


add_corridor(
    "preserve",
    x=-5.0,
    gap=WIDE_GAP,
    color="0.2 0.6 0.3 1"
)


# ==========================================
# 3. Deform region: narrow corridor
# ==========================================

add_corridor(
    "deform",
    x=0.0,
    gap=NARROW_GAP,
    color="0.9 0.5 0.1 1"
)


# ==========================================
# 4. Reconfigure region: central obstacle
# ==========================================

central_width = WORLD_WIDTH - 2 * BYPASS_GAP

add_box(
    "reconfigure_obstacle",
    x=5.0,
    y=0.0,
    length=OBSTACLE_LENGTH,
    width=central_width,
    height=WALL_HEIGHT,
    color="0.5 0.2 0.7 1"
)


# ==========================================
# 5. Save the generated world
# ==========================================

ET.indent(tree, space="  ")

tree.write(
    OUTPUT_FILE,
    encoding="utf-8",
    xml_declaration=True
)

print(f"World generated: {OUTPUT_FILE}")
print(f"Environment: {WORLD_LENGTH} x {WORLD_WIDTH} m")
print(f"Preserve corridor: {WIDE_GAP} m")
print(f"Deform corridor: {NARROW_GAP} m")
print(f"Reconfigure bypasses: {BYPASS_GAP} m each")
