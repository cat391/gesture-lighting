"""Intersect ideal camera fields of view with the room and horizontal slices."""

import numpy as np


def clip_polygon(vertices, point, normal):
    """Keep the part of a polygon on the inward side of a plane.

    A positive dot product means the vertex lies on the side the normal
    points toward. When an edge crosses the plane, insert the crossing point.
    """
    if len(vertices) == 0:
        return vertices

    distances = (vertices - point) @ normal
    clipped = []

    for index, end in enumerate(vertices):
        start = vertices[index - 1]
        start_distance = distances[index - 1]
        end_distance = distances[index]

        if start_distance * end_distance < 0:
            fraction = start_distance / (start_distance - end_distance)
            clipped.append(start + fraction * (end - start))

        if end_distance >= 0:
            clipped.append(end)

    return np.asarray(clipped).reshape(-1, 3)


def floor_sections(room):
    """Split the concave floor at the entrance into two convex polygons."""
    floor = room.floor
    if len(floor) == 4:
        return [floor]

    # Continue the short recess edge all the way to the opposite wall.
    split = [0, floor[2, 1], 0]
    return [np.vstack([floor[:3], split]), np.vstack([split, floor[3:]])]


def image_rays(camera):
    """Convert the four image corners into room directions at unit depth."""
    width, height = camera.width_px, camera.height_px
    corners = np.array([[0, 0, 1], [width, 0, 1], [width, height, 1], [0, height, 1]])

    # Undo the lens scale and center offset, then undo the camera rotation.
    # Rays are directions, so translation only enters when we add the lens position.
    local_rays = np.linalg.solve(camera.intrinsic_matrix, corners.T)
    return (camera.rotation.T @ local_rays).T


def inside_frame(polygon, camera):
    """Trim a horizontal polygon against all four sides of the viewing pyramid."""
    rays = image_rays(camera)

    # Each pair of adjacent rays defines one plane through the lens.
    # The corner order makes these cross products point into the frame.
    normals = np.cross(rays, np.roll(rays, -1, axis=0))
    for normal in normals:
        polygon = clip_polygon(polygon, camera.position, normal)

    return polygon


def frustum_faces(room, camera):
    """Return the four sloping sides, trimmed at the floor, walls and ceiling."""
    lens = np.array(camera.position)
    # No point in the room can be farther away than the bounding box diagonal.
    far_depth = np.linalg.norm([*room.floor[:, :2].max(axis=0), room.height])
    corners = lens + image_rays(camera) * far_depth
    faces = []

    for floor in floor_sections(room):
        # Inward normals are 90-degree turns from the ordered perimeter edges.
        edges = np.roll(floor, -1, axis=0) - floor
        inward = np.cross([0, 0, 1], edges)

        for index, corner in enumerate(corners):
            face = np.array([lens, corners[index - 1], corner])
            face = clip_polygon(face, [0, 0, 0], [0, 0, 1])
            face = clip_polygon(face, [0, 0, room.height], [0, 0, -1])

            for start, normal in zip(floor, inward):
                face = clip_polygon(face, start, normal)

            if len(face) >= 3:
                faces.append(face)

    return faces


def area(polygon):
    """Use the shoelace formula to measure a horizontal polygon in square inches."""
    x, y = polygon[:, :2].T
    return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2


def coverage_slice(room, pair, height):
    """Measure angular coverage on one level, before any occlusion tests."""
    if not 0 <= height <= room.height:
        raise ValueError("Slice height must be between the floor and the ceiling")

    polygons = {"left": [], "right": [], "both": []}
    for floor in floor_sections(room):
        section = floor + [0, 0, height]
        left = inside_frame(section, pair.left)
        right = inside_frame(section, pair.right)

        # Clipping a second time keeps only points inside both image bounds.
        polygons["left"].append(left)
        polygons["right"].append(right)
        polygons["both"].append(inside_frame(left, pair.right))

    total = area(room.floor)
    fractions = {
        name: sum(area(part) for part in parts) / total
        for name, parts in polygons.items()
    }

    # The left and right polygons each include the shared area. Count it once.
    fractions["left"] -= fractions["both"]
    fractions["right"] -= fractions["both"]
    fractions["neither"] = max(0, 1 - sum(fractions.values()))
    return polygons, fractions
