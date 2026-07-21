#!/usr/bin/env python3
"""Generate an OpenFOAM-v12 system/blockMeshDict for a 2-D L-shaped slit.

All geometric input values are expressed in millimetres. The generated
blockMeshDict uses ``convertToMeters 0.001`` so OpenFOAM converts them to SI
metres at mesh generation time.
"""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_WQ = 0.7
DEFAULT_H = 10.0
DEFAULT_OUTPUT_PATH = "system/blockMeshDict"
Z_THICKNESS = 0.02
OUTLET_WIDTH = 0.1
CHAMBER_WIDTH = 4.0
OUTLET_BOTTOM = -1.0
CHAMBER_HEIGHT = 3.0
BASE_CELL_SIZE = 0.05


def _fmt(value: float) -> str:
    """Format a floating-point value compactly for an OpenFOAM dictionary."""
    return f"{value:.12g}"


def _face_y_min(v000: int, v100: int, _v110: int, _v010: int, v001: int, v101: int, _v111: int, _v011: int) -> tuple[int, int, int, int]:
    return (v000, v100, v101, v001)


def _face_y_max(_v000: int, _v100: int, v110: int, v010: int, _v001: int, _v101: int, v111: int, v011: int) -> tuple[int, int, int, int]:
    return (v010, v011, v111, v110)


def _face_x_min(v000: int, _v100: int, _v110: int, v010: int, v001: int, _v101: int, _v111: int, v011: int) -> tuple[int, int, int, int]:
    return (v000, v001, v011, v010)


def _face_x_max(_v000: int, v100: int, v110: int, _v010: int, _v001: int, v101: int, v111: int, _v011: int) -> tuple[int, int, int, int]:
    return (v100, v110, v111, v101)


def _face_z_min(v000: int, v100: int, v110: int, v010: int, _v001: int, _v101: int, _v111: int, _v011: int) -> tuple[int, int, int, int]:
    return (v000, v010, v110, v100)


def _face_z_max(_v000: int, _v100: int, _v110: int, _v010: int, v001: int, v101: int, v111: int, v011: int) -> tuple[int, int, int, int]:
    return (v001, v101, v111, v011)


def _cells(length: float) -> int:
    """Return a simple positive cell count for a length in millimetres."""
    return max(1, round(length / BASE_CELL_SIZE))


def _format_faces(faces: list[tuple[int, int, int, int]], indent: str = "            ") -> str:
    if not faces:
        return ""
    return "\n".join(f"{indent}({a} {b} {c} {d})" for a, b, c, d in faces)


def build_block_mesh_dict(wq: float = DEFAULT_WQ, h: float = DEFAULT_H) -> str:
    """Build the blockMeshDict text for the parameterised 6-block L-shaped slit."""
    if not (OUTLET_WIDTH < wq < CHAMBER_WIDTH):
        raise ValueError(f"wq must satisfy {OUTLET_WIDTH} < wq < {CHAMBER_WIDTH} to keep all 6 blocks non-degenerate")
    if h <= 0.0:
        raise ValueError("h must be positive")

    x_coords = [0.0, OUTLET_WIDTH, wq, CHAMBER_WIDTH]
    y_coords = [OUTLET_BOTTOM, 0.0, h, h + CHAMBER_HEIGHT]
    z_coords = [0.0, Z_THICKNESS]

    def vid(ix: int, iy: int, iz: int) -> int:
        return iz * len(y_coords) * len(x_coords) + iy * len(x_coords) + ix

    vertices = [
        (x, y, z)
        for z in z_coords
        for y in y_coords
        for x in x_coords
    ]

    # Six conformal blocks. Every neighbouring block references the same point
    # labels on shared faces, so no slave/master walls or mergePatchPairs are
    # required at the step transitions.
    block_specs = [
        (0, 0, "Block 0: outlet leg, x: 0..0.1, y: -1..0"),
        (0, 1, "Block 1: lower vertical slit, x: 0..0.1, y: 0..h"),
        (1, 1, "Block 2: slit shoulder, x: 0.1..wq, y: 0..h"),
        (0, 2, "Block 3: upper chamber left, x: 0..0.1, y: h..h+3"),
        (1, 2, "Block 4: upper chamber middle, x: 0.1..wq, y: h..h+3"),
        (2, 2, "Block 5: upper chamber right, x: wq..4, y: h..h+3"),
    ]

    blocks: list[tuple[tuple[int, int, int, int, int, int, int, int], int, int, str]] = []
    patch_faces: dict[str, list[tuple[int, int, int, int]]] = {
        "inlet": [],
        "OutflowBC": [],
        "EngineLiner": [],
        "PistonTopLand": [],
        "upWall": [],
        "leftWall": [],
        "frontAndBack": [],
    }

    for ix, iy, comment in block_specs:
        block_vertices = (
            vid(ix, iy, 0),
            vid(ix + 1, iy, 0),
            vid(ix + 1, iy + 1, 0),
            vid(ix, iy + 1, 0),
            vid(ix, iy, 1),
            vid(ix + 1, iy, 1),
            vid(ix + 1, iy + 1, 1),
            vid(ix, iy + 1, 1),
        )
        blocks.append((block_vertices, _cells(x_coords[ix + 1] - x_coords[ix]), _cells(y_coords[iy + 1] - y_coords[iy]), comment))

        patch_faces["frontAndBack"].append(_face_z_min(*block_vertices))
        patch_faces["frontAndBack"].append(_face_z_max(*block_vertices))

        # Exterior and step-wall patches only. Faces shared by two blocks are
        # deliberately omitted from boundary patches so they remain internal.
        if iy == 0:
            patch_faces["OutflowBC"].append(_face_y_min(*block_vertices))
        if iy == 2:
            patch_faces["inlet"].append(_face_y_max(*block_vertices))
        if ix == 0:
            patch_faces["leftWall"].append(_face_x_min(*block_vertices))
        if ix == 0 and iy == 0:
            patch_faces["EngineLiner"].append(_face_x_max(*block_vertices))
        if ix == 2 and iy == 2:
            patch_faces["EngineLiner"].append(_face_x_max(*block_vertices))
        if ix == 1 and iy == 1:
            patch_faces["PistonTopLand"].append(_face_y_min(*block_vertices))
        if ix == 2 and iy == 2:
            patch_faces["PistonTopLand"].append(_face_y_min(*block_vertices))

    vertex_lines = "\n".join(
        f"    ({_fmt(x)} {_fmt(y)} {_fmt(z)}) // {i}"
        for i, (x, y, z) in enumerate(vertices)
    )
    block_lines = "\n".join(
        f"    hex ({' '.join(str(v) for v in block_vertices)}) ({nx} {ny} 1) simpleGrading (1 1 1) // {comment}"
        for block_vertices, nx, ny, comment in blocks
    )

    def patch(name: str, patch_type: str) -> str:
        face_lines = _format_faces(patch_faces[name])
        return f"""    {name}
    {{
        type {patch_type};
        faces
        (
{face_lines}
        );
    }}"""

    text = f"""/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  12                                    |
|   \\\\  /    A nd           | Website:  https://openfoam.org                  |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

convertToMeters 0.001;

vertices
(
{vertex_lines}
);

blocks
(
{block_lines}
);

edges
(
);

boundary
(
{patch("inlet", "patch")}

{patch("OutflowBC", "patch")}

{patch("EngineLiner", "wall")}

{patch("PistonTopLand", "wall")}

{patch("upWall", "wall")}

{patch("leftWall", "wall")}

{patch("frontAndBack", "empty")}
);

// No slave/master patches and no mergePatchPairs are used; conformal shared
// points make all block interfaces internal.

// ************************************************************************* //
"""
    return text


def write_block_mesh_dict(wq: float = DEFAULT_WQ, h: float = DEFAULT_H, output_path: str = DEFAULT_OUTPUT_PATH) -> Path:
    """Write the generated blockMeshDict and return its path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_block_mesh_dict(wq=wq, h=h), encoding="utf-8")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate an OpenFOAM-v12 system/blockMeshDict for a 2-D L-shaped slit.")
    parser.add_argument("--wq", type=float, default=DEFAULT_WQ, help="Slit width in mm (default: 0.7).")
    parser.add_argument("--h", type=float, default=DEFAULT_H, help="Slit height in mm (default: 10.0).")
    parser.add_argument("--output-path", default=DEFAULT_OUTPUT_PATH, help='Output path (default: "system/blockMeshDict").')
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    path = write_block_mesh_dict(wq=args.wq, h=args.h, output_path=args.output_path)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
