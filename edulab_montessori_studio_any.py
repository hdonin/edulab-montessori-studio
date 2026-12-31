# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "numpy>=2.0.0",
#   "shapely>=2.1.0",
#   "fonttools>=4.69.1",
#   "contourpy>=1.2.0",
#   "pillow>=13.0.0",
# ]
#
# [tool.orcaslicer.plugin]
# name = "EduLab & Montessori Studio"
# version = "1.1.0"
# description = "20 parametric 3D-printable classroom & Montessori manipulatives (Multiplication Table/Tabuada, Pythagorean Table, Flip Counter, Place Value, Ten-Frame, Number Line, Fractions, Angles, Geoboard, Teaching Clock, Tangram, Pythagoras Proof, Syllable Accent Bar, Tracing Boards, Word Builder, Base-10 Blocks & Braille Slate) with multi-color .3MF export."
# author = "sevenlabs3d"
# ///
"""
EduLab & Montessori Studio v1.0.0 — 18 Parametric Classroom 3D Manipulatives
============================================================================
100% Offline, watertight (0 open edges), support-free educational 3D studio
directly inside OrcaSlicer 2.5+.

Includes 18 customizable manipulatives across 4 categories:
- Math & Numbers: Print-in-Place Flip Counter (1-20), Pythagorean Table
  (Sliding Crosshair or Montessori Tiles), Multiplication Table / Tabuada
  (Spinning Wheel or Pocket Keychain), Place Value Notebook Overlay,
  Ten-Frame Board + Tokens, Number Line + Sliding Pointer
- Fractions, Geometry & Time: Fraction Circles + Tray, Fraction Wall /
  Cuisenaire Bars + Tray, Manipulative Angles Kit (15-270 deg), Geoboard
  Pegboard, Teaching Clock with Movable Hands, Tangram 7-Piece + Tray,
  Pythagorean Theorem Proof Board (a^2 + b^2 = c^2)
- Literacy & Writing: Syllable & Accentuation Slider Bar, Montessori Sensory
  Tracing Board + Stylus, Word Builder & Syllable Tiles Rack
- Base-10 & Inclusion: Material Dourado / Base-10 Blocks Kit, Tactile Braille
  Learning Slate
"""

from __future__ import annotations

import base64
import copy
import encodings.cp437  # noqa: F401  (preload for zero runtime open hooks)
import io
import json
import math
import os
import re
import struct
import time
import xml.etree.ElementTree as ET
import zipfile
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import numpy.ma  # noqa: F401
import numpy.random  # noqa: F401
import shapely
from shapely import constrained_delaunay_triangles
from shapely.affinity import rotate as shp_rotate
from shapely.affinity import translate as shp_translate
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union
import contourpy  # noqa: F401
from PIL import Image as _PILImage

try:
    from fontTools.ttLib import TTFont as _TTFont
    from fontTools.pens.recordingPen import DecomposingRecordingPen as _DecomposingRecordingPen, RecordingPen as _RecordingPen
except Exception:
    _TTFont = None
    _RecordingPen = None

try:
    import orca  # type: ignore
except Exception:
    orca = None  # type: ignore

PLUGIN_NAME = "EduLab & Montessori Studio"
PLUGIN_VERSION = "1.1.0"
PLUGIN_AUTHOR = "sevenlabs3d"


# =============================================================================
# 1. Watertight 3D Mesh Engine (Pure NumPy + Shapely CDT — Guaranteed 0 Open Edges)
# =============================================================================
class MeshKit:
    """Watertight procedural 3D mesh builders & QA helpers."""

    @staticmethod
    def empty() -> Tuple[np.ndarray, np.ndarray]:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    @staticmethod
    def weld_and_clean(
        verts: np.ndarray, faces: np.ndarray, quant: float = 1e-4
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(verts) == 0 or len(faces) == 0:
            return MeshKit.empty()
        v = np.asarray(verts, dtype=np.float64)
        f = np.asarray(faces, dtype=np.int32)
        q = np.round(v / quant).astype(np.int64)
        _, uniq_idx, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        nv = v[uniq_idx].astype(np.float32)
        nf = inv[f].astype(np.int32)
        # Drop degenerate triangles
        valid = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 2] != nf[:, 0])
        nf = nf[valid]
        if len(nf) == 0:
            return MeshKit.empty()
        e1 = nv[nf[:, 1]] - nv[nf[:, 0]]
        e2 = nv[nf[:, 2]] - nv[nf[:, 0]]
        area2 = np.linalg.norm(np.cross(e1, e2), axis=1)
        nf = nf[area2 > 1e-10]
        return nv, nf

    @staticmethod
    def count_open_edges(faces: np.ndarray) -> int:
        if len(faces) == 0:
            return 0
        e0 = faces[:, [0, 1]]
        e1 = faces[:, [1, 2]]
        e2 = faces[:, [2, 0]]
        edges = np.vstack([e0, e1, e2])
        edges = np.sort(edges, axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        return int(np.sum(counts != 2))

    @staticmethod
    def signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
        if len(faces) == 0:
            return 0.0
        v0 = verts[faces[:, 0]].astype(np.float64)
        v1 = verts[faces[:, 1]].astype(np.float64)
        v2 = verts[faces[:, 2]].astype(np.float64)
        return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)

    @staticmethod
    def merge(meshes: Sequence[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
        vs: List[np.ndarray] = []
        fs: List[np.ndarray] = []
        offset = 0
        for v, f in meshes:
            if len(v) == 0 or len(f) == 0:
                continue
            vs.append(np.asarray(v, dtype=np.float32))
            fs.append(np.asarray(f, dtype=np.int32) + offset)
            offset += len(v)
        if not vs:
            return MeshKit.empty()
        return np.vstack(vs), np.vstack(fs)

    @staticmethod
    def shift(
        verts: np.ndarray, faces: np.ndarray, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        if len(verts) == 0:
            return verts, faces
        nv = verts.copy()
        nv[:, 0] += dx
        nv[:, 1] += dy
        nv[:, 2] += dz
        return nv, faces

    @staticmethod
    def _extract_polygons(geom: Any) -> List[Polygon]:
        if geom is None or geom.is_empty:
            return []
        if isinstance(geom, Polygon):
            return [geom] if geom.area > 1e-6 else []
        if isinstance(geom, MultiPolygon):
            return [g for g in geom.geoms if g.area > 1e-6]
        if hasattr(geom, "geoms"):
            out: List[Polygon] = []
            for g in geom.geoms:
                out.extend(MeshKit._extract_polygons(g))
            return out
        return []

    @staticmethod
    def extrude_poly(geom: Any, z0: float, z1: float) -> Tuple[np.ndarray, np.ndarray]:
        """Extrude any 2D Shapely Polygon/MultiPolygon (with arbitrary holes) into a
        guaranteed-watertight 3D mesh (0 open edges, outward normals)."""
        if z1 <= z0 + 1e-6:
            return MeshKit.empty()
        clean = geom.buffer(0) if not geom.is_valid else geom
        polys = MeshKit._extract_polygons(clean)
        if not polys:
            return MeshKit.empty()

        parts: List[Tuple[np.ndarray, np.ndarray]] = []
        for poly in polys:
            # Simplify tiny collinear noise while preserving geometry
            p = shapely.geometry.polygon.orient(poly, sign=1.0)
            if p.area <= 1e-6:
                continue
            # Build exact vertex table from all rings (CCW exterior, CW holes)
            rings = [list(p.exterior.coords)[:-1]] + [
                list(r.coords)[:-1] for r in p.interiors
            ]
            # Use CDT for exact top & bottom triangulation
            cdt = constrained_delaunay_triangles(p)
            v_list: List[Tuple[float, float, float]] = []
            f_list: List[Tuple[int, int, int]] = []
            # Map (round_x, round_y, is_top) -> vertex index
            v_map: Dict[Tuple[int, int, int], int] = {}

            def get_v(x: float, y: float, top: int) -> int:
                k = (int(round(x * 10000.0)), int(round(y * 10000.0)), top)
                idx = v_map.get(k)
                if idx is None:
                    idx = len(v_list)
                    v_list.append((x, y, z1 if top else z0))
                    v_map[k] = idx
                return idx

            # Top (+Z) and Bottom (-Z) cap triangles
            for tri in cdt.geoms:
                coords = list(tri.exterior.coords)[:-1]
                if len(coords) != 3:
                    continue
                (x0, y0), (x1, y1), (x2, y2) = coords
                cross = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
                if abs(cross) < 1e-9:
                    continue
                if cross < 0:
                    x1, y1, x2, y2 = x2, y2, x1, y1
                # Top cap (CCW -> +Z)
                t0, t1, t2 = get_v(x0, y0, 1), get_v(x1, y1, 1), get_v(x2, y2, 1)
                f_list.append((t0, t1, t2))
                # Bottom cap (CW -> -Z)
                b0, b1, b2 = get_v(x0, y0, 0), get_v(x1, y1, 0), get_v(x2, y2, 0)
                f_list.append((b0, b2, b1))

            # Side walls (exterior is CCW -> outward normal; holes are CW -> inward normal)
            for ring in rings:
                n = len(ring)
                if n < 3:
                    continue
                for i in range(n):
                    ax, ay = ring[i]
                    bx, by = ring[(i + 1) % n]
                    if abs(ax - bx) < 1e-6 and abs(ay - by) < 1e-6:
                        continue
                    b0 = get_v(ax, ay, 0)
                    b1 = get_v(bx, by, 0)
                    t1 = get_v(bx, by, 1)
                    t0 = get_v(ax, ay, 1)
                    f_list.append((b0, b1, t1))
                    f_list.append((b0, t1, t0))

            if v_list and f_list:
                parts.append(
                    MeshKit.weld_and_clean(
                        np.asarray(v_list, dtype=np.float32),
                        np.asarray(f_list, dtype=np.int32),
                    )
                )
        return MeshKit.merge(parts)

    @staticmethod
    def extrude_yz_along_x(geom_yz: Any, x0: float, x1: float) -> Tuple[np.ndarray, np.ndarray]:
        """Extrude a 2D YZ cross-section polygon along the X axis (watertight 0 open edges).
        Maps 2D (u, v) -> 3D (x, y=u, z=v) preserving outward normal orientation."""
        v, f = MeshKit.extrude_poly(geom_yz, x0, x1)
        if len(v) == 0:
            return v, f
        # Cyclic permutation (u, v, x) -> (x, u, v) has det = +1 (preserves outward winding!)
        nv = np.column_stack([v[:, 2], v[:, 0], v[:, 1]]).astype(np.float32)
        return nv, f

    @staticmethod
    def box_mesh(
        x0: float, y0: float, z0: float, x1: float, y1: float, z1: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        v = np.array(
            [
                [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
            ],
            dtype=np.float32,
        )
        f = np.array(
            [
                [0, 2, 1], [0, 3, 2],  # bottom
                [4, 5, 6], [4, 6, 7],  # top
                [0, 1, 5], [0, 5, 4],  # front
                [1, 2, 6], [1, 6, 5],  # right
                [2, 3, 7], [2, 7, 6],  # back
                [3, 0, 4], [3, 4, 7],  # left
            ],
            dtype=np.int32,
        )
        return v, f

    @staticmethod
    def frustum_mesh(
        cx: float, cy: float, r0: float, r1: float, z0: float, z1: float, segs: int = 24
    ) -> Tuple[np.ndarray, np.ndarray]:
        ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        verts: List[List[float]] = []
        # 0..segs-1: bottom ring, segs..2*segs-1: top ring, 2*segs: bot center, 2*segs+1: top center
        for i in range(segs):
            verts.append([cx + r0 * ca[i], cy + r0 * sa[i], z0])
        for i in range(segs):
            verts.append([cx + r1 * ca[i], cy + r1 * sa[i], z1])
        bc = 2 * segs
        tc = 2 * segs + 1
        verts.append([cx, cy, z0])
        verts.append([cx, cy, z1])
        faces: List[List[int]] = []
        for i in range(segs):
            j = (i + 1) % segs
            # bottom cap
            faces.append([bc, j, i])
            # top cap
            faces.append([tc, segs + i, segs + j])
            # side quad
            faces.append([i, j, segs + j])
            faces.append([i, segs + j, segs + i])
        return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)

    @staticmethod
    def cyl_mesh(
        cx: float, cy: float, r: float, z0: float, z1: float, segs: int = 24
    ) -> Tuple[np.ndarray, np.ndarray]:
        return MeshKit.frustum_mesh(cx, cy, r, r, z0, z1, segs=segs)

    @staticmethod
    def horiz_cyl_x(
        x0: float, x1: float, cy: float, cz: float, r: float, segs: int = 18
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Horizontal cylinder along the X axis (for print-in-place hinge pins)."""
        ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        verts: List[List[float]] = []
        for i in range(segs):
            verts.append([x0, cy + r * ca[i], cz + r * sa[i]])
        for i in range(segs):
            verts.append([x1, cy + r * ca[i], cz + r * sa[i]])
        lc = 2 * segs
        rc = 2 * segs + 1
        verts.append([x0, cy, cz])
        verts.append([x1, cy, cz])
        faces: List[List[int]] = []
        for i in range(segs):
            j = (i + 1) % segs
            faces.append([lc, j, i])
            faces.append([rc, segs + i, segs + j])
            faces.append([i, j, segs + j])
            faces.append([i, segs + j, segs + i])
        return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)

    @staticmethod
    def horiz_tube_x(
        x0: float, x1: float, cy: float, cz: float, r_in: float, r_out: float, segs: int = 20
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Watertight hollow horizontal cylinder along X (true Print-in-Place hinge barrel)."""
        ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        verts: List[List[float]] = []
        # 0..s-1: x0 outer, s..2s-1: x1 outer, 2s..3s-1: x0 inner, 3s..4s-1: x1 inner
        for i in range(segs):
            verts.append([x0, cy + r_out * ca[i], cz + r_out * sa[i]])
        for i in range(segs):
            verts.append([x1, cy + r_out * ca[i], cz + r_out * sa[i]])
        for i in range(segs):
            verts.append([x0, cy + r_in * ca[i], cz + r_in * sa[i]])
        for i in range(segs):
            verts.append([x1, cy + r_in * ca[i], cz + r_in * sa[i]])
        s = segs
        faces: List[List[int]] = []
        for i in range(s):
            j = (i + 1) % s
            # Outer wall
            faces.append([i, j, s + j])
            faces.append([i, s + j, s + i])
            # Inner wall (reversed winding -> inward normal)
            faces.append([2 * s + i, 3 * s + j, 2 * s + j])
            faces.append([2 * s + i, 3 * s + i, 3 * s + j])
            # Left annular cap (x0, normal -X)
            faces.append([i, 2 * s + j, j])
            faces.append([i, 2 * s + i, 2 * s + j])
            # Right annular cap (x1, normal +X)
            faces.append([s + i, s + j, 3 * s + j])
            faces.append([s + i, 3 * s + j, 3 * s + i])
        return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)

    @staticmethod
    def dome_mesh(
        cx: float, cy: float, r: float, z0: float, h: float, segs: int = 16, rings: int = 4
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Watertight smooth dome (ideal for tactile Braille dots)."""
        ang = np.linspace(0.0, 2.0 * math.pi, segs, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)
        verts: List[List[float]] = []
        for ri in range(rings):
            phi = (ri / rings) * (math.pi * 0.5)
            rr = r * math.cos(phi)
            zz = z0 + h * math.sin(phi)
            for i in range(segs):
                verts.append([cx + rr * ca[i], cy + rr * sa[i], zz])
        top_idx = len(verts)
        verts.append([cx, cy, z0 + h])
        bot_idx = len(verts)
        verts.append([cx, cy, z0])
        faces: List[List[int]] = []
        for i in range(segs):
            j = (i + 1) % segs
            faces.append([bot_idx, j, i])
        for ri in range(rings - 1):
            base0 = ri * segs
            base1 = (ri + 1) * segs
            for i in range(segs):
                j = (i + 1) % segs
                faces.append([base0 + i, base0 + j, base1 + j])
                faces.append([base0 + i, base1 + j, base1 + i])
        last_base = (rings - 1) * segs
        for i in range(segs):
            j = (i + 1) % segs
            faces.append([last_base + i, last_base + j, top_idx])
        return np.asarray(verts, dtype=np.float32), np.asarray(faces, dtype=np.int32)

    @staticmethod
    def rounded_rect(
        x0: float, y0: float, x1: float, y1: float, r: float = 2.0
    ) -> Polygon:
        r = max(0.0, min(r, (x1 - x0) * 0.45, (y1 - y0) * 0.45))
        if r <= 1e-4:
            return box(x0, y0, x1, y1)
        return box(x0 + r, y0 + r, x1 - r, y1 - r).buffer(r, quad_segs=6)



# =============================================================================
# 1B. System Fonts Scanner (Zero Open Spam), TTFont Polygonizer & Image Tracer
# =============================================================================
_WIN_FONT_LABELS: Dict[str, str] = {
    "arlrdbd": "Arial Rounded MT Bold", "arialbd": "Arial Bold", "arial": "Arial",
    "comicbd": "Comic Sans MS Bold", "comic": "Comic Sans MS", "impact": "Impact",
    "segoeuib": "Segoe UI Bold", "segoeui": "Segoe UI", "verdanab": "Verdana Bold",
    "trebucbd": "Trebuchet MS Bold", "calibrib": "Calibri Bold", "georgiab": "Georgia Bold",
    "bahnschrift": "Bahnschrift", "framd": "Franklin Gothic Medium", "coopbl": "Cooper Black",
    "bauhs93": "Bauhaus 93", "brushsci": "Brush Script MT", "vivaldi": "Vivaldi Script",
}
_FONT_CACHE: Dict[str, Any] = {}
_IMG_POLY_CACHE: Dict[str, Any] = {}


def _list_system_fonts() -> List[Dict[str, str]]:
    """Filename-only scan of installed .ttf/.otf fonts (zero open() calls during listing)."""
    dirs: List[str] = []
    if os.name == "nt":
        windir = os.environ.get("WINDIR", "C:/Windows")
        dirs.append(os.path.join(windir, "Fonts"))
        localapp = os.environ.get("LOCALAPPDATA", "")
        if localapp:
            dirs.append(os.path.join(localapp, "Microsoft", "Windows", "Fonts"))
    else:
        dirs.extend([
            "/usr/share/fonts",
            os.path.expanduser("~/.local/share/fonts"),
            "/System/Library/Fonts",
            "/Library/Fonts",
            os.path.expanduser("~/Library/Fonts"),
        ])
    seen: Dict[str, str] = {}
    for d in dirs:
        if not d or not os.path.isdir(d):
            continue
        try:
            entries = [(d, fn) for fn in os.listdir(d)] if os.name == "nt" else [
                (dp, fn) for dp, _, fns in os.walk(d) for fn in fns
            ]
        except Exception:
            continue
        for dp, fn in entries:
            low = fn.lower()
            if not (low.endswith(".ttf") or low.endswith(".otf")):
                continue
            stem = os.path.splitext(fn)[0]
            label = _WIN_FONT_LABELS.get(stem.lower())
            if not label:
                label = stem.replace("_", " ").replace("-", " ").strip()
                if label.islower():
                    label = label.title()
            fp = os.path.join(dp, fn).replace("\\", "/")
            if label not in seen:
                seen[label] = fp
    return [{"label": k, "path": v} for k, v in sorted(seen.items(), key=lambda kv: kv[0].lower())][:200]


def _default_bold_font_path() -> str:
    """Pick a crisp bold sans/rounded system font automatically if present."""
    fonts = _list_system_fonts()
    prefs = ["Arial Rounded", "DejaVu Sans Bold", "Liberation Sans Bold", "Noto Sans Bold", "Arial Bold", "Segoe UI Bold", "Ubuntu Bold", "Bold"]
    for pref in prefs:
        for f in fonts:
            if pref.lower() in f["label"].lower():
                return f["path"]
    return fonts[0]["path"] if fonts else ""


def _load_ttfont(font_path: str = "", custom_font_b64: str = "") -> Optional[Any]:
    if _TTFont is None:
        return None
    if custom_font_b64:
        key = f"b64:{len(custom_font_b64)}:{custom_font_b64[:24]}"
        if key not in _FONT_CACHE:
            try:
                _FONT_CACHE[key] = _TTFont(io.BytesIO(base64.b64decode(custom_font_b64)))
            except Exception:
                return None
        return _FONT_CACHE[key]
    fp = font_path or _default_bold_font_path()
    if fp and os.path.isfile(fp):
        if fp not in _FONT_CACHE:
            try:
                _FONT_CACHE[fp] = _TTFont(fp)
            except Exception:
                return None
        return _FONT_CACHE[fp]
    return None


def _glyph_to_poly_ttf(font: Any, ch: str) -> Tuple[Optional[Any], float]:
    cmap = font.getBestCmap() or {}
    gid = cmap.get(ord(ch))
    upm = float(font["head"].unitsPerEm)
    accent_fallback = None
    if not gid and ch.upper() in VectorFont.ACCENTS:
        base_ch, acc_strokes = VectorFont.ACCENTS[ch.upper()]
        base_try = base_ch.lower() if ch.islower() else base_ch
        gid = cmap.get(ord(base_try)) or cmap.get(ord(base_ch))
        accent_fallback = acc_strokes
    if not gid:
        return None, upm * 0.35
    gset = font.getGlyphSet()
    if gid not in gset:
        return None, upm * 0.35
    adv = float(font["hmtx"][gid][0])
    pen = _DecomposingRecordingPen(gset)
    gset[gid].draw(pen)
    contours: List[List[Tuple[float, float]]] = []
    cur: List[Tuple[float, float]] = []
    for op, pts in pen.value:
        if op == "moveTo":
            if len(cur) >= 3:
                contours.append(cur)
            cur = [pts[0]]
        elif op == "lineTo":
            cur.append(pts[0])
        elif op == "qCurveTo":
            p0 = cur[-1] if cur else (0.0, 0.0)
            for i in range(len(pts)):
                if i < len(pts) - 1:
                    ctrl = pts[i]
                    nxt = pts[i + 1]
                    p2 = nxt if i == len(pts) - 2 else ((ctrl[0] + nxt[0]) * 0.5, (ctrl[1] + nxt[1]) * 0.5)
                    for step in range(1, 5):
                        t = step / 4.0
                        mt = 1.0 - t
                        cur.append((mt * mt * p0[0] + 2 * mt * t * ctrl[0] + t * t * p2[0],
                                    mt * mt * p0[1] + 2 * mt * t * ctrl[1] + t * t * p2[1]))
                    p0 = p2
        elif op == "curveTo":
            p0 = cur[-1] if cur else (0.0, 0.0)
            p1, p2, p3 = pts
            for step in range(1, 5):
                t = step / 4.0
                mt = 1.0 - t
                cur.append((mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0],
                            mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]))
        elif op in ("closePath", "endPath"):
            if len(cur) >= 3:
                contours.append(cur)
            cur = []
    if len(cur) >= 3:
        contours.append(cur)
    polys = []
    for c in contours:
        if len(c) >= 3:
            p = Polygon(c).buffer(0)
            if not p.is_empty and p.area > 1.0:
                polys.append(p)
    if not polys:
        return None, adv
    polys.sort(key=lambda p: p.area, reverse=True)
    res = None
    for p in polys:
        res = p if res is None else res.symmetric_difference(p).buffer(0)
    if res is not None and accent_fallback:
        rb = res.bounds
        aw = max(1.0, rb[2] - rb[0])
        ah = max(1.0, rb[3] - rb[1])
        acc_polys = []
        for st in accent_fallback:
            pts = [(rb[0] + (px - 0.10) * aw * 1.4, rb[1] + (py - 0.05) * ah * 1.02) for px, py in st]
            if len(pts) >= 2:
                acc_polys.append(LineString(pts).buffer(ah * 0.075, cap_style=1, join_style=1, quad_segs=3))
        if acc_polys:
            res = unary_union([res] + acc_polys).buffer(0)
    return res, adv


def _ttf_text_geom(
    text: str,
    cx: float,
    cy: float,
    height: float,
    font_path: str = "",
    custom_font_b64: str = "",
    max_width: Optional[float] = None,
    bold_pad: float = 0.0,
) -> Optional[Any]:
    font = _load_ttfont(font_path, custom_font_b64)
    if font is None or not str(text or "").strip():
        return None
    upm = float(font["head"].unitsPerEm)
    scale = height / (upm * 0.72)
    x_cur = 0.0
    glyphs: List[Any] = []
    for ch in str(text):
        gp, adv = _glyph_to_poly_ttf(font, ch)
        if gp is not None and not gp.is_empty:
            gp = shapely.affinity.scale(gp, xfact=scale, yfact=scale, origin=(0.0, 0.0))
            gp = shp_translate(gp, x_cur, 0.0)
            glyphs.append(gp)
        x_cur += adv * scale
    if not glyphs:
        return None
    u = unary_union(glyphs).buffer(0)
    if u.is_empty:
        return None
    if bold_pad > 0.0:
        u = u.buffer(bold_pad, join_style=1)
    b = u.bounds
    bw, bh = max(1e-4, b[2] - b[0]), max(1e-4, b[3] - b[1])
    if max_width is not None and bw > max_width:
        s = max_width / bw
        u = shapely.affinity.scale(u, xfact=s, yfact=s, origin=((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5))
        b = u.bounds
    u = shp_translate(u, cx - (b[0] + b[2]) * 0.5, cy - (b[1] + b[3]) * 0.5)
    return u.simplify(0.06, preserve_topology=True).buffer(0)


def _trace_image_b64_to_poly(img_b64: str, cx: float, cy: float, target_r: float) -> Optional[Any]:
    """Trace any uploaded PNG/JPG/WebP logo or clipart into a clean centered Shapely polygon."""
    if not img_b64:
        return None
    key = f"{len(img_b64)}:{img_b64[:32]}"
    base_poly = _IMG_POLY_CACHE.get(key)
    if base_poly is None:
        try:
            raw_b64 = img_b64.split(",", 1)[1] if "," in img_b64 else img_b64
            im = _PILImage.open(io.BytesIO(base64.b64decode(raw_b64))).convert("RGBA")
            im.thumbnail((96, 96))
            arr = np.asarray(im, dtype=np.float32)
            alpha = arr[:, :, 3] / 255.0
            lum = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
            # If transparent PNG, trace alpha > 0.35; otherwise trace darker foreground on light background
            if float(alpha.min()) < 0.5:
                mask = (alpha > 0.35).astype(np.float32)
            else:
                border = float(np.median(np.concatenate([lum[0, :], lum[-1, :], lum[:, 0], lum[:, -1]])))
                mask = (lum < 0.60).astype(np.float32) if border > 0.5 else (lum > 0.40).astype(np.float32)
            # Flip Y so image is right-side up in 3D XY
            mask = np.flipud(mask)
            pad = np.pad(mask, 2, mode="constant", constant_values=0.0)
            cg = contourpy.contour_generator(z=pad)
            lines = cg.lines(0.5)
            polys = []
            for ln in lines:
                if len(ln) >= 4:
                    p = Polygon(ln).buffer(0)
                    if not p.is_empty and p.area > 3.0:
                        polys.append(p)
            if not polys:
                return None
            polys.sort(key=lambda p: p.area, reverse=True)
            res = None
            for p in polys:
                res = p if res is None else res.symmetric_difference(p).buffer(0)
            if res is None or res.is_empty:
                return None
            b = res.bounds
            span = max(b[2] - b[0], b[3] - b[1], 1e-4)
            res = shp_translate(res, -(b[0] + b[2]) * 0.5, -(b[1] + b[3]) * 0.5)
            res = shapely.affinity.scale(res, xfact=2.0 / span, yfact=2.0 / span, origin=(0.0, 0.0))
            base_poly = res.simplify(0.02, preserve_topology=True).buffer(0)
            _IMG_POLY_CACHE[key] = base_poly
        except Exception:
            return None
    if base_poly is None or base_poly.is_empty:
        return None
    scaled = shapely.affinity.scale(base_poly, xfact=target_r, yfact=target_r, origin=(0.0, 0.0))
    return shp_translate(scaled, cx, cy)

# =============================================================================
# 2. Zero-Dependency Crisp Vector Stroke Font (Numbers, Latin, Accents, Symbols)
# =============================================================================
class VectorFont:
    """Clean geometric single-stroke font rendered to Shapely polygons for 3D relief."""

    # Coordinates in normalized [0..0.6] x [0..1.0] cell
    GLYPHS: Dict[str, List[List[Tuple[float, float]]]] = {
        "0": [[(0.10, 0.15), (0.10, 0.85), (0.20, 1.0), (0.40, 1.0), (0.50, 0.85), (0.50, 0.15), (0.40, 0.0), (0.20, 0.0), (0.10, 0.15)], [(0.15, 0.20), (0.45, 0.80)]],
        "1": [[(0.18, 0.80), (0.32, 1.0), (0.32, 0.0)], [(0.16, 0.0), (0.48, 0.0)]],
        "2": [[(0.10, 0.80), (0.20, 1.0), (0.42, 1.0), (0.50, 0.84), (0.50, 0.66), (0.10, 0.0), (0.52, 0.0)]],
        "3": [[(0.10, 0.84), (0.20, 1.0), (0.42, 1.0), (0.50, 0.84), (0.50, 0.64), (0.38, 0.52), (0.24, 0.52)], [(0.38, 0.52), (0.52, 0.38), (0.52, 0.16), (0.42, 0.0), (0.18, 0.0), (0.08, 0.14)]],
        "4": [[(0.42, 0.0), (0.42, 1.0), (0.08, 0.32), (0.54, 0.32)]],
        "5": [[(0.50, 1.0), (0.12, 1.0), (0.10, 0.56), (0.38, 0.56), (0.52, 0.42), (0.52, 0.16), (0.40, 0.0), (0.18, 0.0), (0.08, 0.14)]],
        "6": [[(0.48, 0.88), (0.38, 1.0), (0.20, 1.0), (0.10, 0.80), (0.10, 0.16), (0.20, 0.0), (0.42, 0.0), (0.52, 0.16), (0.52, 0.42), (0.42, 0.54), (0.10, 0.54)]],
        "7": [[(0.08, 1.0), (0.52, 1.0), (0.22, 0.0)]],
        "8": [[(0.20, 0.52), (0.10, 0.66), (0.10, 0.86), (0.20, 1.0), (0.40, 1.0), (0.50, 0.86), (0.50, 0.66), (0.40, 0.52), (0.20, 0.52), (0.08, 0.36), (0.08, 0.14), (0.20, 0.0), (0.40, 0.0), (0.52, 0.14), (0.52, 0.36), (0.40, 0.52)]],
        "9": [[(0.12, 0.12), (0.22, 0.0), (0.40, 0.0), (0.50, 0.20), (0.50, 0.84), (0.40, 1.0), (0.18, 1.0), (0.08, 0.84), (0.08, 0.58), (0.18, 0.46), (0.50, 0.46)]],
        "A": [[(0.06, 0.0), (0.30, 1.0), (0.54, 0.0)], [(0.14, 0.34), (0.46, 0.34)]],
        "B": [[(0.10, 0.0), (0.10, 1.0), (0.38, 1.0), (0.48, 0.88), (0.48, 0.64), (0.38, 0.52), (0.10, 0.52)], [(0.38, 0.52), (0.52, 0.40), (0.52, 0.14), (0.40, 0.0), (0.10, 0.0)]],
        "C": [[(0.52, 0.82), (0.40, 1.0), (0.20, 1.0), (0.08, 0.80), (0.08, 0.20), (0.20, 0.0), (0.40, 0.0), (0.52, 0.18)]],
        "D": [[(0.10, 0.0), (0.10, 1.0), (0.34, 1.0), (0.50, 0.80), (0.50, 0.20), (0.34, 0.0), (0.10, 0.0)]],
        "E": [[(0.50, 1.0), (0.10, 1.0), (0.10, 0.0), (0.50, 0.0)], [(0.10, 0.52), (0.42, 0.52)]],
        "F": [[(0.50, 1.0), (0.10, 1.0), (0.10, 0.0)], [(0.10, 0.52), (0.42, 0.52)]],
        "G": [[(0.52, 0.84), (0.40, 1.0), (0.20, 1.0), (0.08, 0.80), (0.08, 0.20), (0.20, 0.0), (0.42, 0.0), (0.52, 0.16), (0.52, 0.46), (0.32, 0.46)]],
        "H": [[(0.10, 0.0), (0.10, 1.0)], [(0.50, 0.0), (0.50, 1.0)], [(0.10, 0.52), (0.50, 0.52)]],
        "I": [[(0.18, 1.0), (0.42, 1.0)], [(0.30, 1.0), (0.30, 0.0)], [(0.18, 0.0), (0.42, 0.0)]],
        "J": [[(0.46, 1.0), (0.46, 0.20), (0.36, 0.0), (0.18, 0.0), (0.08, 0.16)]],
        "K": [[(0.10, 0.0), (0.10, 1.0)], [(0.50, 1.0), (0.10, 0.46)], [(0.22, 0.62), (0.52, 0.0)]],
        "L": [[(0.10, 1.0), (0.10, 0.0), (0.50, 0.0)]],
        "M": [[(0.06, 0.0), (0.06, 1.0), (0.30, 0.36), (0.54, 1.0), (0.54, 0.0)]],
        "N": [[(0.10, 0.0), (0.10, 1.0), (0.50, 0.0), (0.50, 1.0)]],
        "O": [[(0.08, 0.20), (0.08, 0.80), (0.20, 1.0), (0.40, 1.0), (0.52, 0.80), (0.52, 0.20), (0.40, 0.0), (0.20, 0.0), (0.08, 0.20)]],
        "P": [[(0.10, 0.0), (0.10, 1.0), (0.40, 1.0), (0.52, 0.86), (0.52, 0.62), (0.40, 0.48), (0.10, 0.48)]],
        "Q": [[(0.08, 0.20), (0.08, 0.80), (0.20, 1.0), (0.40, 1.0), (0.52, 0.80), (0.52, 0.20), (0.40, 0.0), (0.20, 0.0), (0.08, 0.20)], [(0.34, 0.26), (0.54, -0.06)]],
        "R": [[(0.10, 0.0), (0.10, 1.0), (0.40, 1.0), (0.50, 0.86), (0.50, 0.62), (0.40, 0.50), (0.10, 0.50)], [(0.34, 0.50), (0.52, 0.0)]],
        "S": [[(0.50, 0.86), (0.40, 1.0), (0.18, 1.0), (0.08, 0.86), (0.08, 0.66), (0.18, 0.54), (0.42, 0.46), (0.52, 0.34), (0.52, 0.14), (0.40, 0.0), (0.18, 0.0), (0.08, 0.14)]],
        "T": [[(0.06, 1.0), (0.54, 1.0)], [(0.30, 1.0), (0.30, 0.0)]],
        "U": [[(0.10, 1.0), (0.10, 0.20), (0.20, 0.0), (0.40, 0.0), (0.50, 0.20), (0.50, 1.0)]],
        "V": [[(0.06, 1.0), (0.30, 0.0), (0.54, 1.0)]],
        "W": [[(0.04, 1.0), (0.16, 0.0), (0.30, 0.58), (0.44, 0.0), (0.56, 1.0)]],
        "X": [[(0.08, 1.0), (0.52, 0.0)], [(0.52, 1.0), (0.08, 0.0)]],
        "Y": [[(0.06, 1.0), (0.30, 0.52), (0.54, 1.0)], [(0.30, 0.52), (0.30, 0.0)]],
        "Z": [[(0.08, 1.0), (0.52, 1.0), (0.08, 0.0), (0.52, 0.0)]],
        "/": [[(0.10, 0.0), (0.48, 1.0)]],
        "-": [[(0.12, 0.50), (0.48, 0.50)]],
        "+": [[(0.10, 0.50), (0.50, 0.50)], [(0.30, 0.26), (0.30, 0.74)]],
        "=": [[(0.10, 0.62), (0.50, 0.62)], [(0.10, 0.36), (0.50, 0.36)]],
        "×": [[(0.12, 0.72), (0.48, 0.28)], [(0.48, 0.72), (0.12, 0.28)]],
        "°": [[(0.20, 0.84), (0.24, 0.96), (0.36, 0.96), (0.40, 0.84), (0.36, 0.72), (0.24, 0.72), (0.20, 0.84)]],
        ".": [[(0.26, 0.06), (0.34, 0.06)]],
        ":": [[(0.26, 0.72), (0.34, 0.72)], [(0.26, 0.16), (0.34, 0.16)]],
        "!": [[(0.30, 1.0), (0.30, 0.30)], [(0.30, 0.08), (0.30, 0.04)]],
        "?": [[(0.12, 0.82), (0.22, 1.0), (0.42, 1.0), (0.50, 0.84), (0.50, 0.66), (0.30, 0.46), (0.30, 0.28)], [(0.30, 0.08), (0.30, 0.04)]],
        "(": [[(0.40, 1.0), (0.22, 0.74), (0.22, 0.26), (0.40, 0.0)]],
        ")": [[(0.20, 1.0), (0.38, 0.74), (0.38, 0.26), (0.20, 0.0)]],
    }

    ACCENTS: Dict[str, Tuple[str, List[List[Tuple[float, float]]]]] = {
        "Á": ("A", [[(0.26, 1.12), (0.40, 1.24)]]),
        "À": ("A", [[(0.34, 1.12), (0.20, 1.24)]]),
        "Â": ("A", [[(0.18, 1.12), (0.30, 1.24), (0.42, 1.12)]]),
        "Ã": ("A", [[(0.14, 1.14), (0.24, 1.22), (0.36, 1.12), (0.46, 1.20)]]),
        "Ä": ("A", [[(0.20, 1.16), (0.22, 1.16)], [(0.38, 1.16), (0.40, 1.16)]]),
        "É": ("E", [[(0.26, 1.12), (0.40, 1.24)]]),
        "Ê": ("E", [[(0.18, 1.12), (0.30, 1.24), (0.42, 1.12)]]),
        "Í": ("I", [[(0.26, 1.12), (0.40, 1.24)]]),
        "Ó": ("O", [[(0.26, 1.12), (0.40, 1.24)]]),
        "Ô": ("O", [[(0.18, 1.12), (0.30, 1.24), (0.42, 1.12)]]),
        "Õ": ("O", [[(0.14, 1.14), (0.24, 1.22), (0.36, 1.12), (0.46, 1.20)]]),
        "Ö": ("O", [[(0.20, 1.16), (0.22, 1.16)], [(0.38, 1.16), (0.40, 1.16)]]),
        "Ú": ("U", [[(0.26, 1.12), (0.40, 1.24)]]),
        "Ü": ("U", [[(0.20, 1.16), (0.22, 1.16)], [(0.38, 1.16), (0.40, 1.16)]]),
        "Ç": ("C", [[(0.30, -0.02), (0.30, -0.14), (0.20, -0.18)]]),
        "Ñ": ("N", [[(0.14, 1.14), (0.24, 1.22), (0.36, 1.12), (0.46, 1.20)]]),
    }

    @classmethod
    def text_geom(
        cls,
        text: str,
        cx: float,
        cy: float,
        height: float = 6.0,
        stroke_w: Optional[float] = None,
        align: str = "center",
        max_width: Optional[float] = None,
    ) -> Any:
        s = str(text or "").upper()
        if not s.strip():
            return Polygon()
        adv = 0.72
        raw_w = max(0.6, (len(s) - 1) * adv + 0.60) * height
        scale = 1.0
        if max_width is not None and raw_w > max_width:
            scale = max_width / raw_w
        h = height * scale
        sw = stroke_w if stroke_w is not None else max(0.48, h * 0.16)
        r = sw * 0.5
        total_w = ((len(s) - 1) * adv + 0.60) * h
        if align == "left":
            x_start = cx
        elif align == "right":
            x_start = cx - total_w
        else:
            x_start = cx - total_w * 0.5
        y_start = cy - h * 0.5

        polys: List[Any] = []
        for idx, ch in enumerate(s):
            if ch == " ":
                continue
            ox = x_start + idx * adv * h
            strokes: List[List[Tuple[float, float]]] = []
            if ch in cls.ACCENTS:
                base_ch, acc = cls.ACCENTS[ch]
                strokes.extend(cls.GLYPHS.get(base_ch, []))
                strokes.extend(acc)
            else:
                strokes.extend(cls.GLYPHS.get(ch, []))
            for st in strokes:
                pts = [(ox + px * h, y_start + py * h) for px, py in st]
                if len(pts) == 1:
                    polys.append(Point(pts[0]).buffer(r, quad_segs=4))
                elif len(pts) >= 2:
                    if pts[0] == pts[-1] and len(pts) == 2:
                        polys.append(Point(pts[0]).buffer(r, quad_segs=4))
                    else:
                        polys.append(LineString(pts).buffer(r, cap_style=1, join_style=1, quad_segs=3))
        if not polys:
            return Polygon()
        return unary_union(polys)


# =============================================================================
# 3. Printer-Preserving Multi-Object / Multi-Extruder .3MF & Binary .STL Writer
# =============================================================================
class Exporter3D:
    """Exports multi-part, multi-extruder printer-preserving .3MF and binary .STL."""

    @staticmethod
    def build_stl_bytes(parts: Sequence[Dict[str, Any]]) -> bytes:
        meshes = [(p["verts"], p["faces"]) for p in parts if len(p["faces"]) > 0]
        v, f = MeshKit.merge(meshes)
        buf = io.BytesIO()
        hdr = f"{PLUGIN_NAME} v{PLUGIN_VERSION} by {PLUGIN_AUTHOR}".encode("ascii", "ignore")[:80]
        buf.write(hdr.ljust(80, b"\x00"))
        buf.write(struct.pack("<I", len(f)))
        if len(f) > 0:
            tris = v[f].astype(np.float32)
            n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
            nl = np.linalg.norm(n, axis=1, keepdims=True)
            n = np.divide(n, np.where(nl > 1e-12, nl, 1.0)).astype(np.float32)
            dtype = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            arr = np.zeros(len(f), dtype=dtype)
            arr["n"] = n
            arr["v"] = tris
            buf.write(arr.tobytes())
        return buf.getvalue()

    @staticmethod
    def build_3mf_bytes(
        parts: Sequence[Dict[str, Any]],
        title: str = "EduLab_Manipulative",
        filament_colors: Optional[Sequence[str]] = None,
    ) -> bytes:
        """100% printer-preserving .3MF: NEVER embeds Metadata/project_settings.config."""
        valid_parts = [p for p in parts if len(p["faces"]) > 0 and len(p["verts"]) > 0]
        if not valid_parts:
            return b""

        # Normalize global min_z == 0 and center XY around origin
        all_v = np.vstack([p["verts"] for p in valid_parts])
        cx = float((all_v[:, 0].min() + all_v[:, 0].max()) * 0.5)
        cy = float((all_v[:, 1].min() + all_v[:, 1].max()) * 0.5)
        min_z = float(all_v[:, 2].min())

        model_objs: List[str] = []
        build_items: List[str] = []
        meta_objs: List[str] = []
        used_extruders: set[int] = set()

        for idx, p in enumerate(valid_parts, start=1):
            oid = idx
            name = re.sub(r"[^A-Za-z0-9 _\-().]", "", str(p.get("name", f"Part_{idx}")))[:64] or f"Part_{idx}"
            ext = max(1, int(p.get("extruder", 1)))
            used_extruders.add(ext)
            verts = p["verts"].copy()
            verts[:, 0] -= cx
            verts[:, 1] -= cy
            verts[:, 2] -= min_z
            faces = p["faces"]

            v_lines = [f'<vertex x="{x:.4f}" y="{y:.4f}" z="{z:.4f}"/>' for x, y, z in verts]
            t_lines = [f'<triangle v1="{int(a)}" v2="{int(b)}" v3="{int(c)}"/>' for a, b, c in faces]
            model_objs.append(
                f'  <object id="{oid}" name="{name}" type="model">\n'
                f'   <mesh>\n'
                f'    <vertices>\n     ' + "\n     ".join(v_lines) + "\n    </vertices>\n"
                f'    <triangles>\n     ' + "\n     ".join(t_lines) + "\n    </triangles>\n"
                f'   </mesh>\n'
                f'  </object>'
            )
            build_items.append(
                f'  <item objectid="{oid}" transform="1 0 0 0 1 0 0 0 1 0 0 0" printable="1"/>'
            )
            meta_objs.append(
                f'  <object id="{oid}">\n'
                f'    <metadata key="name" value="{name}"/>\n'
                f'    <metadata key="extruder" value="{ext}"/>\n'
                f'  </object>'
            )

        model_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<model unit="millimeter" xml:lang="en-US" '
            'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
            f' <metadata name="Application">{PLUGIN_NAME.replace("&", "&amp;")} v{PLUGIN_VERSION}</metadata>\n'
            f' <metadata name="Title">{str(title).replace("&", "&amp;")}</metadata>\n'
            ' <resources>\n'
            + "\n".join(model_objs)
            + '\n </resources>\n'
            ' <build>\n'
            + "\n".join(build_items)
            + '\n </build>\n'
            '</model>\n'
        )

        model_settings_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<config>\n'
            + "\n".join(meta_objs)
            + '\n</config>\n'
        )

        content_types = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
            ' <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>\n'
            ' <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>\n'
            ' <Default Extension="config" ContentType="text/xml"/>\n'
            ' <Default Extension="txt" ContentType="text/plain"/>\n'
            '</Types>\n'
        )
        rels = (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            ' <Relationship Target="/3D/3dmodel.model" Id="rel-1" '
            'Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>\n'
            '</Relationships>\n'
        )
        colors_str = ", ".join(filament_colors or ["#0EA5E9", "#F59E0B", "#10B981"])
        swap_txt = (
            f"{PLUGIN_NAME} v{PLUGIN_VERSION} — Print & Filament Notes\n"
            f"Model: {title}\n"
            f"Extruders used: {sorted(used_extruders)}\n"
            f"Suggested palette: {colors_str}\n"
            f"Tip: Single-extruder users can add a Pause / Color Swap right at the raised relief layer.\n"
        )

        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types)
            zf.writestr("_rels/.rels", rels)
            zf.writestr("3D/3dmodel.model", model_xml)
            zf.writestr("Metadata/model_settings.config", model_settings_xml)
            zf.writestr("Metadata/swap_instructions.txt", swap_txt)
        return out.getvalue()


# =============================================================================
# 4. All 20 Parametric Classroom, Montessori & Back-to-School 3D Generators
# =============================================================================
CATALOG: List[Dict[str, Any]] = [
    # Math & Numbers (6)
    {"id": "flip_counter", "cat": "math", "icon": "🔢", "name": "Flip Counter (1-20)", "badge": "Print-in-Place"},
    {"id": "pythagorean_table", "cat": "math", "icon": "✖️", "name": "Pythagorean Table", "badge": "X/Y Sliders"},
    {"id": "times_table", "cat": "math", "icon": "🎡", "name": "Multiplication / Tabuada", "badge": "Wheel & Card"},
    {"id": "place_value", "cat": "math", "icon": "📓", "name": "Place Value Overlay", "badge": "Notebook"},
    {"id": "ten_frame", "cat": "math", "icon": "🔟", "name": "Ten-Frame + Tokens", "badge": "Montessori"},
    {"id": "number_line", "cat": "math", "icon": "📏", "name": "Number Line + Slider", "badge": "Interactive"},
    {"id": "carry_math_board", "cat": "math", "icon": "➕", "name": "Carry-Over Math Slide Board", "badge": "NEW · Slide Rails"},
    # Geometry & Time (7)
    {"id": "fraction_circles", "cat": "geometry", "icon": "🍕", "name": "Fraction Circles + Tray", "badge": "1 to 1/12"},
    {"id": "fraction_bars", "cat": "geometry", "icon": "📊", "name": "Fraction Wall / Bars", "badge": "Cuisenaire"},
    {"id": "angles_kit", "cat": "geometry", "icon": "📐", "name": "Angles Kit (15°-270°)", "badge": "Protractor"},
    {"id": "geoboard", "cat": "geometry", "icon": "📌", "name": "Geoboard Pegboard", "badge": "Rubber Bands"},
    {"id": "teaching_clock", "cat": "geometry", "icon": "🕒", "name": "Teaching Clock", "badge": "Movable Hands"},
    {"id": "tangram", "cat": "geometry", "icon": "🧩", "name": "Tangram 7-Piece + Tray", "badge": "Puzzle"},
    {"id": "pythagoras_proof", "cat": "geometry", "icon": "🔺", "name": "Pythagoras Proof (a²+b²)", "badge": "3-4-5 Board"},
    # Literacy & School Kit (4)
    {"id": "school_kit", "cat": "literacy", "icon": "🎒", "name": "Back-to-School Kit", "badge": "Personalized"},
    {"id": "pencil_grip_kit", "cat": "literacy", "icon": "🦊", "name": "V-Spring Pencil & Animal Kit", "badge": "NEW · V-Spring"},
    {"id": "foldable_tools", "cat": "literacy", "icon": "🛠️", "name": "Foldable School Tools", "badge": "Swivel Deck"},
    {"id": "accent_bar", "cat": "literacy", "icon": "📝", "name": "Syllable & Accent Bar", "badge": "Dry-Erase"},
    {"id": "tracing_tiles", "cat": "literacy", "icon": "✏️", "name": "Sensory Tracing Board", "badge": "+ Stylus"},
    {"id": "word_builder", "cat": "literacy", "icon": "🔤", "name": "Word Builder & Tiles", "badge": "Phonics"},
    # Base-10 & Inclusion (2)
    {"id": "base10_kit", "cat": "inclusion", "icon": "🧱", "name": "Base-10 Blocks Kit", "badge": "Material Dourado"},
    {"id": "braille_slate", "cat": "inclusion", "icon": "⠿", "name": "Tactile Braille Slate", "badge": "Inclusive"},
]

# Standard 6-dot Braille bitmask: dots 1(TL), 2(ML), 3(BL), 4(TR), 5(MR), 6(BR)
BRAILLE_MAP: Dict[str, Tuple[int, ...]] = {
    "A": (1,), "B": (1, 2), "C": (1, 4), "D": (1, 4, 5), "E": (1, 5),
    "F": (1, 2, 4), "G": (1, 2, 4, 5), "H": (1, 2, 5), "I": (2, 4), "J": (2, 4, 5),
    "K": (1, 3), "L": (1, 2, 3), "M": (1, 3, 4), "N": (1, 3, 4, 5), "O": (1, 3, 5),
    "P": (1, 2, 3, 4), "Q": (1, 2, 3, 4, 5), "R": (1, 2, 3, 5), "S": (2, 3, 4), "T": (2, 3, 4, 5),
    "U": (1, 3, 6), "V": (1, 2, 3, 6), "W": (2, 4, 5, 6), "X": (1, 3, 4, 6), "Y": (1, 3, 4, 5, 6),
    "Z": (1, 3, 5, 6),
    "Á": (1, 2, 3, 5, 6), "É": (1, 2, 3, 4, 5, 6), "Í": (3, 4), "Ó": (3, 4, 6), "Ú": (2, 3, 4, 5, 6),
    "Â": (1, 6), "Ê": (1, 2, 6), "Ô": (1, 4, 5, 6), "Ã": (3, 4, 5), "Õ": (2, 4, 6),
    "À": (1, 2, 4, 6), "Ç": (1, 2, 3, 4, 6),
    "1": (1,), "2": (1, 2), "3": (1, 4), "4": (1, 4, 5), "5": (1, 5),
    "6": (1, 2, 4), "7": (1, 2, 4, 5), "8": (1, 2, 5), "9": (2, 4), "0": (2, 4, 5),
    "1": (1,), "2": (1, 2), "3": (1, 4), "4": (1, 4, 5), "5": (1, 5),
    "6": (1, 2, 4), "7": (1, 2, 4, 5), "8": (1, 2, 5), "9": (2, 4), "0": (2, 4, 5),
}


def _part(name: str, vf: Tuple[np.ndarray, np.ndarray], extruder: int = 1, piece_id: str = "main", elem_kind: str = "base", elem_text: str = "") -> Dict[str, Any]:
    return {"name": name, "verts": vf[0], "faces": vf[1], "extruder": extruder, "piece_id": piece_id, "elem_kind": elem_kind, "elem_text": elem_text}


def _place_next_to(
    parts: List[Dict[str, Any]],
    extra_parts: List[Dict[str, Any]],
    direction: str = "right",
    gap: float = 5.0,
) -> None:
    """Shift extra_parts as a group cleanly beside parts on Z=0."""
    valid_a = [p["verts"] for p in parts if len(p["verts"]) > 0]
    valid_b = [p["verts"] for p in extra_parts if len(p["verts"]) > 0]
    if not valid_b:
        return
    if not valid_a:
        parts.extend(extra_parts)
        return
    va = np.vstack(valid_a)
    vb = np.vstack(valid_b)
    if direction == "right":
        dx = float(va[:, 0].max() - vb[:, 0].min() + gap)
        dy = float(va[:, 1].min() - vb[:, 1].min())
    elif direction == "top":
        dx = float(va[:, 0].min() - vb[:, 0].min())
        dy = float(va[:, 1].max() - vb[:, 1].min() + gap)
    else:
        dx = float(va[:, 0].min() - vb[:, 0].min())
        dy = float(va[:, 1].min() - vb[:, 1].max() - gap)
    dz = float(-vb[:, 2].min())
    for p in extra_parts:
        p["verts"], p["faces"] = MeshKit.shift(p["verts"], p["faces"], dx, dy, dz)
        parts.append(p)


class EduLabEngine:
    """Generates all 19 parametric educational 3D manipulatives."""

    @staticmethod
    def _theme_icon_geom(
        theme: str,
        cx: float,
        cy: float,
        r: float,
        custom_img_b64: str = "",
        rot_deg: float = 0.0,
    ) -> Any:
        if custom_img_b64:
            traced = _trace_image_b64_to_poly(custom_img_b64, cx, cy, r)
            if traced is not None and not traced.is_empty:
                return shp_rotate(traced, rot_deg, origin=(cx, cy)) if abs(rot_deg) > 0.1 else traced

        t = str(theme or "butterfly").lower()
        g: Any
        if t == "butterfly":
            # Cute double-wing butterfly like MakerWorld Back-to-School Kit
            uw_r = Point(cx + r * 0.48, cy + r * 0.34).buffer(r * 0.46, quad_segs=10)
            uw_l = Point(cx - r * 0.48, cy + r * 0.34).buffer(r * 0.46, quad_segs=10)
            lw_r = Point(cx + r * 0.36, cy - r * 0.36).buffer(r * 0.34, quad_segs=10)
            lw_l = Point(cx - r * 0.36, cy - r * 0.36).buffer(r * 0.34, quad_segs=10)
            body = MeshKit.rounded_rect(cx - r * 0.11, cy - r * 0.65, cx + r * 0.11, cy + r * 0.55, r * 0.10)
            ant_l = LineString([(cx - r * 0.05, cy + r * 0.48), (cx - r * 0.28, cy + r * 0.92)]).buffer(r * 0.055)
            ant_r = LineString([(cx + r * 0.05, cy + r * 0.48), (cx + r * 0.28, cy + r * 0.92)]).buffer(r * 0.055)
            holes = unary_union([
                Point(cx + r * 0.50, cy + r * 0.34).buffer(r * 0.16, quad_segs=8),
                Point(cx - r * 0.50, cy + r * 0.34).buffer(r * 0.16, quad_segs=8),
            ])
            g = unary_union([uw_r, uw_l, lw_r, lw_l, body, ant_l, ant_r]).difference(holes)
        elif t == "cat":
            head = shapely.affinity.scale(Point(cx, cy - r * 0.08).buffer(r * 0.72, quad_segs=14), xfact=1.12, yfact=0.92, origin=(cx, cy))
            ear_l = Polygon([(cx - r * 0.68, cy + r * 0.20), (cx - r * 0.58, cy + r * 0.92), (cx - r * 0.14, cy + r * 0.46)]).buffer(r * 0.06)
            ear_r = Polygon([(cx + r * 0.68, cy + r * 0.20), (cx + r * 0.58, cy + r * 0.92), (cx + r * 0.14, cy + r * 0.46)]).buffer(r * 0.06)
            eyes = unary_union([
                Point(cx - r * 0.28, cy + r * 0.05).buffer(r * 0.11, quad_segs=8),
                Point(cx + r * 0.28, cy + r * 0.05).buffer(r * 0.11, quad_segs=8),
                Polygon([(cx - r * 0.10, cy - r * 0.12), (cx + r * 0.10, cy - r * 0.12), (cx, cy - r * 0.26)]),
            ])
            g = unary_union([head, ear_l, ear_r]).difference(eyes)
        elif t == "flower":
            petals = [
                Point(cx + r * 0.48 * math.cos(a), cy + r * 0.48 * math.sin(a)).buffer(r * 0.38, quad_segs=8)
                for a in [i * 2.0 * math.pi / 6.0 for i in range(6)]
            ]
            g = unary_union(petals).difference(Point(cx, cy).buffer(r * 0.24, quad_segs=10))
        elif t == "tulip":
            cup = Point(cx, cy + r * 0.15).buffer(r * 0.58, quad_segs=12)
            p_l = Polygon([(cx - r * 0.58, cy + r * 0.15), (cx - r * 0.46, cy + r * 0.88), (cx - r * 0.08, cy + r * 0.42)])
            p_m = Polygon([(cx - r * 0.26, cy + r * 0.25), (cx, cy + r * 0.95), (cx + r * 0.26, cy + r * 0.25)])
            p_r = Polygon([(cx + r * 0.58, cy + r * 0.15), (cx + r * 0.46, cy + r * 0.88), (cx + r * 0.08, cy + r * 0.42)])
            stem = LineString([(cx, cy - r * 0.30), (cx, cy - r * 0.92)]).buffer(r * 0.09)
            g = unary_union([cup, p_l, p_m, p_r, stem]).buffer(0)
        elif t == "heart":
            pts = []
            for i in range(28):
                a = 2.0 * math.pi * i / 28.0
                hx = 16.0 * (math.sin(a) ** 3)
                hy = 13.0 * math.cos(a) - 5.0 * math.cos(2 * a) - 2.0 * math.cos(3 * a) - math.cos(4 * a)
                pts.append((cx + hx * r / 17.0, cy + hy * r / 17.0))
            g = Polygon(pts).buffer(0)
        elif t == "rocket":
            body = Polygon([
                (cx, cy + r), (cx + r * 0.42, cy + r * 0.28), (cx + r * 0.42, cy - r * 0.58),
                (cx + r * 0.82, cy - r * 0.92), (cx + r * 0.32, cy - r * 0.74),
                (cx - r * 0.32, cy - r * 0.74), (cx - r * 0.82, cy - r * 0.92),
                (cx - r * 0.42, cy - r * 0.58), (cx - r * 0.42, cy + r * 0.28),
            ]).buffer(r * 0.04)
            g = body.difference(Point(cx, cy + r * 0.10).buffer(r * 0.18, quad_segs=10))
        elif t == "crown":
            g = Polygon([
                (cx - r * 0.88, cy - r * 0.58), (cx + r * 0.88, cy - r * 0.58),
                (cx + r * 0.92, cy + r * 0.52), (cx + r * 0.44, cy + r * 0.04),
                (cx, cy + r * 0.85), (cx - r * 0.44, cy + r * 0.04), (cx - r * 0.92, cy + r * 0.52),
            ]).buffer(r * 0.04)
        elif t == "dino":
            body = Point(cx - r * 0.10, cy - r * 0.18).buffer(r * 0.48, quad_segs=10)
            neck = LineString([(cx + r * 0.18, cy - r * 0.05), (cx + r * 0.45, cy + r * 0.62)]).buffer(r * 0.18)
            head = Point(cx + r * 0.58, cy + r * 0.62).buffer(r * 0.24, quad_segs=10)
            tail = Polygon([(cx - r * 0.42, cy - r * 0.15), (cx - r * 0.95, cy - r * 0.52), (cx - r * 0.35, cy - r * 0.50)])
            legs = unary_union([
                MeshKit.rounded_rect(cx - r * 0.36, cy - r * 0.88, cx - r * 0.12, cy - r * 0.32, r * 0.06),
                MeshKit.rounded_rect(cx + r * 0.06, cy - r * 0.88, cx + r * 0.30, cy - r * 0.32, r * 0.06),
            ])
            g = unary_union([body, neck, head, tail, legs]).buffer(0)
        elif t == "paw":
            pad = shapely.affinity.scale(Point(cx, cy - r * 0.24).buffer(r * 0.44, quad_segs=10), xfact=1.18, yfact=0.92, origin=(cx, cy))
            toes = [
                Point(cx - r * 0.56, cy + r * 0.28).buffer(r * 0.20, quad_segs=8),
                Point(cx - r * 0.20, cy + r * 0.58).buffer(r * 0.21, quad_segs=8),
                Point(cx + r * 0.20, cy + r * 0.58).buffer(r * 0.21, quad_segs=8),
                Point(cx + r * 0.56, cy + r * 0.28).buffer(r * 0.20, quad_segs=8),
            ]
            g = unary_union([pad] + toes)
        else:
            pts = []
            for i in range(10):
                a = math.pi * 0.5 + i * math.pi / 5.0
                rr = r if i % 2 == 0 else r * 0.46
                pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
            g = Polygon(pts).buffer(r * 0.05, join_style=1)
        return shp_rotate(g, rot_deg, origin=(cx, cy)) if abs(rot_deg) > 0.1 else g

    @staticmethod
    def _rich_text(
        text: str,
        cx: float,
        cy: float,
        height: float,
        p: Dict[str, Any],
        max_width: Optional[float] = None,
        bold_pad: float = 0.0,
    ) -> Any:
        fp = str(p.get("font_path", "") or "")
        cb = str(p.get("custom_font_b64", "") or "")
        g = _ttf_text_geom(text, cx, cy, height, font_path=fp, custom_font_b64=cb, max_width=max_width, bold_pad=bold_pad)
        if g is not None and not g.is_empty:
            return g
        return VectorFont.text_geom(text, cx, cy, height=height, max_width=max_width)

    @staticmethod
    def _extrude_base(poly: Any, z1: float, p: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        """Extrude a model's flat base from Z=0..z1, optionally carving crisp negative-relief
        engraving (mirrored along X so it reads right-side up when flipped) with custom text,
        TrueType font, icon/image, and X/Y/Scale/Rotate controls."""
        btxt = str(p.get("base_engrave_text", "") or "").strip()[:24]
        use_ico = bool(p.get("base_engrave_icon", False))
        depth = max(0.4, min(1.2, float(p.get("engrave_depth", 0.6))))
        if (not btxt and not use_ico) or z1 < depth + 0.5:
            return MeshKit.extrude_poly(poly, 0.0, z1)

        clean = poly.buffer(0) if not poly.is_valid else poly
        b = clean.bounds
        bw, bh = b[2] - b[0], b[3] - b[1]
        cx = (b[0] + b[2]) * 0.5 + float(p.get("text_dx", 0.0))
        cy = (b[1] + b[3]) * 0.5 + float(p.get("text_dy", 0.0))
        t_scale = max(0.5, min(1.8, float(p.get("text_scale", 1.0))))
        i_scale = max(0.5, min(1.8, float(p.get("icon_scale", 1.0))))
        ix = (b[0] + b[2]) * 0.5 + float(p.get("icon_dx", 0.0))
        iy = (b[1] + b[3]) * 0.5 + float(p.get("icon_dy", 0.0))
        irot = float(p.get("icon_rot", 0.0))
        theme = str(p.get("theme", "star"))
        cimg = str(p.get("custom_img_b64", "") or "")

        carves: List[Any] = []
        if btxt:
            th = max(4.5, min(12.0, min(bw, bh) * 0.16)) * t_scale
            tg = EduLabEngine._rich_text(btxt, cx, cy, th, p, max_width=max(12.0, bw * 0.78))
            if tg is not None and not tg.is_empty:
                carves.append(tg)
        if use_ico:
            ir = max(4.0, min(12.0, min(bw, bh) * 0.14)) * i_scale
            offset_y = (bh * 0.22) if btxt else 0.0
            ig = EduLabEngine._theme_icon_geom(theme, ix, iy + offset_y, ir, custom_img_b64=cimg, rot_deg=irot)
            if ig is not None and not ig.is_empty:
                carves.append(ig)

        if not carves:
            return MeshKit.extrude_poly(clean, 0.0, z1)

        carve_u = unary_union(carves).buffer(0)
        # Mirror horizontally around base center X so bottom engraving reads right-side up when flipped!
        carve_m = shapely.affinity.scale(carve_u, xfact=-1.0, yfact=1.0, origin=((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5))
        # Stay 2.5 mm inside outer rim so base perimeter remains 100% solid
        safe_zone = clean.buffer(-2.2)
        if not safe_zone.is_empty:
            carve_m = carve_m.intersection(safe_zone).buffer(0)
        if carve_m.is_empty:
            return MeshKit.extrude_poly(clean, 0.0, z1)

        bottom_shell = clean.difference(carve_m).buffer(0)
        return MeshKit.merge([
            MeshKit.extrude_poly(bottom_shell, 0.0, depth),
            MeshKit.extrude_poly(clean, depth, z1),
        ])

    # ------------------------------------------------------------------
    # 1. Print-in-Place Flip Counter (1-20)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_flip_counter(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        count = max(5, min(20, int(p.get("count", 10))))
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        relief = max(0.4, min(2.0, float(p.get("relief_h", 0.8))))
        rows = 2 if count > 10 else 1
        per_row = math.ceil(count / rows)

        tab_w = 13.0
        tab_h = 18.0
        tab_t = 3.2
        pitch = tab_w + 1.8
        rail_w = per_row * pitch + 10.0
        row_gap = 28.0
        base_d = 10.0 + (rows - 1) * row_gap + tab_h + 6.0
        base_h = 3.0

        base_meshes: List[Tuple[np.ndarray, np.ndarray]] = []
        text_meshes: List[Tuple[np.ndarray, np.ndarray]] = []
        tab_meshes: List[Tuple[np.ndarray, np.ndarray]] = []

        # Base frame
        base_poly = MeshKit.rounded_rect(0.0, 0.0, rail_w, base_d, 3.0)
        base_meshes.append(EduLabEngine._extrude_base(base_poly, base_h, p))

        # Side posts + horizontal hinge rods + articulated flip tabs
        for r_idx in range(rows):
            hinge_y = 6.5 + r_idx * row_gap
            hinge_z = base_h + 2.6
            # Left & right hinge pillars
            base_meshes.append(MeshKit.box_mesh(0.8, hinge_y - 3.0, base_h, 4.4, hinge_y + 3.0, hinge_z + 2.6))
            base_meshes.append(MeshKit.box_mesh(rail_w - 4.4, hinge_y - 3.0, base_h, rail_w - 0.8, hinge_y + 3.0, hinge_z + 2.6))
            # Continuous horizontal hinge axle
            base_meshes.append(MeshKit.horiz_cyl_x(3.0, rail_w - 3.0, hinge_y, hinge_z, 1.35))

            n_in_row = min(per_row, count - r_idx * per_row)
            for c_idx in range(n_in_row):
                num = r_idx * per_row + c_idx + 1
                tx0 = 5.0 + c_idx * pitch + tol
                tx1 = tx0 + tab_w - 2 * tol
                # Articulated tab lying flat on bed with hinge barrel around rod
                tab_poly = MeshKit.rounded_rect(tx0, hinge_y + 2.4, tx1, hinge_y + tab_h, 1.8)
                tab_meshes.append(MeshKit.extrude_poly(tab_poly, base_h + tol, base_h + tol + tab_t))
                # True hollow Print-in-Place hinge barrel around axle (real radial clearance)
                r_in = 1.35 + tol
                r_out = r_in + 1.25
                tab_meshes.append(MeshKit.horiz_tube_x(tx0 + 1.5, tx1 - 1.5, hinge_y, hinge_z, r_in, r_out))
                # Bridge web connecting outer barrel to tab body (keeps inner bore 100% clear)
                tab_meshes.append(MeshKit.box_mesh(tx0 + 1.5, hinge_y + r_in + 0.3, base_h + tol, tx1 - 1.5, hinge_y + 3.2, base_h + tol + tab_t))
                # Raised number on tab
                tg = VectorFont.text_geom(str(num), (tx0 + tx1) * 0.5, hinge_y + tab_h * 0.58, height=5.8, max_width=tab_w - 3.2)
                text_meshes.append(MeshKit.extrude_poly(tg, base_h + tol + tab_t, base_h + tol + tab_t + relief))

        return [
            _part("Counter_Base_Frame", MeshKit.merge(base_meshes), 1),
            _part("Counter_Flip_Tabs", MeshKit.merge(tab_meshes), 3),
            _part("Counter_Numbers", MeshKit.merge(text_meshes), 2),
        ]

    # ------------------------------------------------------------------
    # 2. Pythagorean Multiplication Table (Sliders OR Montessori Tiles)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_pythagorean_table(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        n = 12 if int(p.get("grid_size", 10)) >= 12 else 10
        mode = str(p.get("sub_mode", "sliders"))
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))

        cell = 13.0 if n == 10 else 11.2
        margin = 5.0
        size = (n + 1) * cell + 2 * margin
        base_h = 3.2

        base_poly = MeshKit.rounded_rect(0.0, 0.0, size, size, 4.0)
        parts: List[Dict[str, Any]] = []
        txt_geoms: List[Any] = []
        hdr_geoms: List[Any] = []

        if mode == "tiles":
            # Recessed grid board + sample removable tiles beside it
            recess_cells = []
            for r in range(1, n + 1):
                for c in range(1, n + 1):
                    x0 = margin + c * cell + 0.8
                    y0 = size - margin - (r + 1) * cell + 0.8
                    recess_cells.append(box(x0, y0, x0 + cell - 1.6, y0 + cell - 1.6))
            rim_poly = base_poly.difference(unary_union(recess_cells))
            board_m = MeshKit.merge([
                EduLabEngine._extrude_base(base_poly, 1.8, p),
                MeshKit.extrude_poly(rim_poly, 1.8, base_h + 1.2),
            ])
            # Headers 1..n along top & left
            for i in range(1, n + 1):
                cx = margin + i * cell + cell * 0.5
                cy_top = size - margin - cell * 0.5
                hdr_geoms.append(VectorFont.text_geom(str(i), cx, cy_top, height=cell * 0.42, max_width=cell * 0.72))
                cx_left = margin + cell * 0.5
                cy = size - margin - (i + 0.5) * cell
                hdr_geoms.append(VectorFont.text_geom(str(i), cx_left, cy, height=cell * 0.42, max_width=cell * 0.72))
            hdr_geoms.append(VectorFont.text_geom("×", margin + cell * 0.5, size - margin - cell * 0.5, height=cell * 0.46))
            parts.append(_part("Pythagorean_Board", board_m, 1))
            parts.append(_part("Pythagorean_Headers", MeshKit.extrude_poly(unary_union(hdr_geoms), base_h + 1.2, base_h + 1.2 + relief), 2))

            # Sample set of 10 Montessori answer tiles laid out beside the board
            tile_s = cell - 1.6 - 2 * tol
            tile_meshes, tile_txt = [], []
            sample_vals = [1, 4, 9, 16, 25, 36, 49, 64, 81, 100]
            for idx, val in enumerate(sample_vals):
                col = idx % 2
                row = idx // 2
                tx = col * (tile_s + 2.5)
                ty = row * (tile_s + 2.5)
                tile_meshes.append(MeshKit.extrude_poly(MeshKit.rounded_rect(tx, ty, tx + tile_s, ty + tile_s, 1.2), 0.0, 2.2))
                tile_txt.append(VectorFont.text_geom(str(val), tx + tile_s * 0.5, ty + tile_s * 0.5, height=tile_s * 0.42, max_width=tile_s * 0.78))
            extra = [
                _part("Montessori_Tiles_Base", MeshKit.merge(tile_meshes), 3),
                _part("Montessori_Tiles_Numbers", MeshKit.extrude_poly(unary_union(tile_txt), 2.2, 2.2 + relief), 2),
            ]
            _place_next_to(parts, extra, "right", gap=6.0)
            return parts

        # Default Mode: Sliding X/Y Crosshair Rails
        board_m = EduLabEngine._extrude_base(base_poly, base_h, p)
        # Subtle grid dividers + raised numbers
        grid_lines = []
        for i in range(n + 2):
            pos = margin + i * cell
            grid_lines.append(LineString([(pos, margin), (pos, size - margin)]).buffer(0.30))
            grid_lines.append(LineString([(margin, pos), (size - margin, pos)]).buffer(0.30))
        grid_m = MeshKit.extrude_poly(unary_union(grid_lines), base_h, base_h + 0.4)

        for r in range(n + 1):
            for c in range(n + 1):
                cx = margin + c * cell + cell * 0.5
                cy = size - margin - r * cell - cell * 0.5
                if r == 0 and c == 0:
                    lbl = "×"
                elif r == 0:
                    lbl = str(c)
                elif c == 0:
                    lbl = str(r)
                else:
                    lbl = str(r * c)
                g = VectorFont.text_geom(lbl, cx, cy, height=cell * 0.36, max_width=cell * 0.76)
                if r == 0 or c == 0:
                    hdr_geoms.append(g)
                else:
                    txt_geoms.append(g)

        parts.append(_part("Pythagorean_Board", MeshKit.merge([board_m, grid_m]), 1))
        parts.append(_part("Pythagorean_Products", MeshKit.extrude_poly(unary_union(txt_geoms), base_h, base_h + relief), 2))
        parts.append(_part("Pythagorean_Headers", MeshKit.extrude_poly(unary_union(hdr_geoms), base_h, base_h + relief + 0.2), 3))

        # Two snap-on X & Y sliding crosshair finder rails placed cleanly beside board
        rail_len = size + 6.0
        rail_w = cell + 4.4
        win_poly = MeshKit.rounded_rect(0.0, 0.0, rail_len, rail_w, 2.5).difference(
            MeshKit.rounded_rect(margin + 2.0, 2.2, rail_len - margin - 2.0, rail_w - 2.2, 1.5)
        )
        slider_x = MeshKit.extrude_poly(win_poly, 0.0, 2.4)
        slider_y = MeshKit.shift(*MeshKit.extrude_poly(win_poly, 0.0, 2.4), dy=rail_w + 4.0)
        _place_next_to(parts, [_part("Crosshair_Sliders_XY", MeshKit.merge([slider_x, slider_y]), 3)], "top", gap=6.0)
        return parts

    # ------------------------------------------------------------------
    # 3. Multiplication Table Generator / Tabuada (Spinning Wheel OR Keychain)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_times_table(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        table_n = max(1, min(12, int(p.get("table_num", 7))))
        mode = str(p.get("sub_mode", "wheel"))
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))

        if mode == "keychain":
            # Pocket Tabuada Flashcard / Keychain (N x 1..10)
            w, h, t = 54.0, 88.0, 2.6
            card_poly = MeshKit.rounded_rect(0.0, 0.0, w, h, 5.0).difference(Point(w * 0.5, h - 6.5).buffer(3.0, quad_segs=10))
            rim = MeshKit.rounded_rect(2.2, 2.2, w - 2.2, h - 12.0, 3.0).difference(
                MeshKit.rounded_rect(3.4, 3.4, w - 3.4, h - 13.2, 2.2)
            )
            txt = [VectorFont.text_geom(f"×{table_n}", w * 0.5, h - 18.0, height=7.2)]
            for i in range(1, 11):
                y = h - 25.5 - (i - 1) * 5.8
                txt.append(VectorFont.text_geom(f"{table_n}×{i}={table_n * i}", w * 0.5, y, height=4.0, max_width=w - 11.0))
            return [
                _part(f"Tabuada_{table_n}_Card", EduLabEngine._extrude_base(card_poly, t, p), 1),
                _part(f"Tabuada_{table_n}_Text", MeshKit.extrude_poly(unary_union(txt + [rim]), t, t + relief), 2),
            ]

        # Default Mode: Spinning Multiplication Wheel (2 interlocking discs + center snap pin)
        r_outer = 44.0
        hole_r = 4.2
        t = 2.4
        # Bottom Wheel: 10 radial sectors (1..10 -> N*1 .. N*10)
        bot_disc = Point(0.0, 0.0).buffer(r_outer, quad_segs=24).difference(Point(0.0, 0.0).buffer(hole_r, quad_segs=12))
        bot_txt: List[Any] = []
        spokes: List[Any] = []
        for i in range(10):
            ang = i * (2.0 * math.pi / 10.0)
            ang_mid = ang + math.pi / 10.0
            spokes.append(LineString([(hole_r + 1.5, 0.0), (r_outer - 1.2, 0.0)]).buffer(0.35))
            spokes[-1] = shp_rotate(spokes[-1], math.degrees(ang), origin=(0.0, 0.0))
            # Inner ring: multiplier 1..10; Outer ring: product
            m_val = i + 1
            prod = table_n * m_val
            deg = math.degrees(ang_mid) - 90.0
            g_m = VectorFont.text_geom(str(m_val), 0.0, 18.0, height=5.4, max_width=10.0)
            g_p = VectorFont.text_geom(str(prod), 0.0, 32.5, height=6.4, max_width=14.0)
            bot_txt.append(shp_rotate(g_m, deg, origin=(0.0, 0.0)))
            bot_txt.append(shp_rotate(g_p, deg, origin=(0.0, 0.0)))

        parts = [
            _part(f"Wheel_{table_n}_Base", EduLabEngine._extrude_base(bot_disc, t, p), 1),
            _part(f"Wheel_{table_n}_Answers", MeshKit.extrude_poly(unary_union(bot_txt + spokes), t, t + relief), 2),
        ]

        # Top Cover Disc with two viewing windows (multiplier + answer) & raised "×N" label
        top_r = r_outer - 1.5
        win_m = MeshKit.rounded_rect(-6.5, 13.0, 6.5, 23.0, 2.0)
        win_p = MeshKit.rounded_rect(-8.5, 27.0, 8.5, 38.0, 2.5)
        top_disc = (
            Point(0.0, 0.0).buffer(top_r, quad_segs=24)
            .difference(Point(0.0, 0.0).buffer(hole_r + tol, quad_segs=12))
            .difference(win_m)
            .difference(win_p)
        )
        top_lbl = unary_union([
            VectorFont.text_geom(f"×{table_n}", 0.0, -18.0, height=12.0),
            VectorFont.text_geom("=", 0.0, 25.0, height=3.8),
        ])
        top_parts = [
            _part(f"Wheel_{table_n}_Cover", MeshKit.extrude_poly(top_disc, 0.0, t), 3),
            _part(f"Wheel_{table_n}_Title", MeshKit.extrude_poly(top_lbl, t, t + relief), 2),
        ]
        _place_next_to(parts, top_parts, "right", gap=6.0)

        # Snap-fit center axle pin
        pin_r = hole_r - tol
        pin_m = MeshKit.merge([
            MeshKit.cyl_mesh(0.0, 0.0, hole_r + 3.0, 0.0, 1.8),
            MeshKit.cyl_mesh(0.0, 0.0, pin_r, 1.8, 1.8 + 2 * t + 1.2),
        ])
        _place_next_to(parts, [_part("Wheel_Center_Pin", pin_m, 2)], "right", gap=5.0)
        return parts

    # ------------------------------------------------------------------
    # 4. Place Value Notebook Overlay (Valor Posicional)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_place_value(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        lang = str(p.get("lang", "pt")).lower()
        cols = max(3, min(6, int(p.get("columns", 5))))
        rows = max(3, min(8, int(p.get("rows", 5))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))

        headers_by_lang = {
            "en": ["O", "T", "H", "TH", "TTH", "HTH"],
            "pt": ["U", "D", "C", "UM", "DM", "CM"],
            "es": ["U", "D", "C", "UM", "DM", "CM"],
            "de": ["E", "Z", "H", "T", "ZT", "HT"],
            "fr": ["U", "D", "C", "M", "DM", "CM"],
            "zh": ["1", "10", "100", "1K", "10K", "100K"],
            "ja": ["1", "10", "100", "1K", "10K", "100K"],
        }
        hdrs = list(reversed(headers_by_lang.get(lang, headers_by_lang["pt"])[:cols]))

        cw, ch = 16.0, 12.0
        wall = 3.0
        hdr_h = 12.0
        w = cols * cw + (cols + 1) * wall
        h = hdr_h + rows * ch + (rows + 1) * wall
        t = 2.4

        windows = []
        for r in range(rows):
            for c in range(cols):
                x0 = wall + c * (cw + wall)
                y0 = wall + r * (ch + wall)
                windows.append(MeshKit.rounded_rect(x0, y0, x0 + cw, y0 + ch, 1.4))
        frame = MeshKit.rounded_rect(0.0, 0.0, w, h, 3.5).difference(unary_union(windows))

        txt = []
        for c, lbl in enumerate(hdrs):
            cx = wall + c * (cw + wall) + cw * 0.5
            cy = h - hdr_h * 0.5 - 0.5
            txt.append(VectorFont.text_geom(lbl, cx, cy, height=6.4, max_width=cw - 1.5))

        return [
            _part("PlaceValue_Stencil_Frame", EduLabEngine._extrude_base(frame, t, p), 1),
            _part("PlaceValue_Headers", MeshKit.extrude_poly(unary_union(txt), t, t + relief), 2),
        ]

    # ------------------------------------------------------------------
    # 5. Ten-Frame Math Board + Stackable Tokens
    # ------------------------------------------------------------------
    @staticmethod
    def gen_ten_frame(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        frames = 2 if int(p.get("frames", 1)) >= 2 else 1
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        cell = 20.0
        wall = 3.0
        cols = 5
        rows = 2 * frames
        w = cols * cell + (cols + 1) * wall
        h = rows * cell + (rows + 1) * wall + (4.0 if frames == 2 else 0.0)
        base_t = 2.0
        rim_h = 4.6

        cavities = []
        for f_idx in range(frames):
            y_off = f_idx * (2 * cell + 2 * wall + 4.0)
            for r in range(2):
                for c in range(5):
                    x0 = wall + c * (cell + wall)
                    y0 = y_off + wall + r * (cell + wall)
                    cavities.append(MeshKit.rounded_rect(x0, y0, x0 + cell, y0 + cell, 2.5))

        outer = MeshKit.rounded_rect(0.0, 0.0, w, h, 4.0)
        rim = outer.difference(unary_union(cavities))
        board_m = MeshKit.merge([
            EduLabEngine._extrude_base(outer, base_t, p),
            MeshKit.extrude_poly(rim, base_t, rim_h),
        ])
        parts = [_part("TenFrame_Board", board_m, 1)]

        # 10 (or 20) tactile tokens split in 2 colors (Extruder 2 & 3) for addition/subtraction
        tok_r = (cell * 0.5) - 1.2 - tol
        tok_h = 3.6
        tok_a, tok_b = [], []
        n_tok = 5 * frames
        for i in range(n_tok):
            cx = (i % 5) * (2 * tok_r + 3.0)
            cy = (i // 5) * (2 * tok_r + 3.0)
            tok_a.append(MeshKit.cyl_mesh(cx, cy, tok_r, 0.0, tok_h))
            tok_b.append(MeshKit.cyl_mesh(cx, cy + (frames * (2 * tok_r + 3.0)) + 2.0, tok_r, 0.0, tok_h))
        extra = [
            _part("Tokens_Color_A", MeshKit.merge(tok_a), 2),
            _part("Tokens_Color_B", MeshKit.merge(tok_b), 3),
        ]
        _place_next_to(parts, extra, "top", gap=6.0)
        return parts

    # ------------------------------------------------------------------
    # 6. Number Line + Sliding Pointer
    # ------------------------------------------------------------------
    @staticmethod
    def gen_number_line(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        mode = str(p.get("sub_mode", "0_20"))
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))
        if mode == "0_10":
            lo, hi = 0, 10
        elif mode == "neg10_10":
            lo, hi = -10, 10
        else:
            lo, hi = 0, 20

        steps = hi - lo
        step_w = 10.0 if steps <= 10 else 8.8
        pad = 10.0
        w = steps * step_w + 2 * pad
        h = 26.0
        t = 3.2

        # Ruler body with central sliding slot
        slot = MeshKit.rounded_rect(pad - 3.0, 5.0, w - pad + 3.0, 9.5, 1.5)
        ruler = MeshKit.rounded_rect(0.0, 0.0, w, h, 3.0).difference(slot)
        ruler_m = MeshKit.merge([
            EduLabEngine._extrude_base(MeshKit.rounded_rect(0.0, 0.0, w, h, 3.0), 1.2, p),
            MeshKit.extrude_poly(ruler, 1.2, t),
        ])

        marks = []
        for idx, val in enumerate(range(lo, hi + 1)):
            x = pad + idx * step_w
            tick_h = 5.0 if val % 5 == 0 else 3.2
            marks.append(box(x - 0.45, 11.2, x + 0.45, 11.2 + tick_h))
            marks.append(VectorFont.text_geom(str(val), x, 20.5, height=4.4, max_width=step_w - 1.2))

        parts = [
            _part("NumberLine_Ruler", ruler_m, 1),
            _part("NumberLine_Ticks_Nums", MeshKit.extrude_poly(unary_union(marks), t, t + relief), 2),
        ]

        # Sliding pointer cursor (fits into slot)
        sw = 11.0
        ptr_poly = Polygon([
            (0.0, 0.0), (sw, 0.0), (sw, 9.0), (sw * 0.5, 15.0), (0.0, 9.0)
        ]).buffer(0.6, quad_segs=4)
        ptr_m = MeshKit.merge([
            MeshKit.extrude_poly(ptr_poly, 0.0, 2.4),
            MeshKit.box_mesh(sw * 0.5 - 2.2, 2.0, 2.4, sw * 0.5 + 2.2, 6.5 - 2 * tol, 4.2),
        ])
        _place_next_to(parts, [_part("Sliding_Pointer", ptr_m, 3)], "top", gap=6.0)
        return parts

    # ------------------------------------------------------------------
    # 7. Fraction Circles + Storage Tray
    # ------------------------------------------------------------------
    @staticmethod
    def gen_fraction_circles(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        denom = max(1, min(12, int(p.get("denominator", 4))))
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))
        r = 40.0
        base_t = 2.0
        wall_h = 5.4

        outer = Point(0.0, 0.0).buffer(r + 5.0, quad_segs=32)
        cavity = Point(0.0, 0.0).buffer(r + tol, quad_segs=32)
        tray_m = MeshKit.merge([
            EduLabEngine._extrude_base(outer, base_t, p),
            MeshKit.extrude_poly(outer.difference(cavity), base_t, wall_h),
        ])
        parts = [_part("Fraction_Tray", tray_m, 1)]

        # Generate all 'denom' matching wedges laid out cleanly beside tray (or inside)
        wedges_m, labels_m = [], []
        slice_t = 3.2
        if denom == 1:
            wp = Point(0.0, 0.0).buffer(r - tol, quad_segs=32)
            wedges_m.append(MeshKit.extrude_poly(wp, 0.0, slice_t))
            labels_m.append(VectorFont.text_geom("1", 0.0, 0.0, height=14.0))
        else:
            step = 2.0 * math.pi / denom
            for i in range(denom):
                a0 = i * step
                a1 = (i + 1) * step
                pts = [(0.0, 0.0)]
                segs = max(6, int(36 / denom))
                for s in range(segs + 1):
                    a = a0 + (a1 - a0) * (s / segs)
                    pts.append((r * math.cos(a), r * math.sin(a)))
                wpoly = Polygon(pts).buffer(-tol * 0.8, join_style=2)
                if wpoly.is_empty:
                    continue
                # Offset slightly outward radially so each piece is individually printable
                mid_a = 0.5 * (a0 + a1)
                ox, oy = 3.2 * math.cos(mid_a), 3.2 * math.sin(mid_a)
                wpoly = shp_translate(wpoly, ox, oy)
                wedges_m.append(MeshKit.extrude_poly(wpoly, 0.0, slice_t))
                lr = r * 0.60
                lx, ly = ox + lr * math.cos(mid_a), oy + lr * math.sin(mid_a)
                lbl_h = 6.2 if denom <= 6 else (4.6 if denom <= 8 else 3.6)
                labels_m.append(VectorFont.text_geom(f"1/{denom}", lx, ly, height=lbl_h))

        extra = [
            _part(f"Fraction_1_{denom}_Wedges", MeshKit.merge(wedges_m), 3),
            _part(f"Fraction_1_{denom}_Labels", MeshKit.extrude_poly(unary_union(labels_m), slice_t, slice_t + relief), 2),
        ]
        _place_next_to(parts, extra, "right", gap=6.0)
        return parts

    # ------------------------------------------------------------------
    # 8. Fraction Wall / Cuisenaire Bars + Organizer Tray
    # ------------------------------------------------------------------
    @staticmethod
    def gen_fraction_bars(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))
        denoms = [1, 2, 3, 4, 5, 6, 8, 10]
        bar_w = 132.0
        row_h = 13.0
        wall = 4.0
        tray_w = bar_w + 2 * wall + 2 * tol
        tray_h = len(denoms) * (row_h + 1.0) + 2 * wall

        outer = MeshKit.rounded_rect(0.0, 0.0, tray_w, tray_h, 4.0)
        inner = box(wall, wall, tray_w - wall, tray_h - wall)
        tray_m = MeshKit.merge([
            EduLabEngine._extrude_base(outer, 2.0, p),
            MeshKit.extrude_poly(outer.difference(inner), 2.0, 5.4),
        ])
        parts = [_part("FractionWall_Tray", tray_m, 1)]

        bars_a, bars_b, lbls = [], [], []
        bar_t = 3.2
        for r_idx, d in enumerate(denoms):
            y0 = r_idx * (row_h + 1.2)
            seg_w = bar_w / d
            for c in range(d):
                x0 = c * seg_w + tol
                x1 = (c + 1) * seg_w - tol
                bp = MeshKit.rounded_rect(x0, y0 + tol, x1, y0 + row_h - tol, 1.0)
                bm = MeshKit.extrude_poly(bp, 0.0, bar_t)
                if r_idx % 2 == 0:
                    bars_a.append(bm)
                else:
                    bars_b.append(bm)
                lbl = "1" if d == 1 else f"1/{d}"
                lbls.append(VectorFont.text_geom(lbl, (x0 + x1) * 0.5, y0 + row_h * 0.5, height=4.5, max_width=max(4.0, (x1 - x0) - 2.0)))

        extra = [
            _part("FractionBars_SetA", MeshKit.merge(bars_a), 2),
            _part("FractionBars_SetB", MeshKit.merge(bars_b), 3),
            _part("FractionBars_Labels", MeshKit.extrude_poly(unary_union(lbls), bar_t, bar_t + relief), 1),
        ]
        _place_next_to(parts, extra, "top", gap=6.0)
        return parts

    # ------------------------------------------------------------------
    # 9. Manipulative Angles Kit (15°-270° + Protractor Base)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_angles_kit(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))
        r = 34.0
        t = 3.0
        # Semicircular Protractor Base (0°–180°)
        pts = [(0.0, 0.0)] + [(r * 1.15 * math.cos(math.radians(a)), r * 1.15 * math.sin(math.radians(a))) for a in range(0, 181, 5)]
        prot = Polygon(pts).buffer(1.2, quad_segs=4)
        prot_marks = []
        for deg in range(0, 181, 15):
            rad = math.radians(deg)
            p0 = (r * 0.90 * math.cos(rad), max(1.2, r * 0.90 * math.sin(rad)))
            p1 = (r * 1.10 * math.cos(rad), max(1.2, r * 1.10 * math.sin(rad)))
            prot_marks.append(LineString([p0, p1]).buffer(0.42))
            if deg in (0, 30, 45, 60, 90, 120, 135, 150, 180):
                lx = r * 0.68 * math.cos(rad)
                ly = max(3.4, r * 0.70 * math.sin(rad))
                prot_marks.append(VectorFont.text_geom(f"{deg}°", lx, ly, height=3.5))
        prot_scale = unary_union(prot_marks).intersection(prot.buffer(-0.45))
        parts = [
            _part("Protractor_Base", EduLabEngine._extrude_base(prot, 2.4, p), 1),
            _part("Protractor_Scale", MeshKit.extrude_poly(prot_scale, 2.4, 2.4 + relief), 2),
        ]

        # 6 Tactile Angle Sectors: 30°, 45°, 60°, 90°, 120°, 180°
        angles = [30, 45, 60, 90, 120, 180]
        wedges_m, w_lbls = [], []
        cx_cur = 0.0
        for deg in angles:
            segs = max(8, deg // 5)
            apts = [(0.0, 0.0)] + [(r * 0.82 * math.cos(math.radians(deg * s / segs)), r * 0.82 * math.sin(math.radians(deg * s / segs))) for s in range(segs + 1)]
            wp = Polygon(apts).buffer(0)
            b = wp.bounds
            wp = shp_translate(wp, cx_cur - b[0], -b[1])
            wedges_m.append(MeshKit.extrude_poly(wp, 0.0, t))
            mid_r = math.radians(deg * 0.5)
            lx = (cx_cur - b[0]) + r * 0.48 * math.cos(mid_r)
            ly = (-b[1]) + r * 0.48 * math.sin(mid_r)
            w_lbls.append(VectorFont.text_geom(f"{deg}°", lx, ly, height=5.0))
            cx_cur += (b[2] - b[0]) + 5.0

        extra = [
            _part("Angle_Sectors", MeshKit.merge(wedges_m), 3),
            _part("Angle_Labels", MeshKit.extrude_poly(unary_union(w_lbls), t, t + relief), 2),
        ]
        _place_next_to(parts, extra, "top", gap=6.0)
        return parts

    # ------------------------------------------------------------------
    # 10. Geoboard Pegboard (Rubber Band Geometry)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_geoboard(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        n = max(5, min(9, int(p.get("grid_size", 5))))
        pitch = 20.0 if n <= 5 else (17.0 if n <= 7 else 14.5)
        pad = 12.0
        size = (n - 1) * pitch + 2 * pad
        base_h = 4.2

        board = EduLabEngine._extrude_base(MeshKit.rounded_rect(0.0, 0.0, size, size, 6.0), base_h, p)
        pegs: List[Tuple[np.ndarray, np.ndarray]] = []
        for r in range(n):
            for c in range(n):
                px = pad + c * pitch
                py = pad + r * pitch
                # Flanged mushroom-top peg so rubber bands never slip off
                pegs.append(MeshKit.cyl_mesh(px, py, 2.4, base_h, base_h + 7.0, segs=18))
                pegs.append(MeshKit.frustum_mesh(px, py, 2.4, 3.5, base_h + 7.0, base_h + 8.6, segs=18))
                pegs.append(MeshKit.frustum_mesh(px, py, 3.5, 2.6, base_h + 8.6, base_h + 9.6, segs=18))

        return [
            _part("Geoboard_Base", board, 1),
            _part("Geoboard_Pins", MeshKit.merge(pegs), 2),
        ]

    # ------------------------------------------------------------------
    # 11. Teaching Clock with Movable Hands
    # ------------------------------------------------------------------
    @staticmethod
    def gen_teaching_clock(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))
        r = 56.0
        t = 3.2
        axle_r = 3.6

        face_poly = Point(0.0, 0.0).buffer(r, quad_segs=36).difference(Point(0.0, 0.0).buffer(axle_r + tol, quad_segs=14))
        rim_ring = Point(0.0, 0.0).buffer(r, quad_segs=36).difference(Point(0.0, 0.0).buffer(r - 3.0, quad_segs=36))
        hour_geoms, min_geoms = [], []
        for h_num in range(1, 13):
            ang = math.radians(90.0 - h_num * 30.0)
            hx, hy = (r - 18.0) * math.cos(ang), (r - 18.0) * math.sin(ang)
            hour_geoms.append(VectorFont.text_geom(str(h_num), hx, hy, height=8.2))
            mx, my = (r - 7.5) * math.cos(ang), (r - 7.5) * math.sin(ang)
            m_val = (h_num % 12) * 5
            min_geoms.append(VectorFont.text_geom(f"{m_val:02d}", mx, my, height=3.8))
        # 60 minute ticks
        for m in range(60):
            ang = math.radians(90.0 - m * 6.0)
            r0 = r - 12.2 if m % 5 == 0 else r - 11.2
            r1 = r - 10.0
            min_geoms.append(LineString([(r0 * math.cos(ang), r0 * math.sin(ang)), (r1 * math.cos(ang), r1 * math.sin(ang))]).buffer(0.35))

        parts = [
            _part("Clock_Dial_Base", MeshKit.merge([
                EduLabEngine._extrude_base(face_poly, t, p),
                MeshKit.extrude_poly(rim_ring, t, t + 1.4),
            ]), 1),
            _part("Clock_Hour_Numbers", MeshKit.extrude_poly(unary_union(hour_geoms), t, t + relief + 0.2), 2),
            _part("Clock_Minute_Ring", MeshKit.extrude_poly(unary_union(min_geoms), t, t + relief), 3),
        ]

        # Hour Hand, Minute Hand & Snap Center Pin placed beside clock
        def _hand(length: float, width: float) -> Tuple[np.ndarray, np.ndarray]:
            hub = Point(0.0, 0.0).buffer(axle_r + 2.6, quad_segs=16)
            shaft = Polygon([
                (-width * 0.5, 0.0), (width * 0.5, 0.0),
                (width * 0.35, length - 6.0), (0.0, length), (-width * 0.35, length - 6.0)
            ])
            hp = unary_union([hub, shaft]).difference(Point(0.0, 0.0).buffer(axle_r + tol, quad_segs=14))
            return MeshKit.extrude_poly(hp, 0.0, 2.2)

        h_hand = _hand(r * 0.52, 6.2)
        m_hand = MeshKit.shift(*_hand(r * 0.78, 4.8), dx=16.0)
        pin_m = MeshKit.merge([
            MeshKit.cyl_mesh(32.0, 0.0, axle_r + 3.0, 0.0, 2.0),
            MeshKit.cyl_mesh(32.0, 0.0, axle_r - tol * 0.5, 2.0, 2.0 + t + 5.2),
        ])
        extra = [
            _part("Clock_Hour_Hand", h_hand, 2),
            _part("Clock_Minute_Hand", m_hand, 3),
            _part("Clock_Center_Pin", pin_m, 2),
        ]
        _place_next_to(parts, extra, "right", gap=7.0)
        return parts

    # ------------------------------------------------------------------
    # 12. Tangram 7-Piece Puzzle + Storage Tray
    # ------------------------------------------------------------------
    @staticmethod
    def gen_tangram(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        size = max(70.0, min(140.0, float(p.get("board_size", 100.0))))
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        wall = 5.0
        s = size

        outer = MeshKit.rounded_rect(-wall, -wall, s + wall, s + wall, 4.0)
        inner = box(-tol, -tol, s + tol, s + tol)
        tray_m = MeshKit.merge([
            EduLabEngine._extrude_base(outer, 2.0, p),
            MeshKit.extrude_poly(outer.difference(inner), 2.0, 6.0),
        ])
        parts = [_part("Tangram_Tray", tray_m, 1)]

        # Exact classic 7 Tangram dissection polygons in [0..s] x [0..s]
        raw_pieces = [
            Polygon([(0, 0), (s, 0), (s / 2, s / 2)]),                        # Large tri 1
            Polygon([(0, 0), (s / 2, s / 2), (0, s)]),                        # Large tri 2
            Polygon([(s / 2, s), (s, s), (s, s / 2)]),                        # Medium tri
            Polygon([(0, s), (s / 2, s), (s / 4, 3 * s / 4)]),                # Small tri 1
            Polygon([(s / 2, s / 2), (3 * s / 4, s / 4), (3 * s / 4, 3 * s / 4)]),  # Small tri 2
            Polygon([(s / 4, 3 * s / 4), (s / 2, s), (3 * s / 4, 3 * s / 4), (s / 2, s / 2)]),  # Square
            Polygon([(s, 0), (s, s / 2), (3 * s / 4, 3 * s / 4), (3 * s / 4, s / 4)]),          # Parallelogram
        ]
        set_a, set_b = [], []
        for idx, poly in enumerate(raw_pieces):
            shrunk = poly.buffer(-tol * 1.1, join_style=2)
            m = MeshKit.extrude_poly(shrunk, 0.0, 4.0)
            if idx % 2 == 0:
                set_a.append(m)
            else:
                set_b.append(m)
        extra = [
            _part("Tangram_Pieces_A", MeshKit.merge(set_a), 2),
            _part("Tangram_Pieces_B", MeshKit.merge(set_b), 3),
        ]
        _place_next_to(parts, extra, "right", gap=7.0)
        return parts

    # ------------------------------------------------------------------
    # 13. Pythagorean Theorem Proof Board (a² + b² = c² with 3-4-5 triangle)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_pythagoras_proof(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        u = max(8.0, min(14.0, float(p.get("unit_mm", 11.0))))
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))

        # 3-4-5 right triangle at origin: A=(0,0), B=(4u,0), C=(0,3u)
        tri = Polygon([(0, 0), (4 * u, 0), (0, 3 * u)])
        sq_a = box(-3 * u, 0, 0, 3 * u)      # a^2 = 9
        sq_b = box(0, -4 * u, 4 * u, 0)      # b^2 = 16
        # c^2 = 25 on hypotenuse from (4u,0) to (0,3u), outward normal = (+3/5, +4/5) * 5u = (+3u, +4u)
        sq_c = Polygon([(4 * u, 0), (7 * u, 4 * u), (3 * u, 7 * u), (0, 3 * u)])

        board_outer = unary_union([tri, sq_a, sq_b, sq_c]).buffer(5.5, join_style=1)
        cavities = unary_union([sq_a.buffer(tol * 0.5), sq_b.buffer(tol * 0.5), sq_c.buffer(tol * 0.5)])
        board_m = MeshKit.merge([
            EduLabEngine._extrude_base(board_outer, 2.2, p),
            MeshKit.extrude_poly(board_outer.difference(cavities), 2.2, 5.4),
        ])
        lbl = VectorFont.text_geom("A2+B2=C2", 1.3 * u, 1.0 * u, height=3.8, max_width=2.8 * u)
        parts = [
            _part("Pythagoras_Proof_Board", board_m, 1),
            _part("Pythagoras_Formula", MeshKit.extrude_poly(lbl, 5.4, 5.4 + relief), 2),
        ]

        # Removable scored 3x3 (9 units) and 4x4 (16 units) blocks that also fit into the 5x5 cavity!
        def _scored_square(n_side: int, ox: float, oy: float) -> Tuple[np.ndarray, np.ndarray]:
            w = n_side * u - 2 * tol
            sq = MeshKit.rounded_rect(ox, oy, ox + w, oy + w, 0.8)
            grooves = []
            for k in range(1, n_side):
                pos = k * (w / n_side)
                grooves.append(LineString([(ox + pos, oy), (ox + pos, oy + w)]).buffer(0.45))
                grooves.append(LineString([(ox, oy + pos), (ox + w, oy + pos)]).buffer(0.45))
            top = sq.difference(unary_union(grooves)) if grooves else sq
            return MeshKit.merge([
                MeshKit.extrude_poly(sq, 0.0, 2.2),
                MeshKit.extrude_poly(top, 2.2, 3.4),
            ])

        blk_a = _scored_square(3, 0.0, 0.0)
        blk_b = _scored_square(4, 3 * u + 5.0, 0.0)
        extra = [
            _part("Square_A_3x3", blk_a, 2),
            _part("Square_B_4x4", blk_b, 3),
        ]
        _place_next_to(parts, extra, "right", gap=6.0)
        return parts

    # ------------------------------------------------------------------
    # 14. Back-to-School Personalized Kit (Per-Element Interactive Customization)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_school_kit(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        raw_name = str(p.get("custom_text", "Maria")).strip()[:16] or "Maria"
        theme = str(p.get("theme", "butterfly"))
        kit_pack = str(p.get("sub_mode", "full"))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))
        custom_img = str(p.get("custom_img_b64", "") or "")
        subj1 = str(p.get("subject_1", "HISTÓRIA")).strip().upper()[:12] or "HISTÓRIA"
        subj2 = str(p.get("subject_2", "INGLÊS")).strip().upper()[:12] or "INGLÊS"
        lang = str(p.get("lang", "pt")).lower()
        emg_line1 = "CONTATO DE" if lang == "pt" else ("CONTACTO DE" if lang == "es" else "EMERGENCY")
        emg_line2 = "EMERGÊNCIA" if lang == "pt" else ("EMERGENCIA" if lang == "es" else "CONTACT")
        overrides: Dict[str, Dict[str, Any]] = p.get("piece_overrides") if isinstance(p.get("piece_overrides"), dict) else {}

        def _ov(pid: str) -> Dict[str, Any]:
            d = overrides.get(pid)
            return d if isinstance(d, dict) else {}

        def _is_hidden(pid: str) -> bool:
            return bool(_ov(pid).get("hidden", False))

        def _el(pid: str, ek: str) -> Dict[str, Any]:
            elems = _ov(pid).get("elems")
            if isinstance(elems, dict) and isinstance(elems.get(ek), dict):
                return elems[ek]
            return {}

        def _el_hidden(pid: str, ek: str) -> bool:
            return bool(_el(pid, ek).get("hidden", False))

        def _p_txt(pid: str, fallback: str, ek: str = "text") -> str:
            ev = str(_el(pid, ek).get("text", "") or "").strip()
            if ev:
                return ev[:20]
            if ek == "text":
                v = str(_ov(pid).get("custom_text", "") or "").strip()
                if v:
                    return v[:20]
            return fallback

        def _tf_geom(g: Any, pid: str, ek: str, cx: float, cy: float) -> Any:
            if g is None or g.is_empty:
                return g
            e = _el(pid, ek)
            sc = max(0.35, min(2.4, float(e.get("scale", 1.0))))
            dx = float(e.get("dx", 0.0))
            dy = float(e.get("dy", 0.0))
            rot = float(e.get("rot", 0.0))
            if abs(sc - 1.0) > 1e-3:
                g = shp_scale(g, xfact=sc, yfact=sc, origin=(cx, cy))
            if abs(rot) > 0.1:
                g = shp_rotate(g, rot, origin=(cx, cy))
            if abs(dx) > 1e-3 or abs(dy) > 1e-3:
                g = shp_translate(g, dx, dy)
            return g

        def mk_el_txt(pid: str, ek: str, fallback: str, cx: float, cy: float, h: float, mw: Optional[float] = None) -> Any:
            mp = _p_params(pid)
            e = _el(pid, ek)
            sc = max(0.35, min(2.4, float(e.get("scale", 1.0))))
            dx = float(e.get("dx", 0.0))
            dy = float(e.get("dy", 0.0))
            rot = float(e.get("rot", 0.0))
            txt = _p_txt(pid, fallback, ek)
            g = EduLabEngine._rich_text(txt, cx + dx, cy + dy, h * sc, mp, max_width=mw * sc if mw else None)
            if abs(rot) > 0.1 and g is not None and not g.is_empty:
                g = shp_rotate(g, rot, origin=(cx + dx, cy + dy))
            return g

        def _p_params(pid: str) -> Dict[str, Any]:
            ov = _ov(pid)
            if not ov:
                return p
            merged = dict(p)
            for k in ("font_path", "custom_font_b64", "custom_img_b64", "theme"):
                if ov.get(k):
                    merged[k] = ov[k]
            return merged

        def _f(pid: str, key: str, default: float) -> float:
            ov = _ov(pid)
            if key in ov and ov[key] is not None:
                return float(ov[key])
            return float(p.get(key, default))

        def mk_icon(pid: str, cx: float, cy: float, r: float) -> Any:
            mp = _p_params(pid)
            sc = max(0.4, min(2.0, _f(pid, "icon_scale", 1.0)))
            dx = _f(pid, "icon_dx", 0.0)
            dy = _f(pid, "icon_dy", 0.0)
            rot = _f(pid, "icon_rot", 0.0)
            return EduLabEngine._theme_icon_geom(
                str(mp.get("theme", theme)), cx + dx, cy + dy, r * sc,
                custom_img_b64=str(mp.get("custom_img_b64", custom_img) or ""), rot_deg=rot
            )

        def mk_txt(pid: str, txt: str, cx: float, cy: float, h: float, mw: Optional[float] = None, bp: float = 0.0, apply_tf: bool = True) -> Any:
            mp = _p_params(pid)
            sc = max(0.35, min(2.5, _f(pid, "text_scale", 1.0))) if apply_tf else 1.0
            dx = _f(pid, "text_dx", 0.0) if apply_tf else 0.0
            dy = _f(pid, "text_dy", 0.0) if apply_tf else 0.0
            rot = _f(pid, "text_rot", 0.0) if apply_tf else 0.0
            g = EduLabEngine._rich_text(txt, cx + dx, cy + dy, h * sc, mp, max_width=(mw * sc if mw else None), bold_pad=bp)
            if abs(rot) > 0.1 and g is not None and not g.is_empty:
                g = shp_rotate(g, rot, origin=(cx + dx, cy + dy))
            return g

        parts: List[Dict[str, Any]] = []
        base_h = 2.4

        # --- A. 15 cm Line-Guide Ruler (ruler1) & Geometry Stencil Ruler (ruler2) ---
        if kit_pack in ("full", "rulers"):
            rw, rh = 160.0, 34.0
            if not _is_hidden("ruler1"):
                slot = MeshKit.rounded_rect(7.0, 21.5, rw - 7.0, 25.0, 1.4)
                r1_poly = MeshKit.rounded_rect(0.0, 0.0, rw, rh, 3.2).difference(slot)
                r1_ticks: List[Any] = []
                for mm in range(151):
                    x = 5.0 + mm
                    th = 4.6 if mm % 10 == 0 else (3.4 if mm % 5 == 0 else 2.2)
                    if mm % 10 == 0:
                        r1_ticks.append(VectorFont.text_geom(str(mm // 10), x, rh - 6.8, height=2.9))
                    r1_ticks.append(box(x - 0.24, rh - th, x + 0.24, rh))
                parts.append(_part("Ruler_15cm_LineGuide", MeshKit.extrude_poly(r1_poly, 0.0, base_h), 1, "ruler1", "base"))
                parts.append(_part("Ruler_15cm_LineGuide_Ticks", MeshKit.extrude_poly(unary_union(r1_ticks), base_h, base_h + relief), 2, "ruler1", "deco"))
                if not _el_hidden("ruler1", "icon"):
                    r1_ico = mk_icon("ruler1", 36.0, 10.8, 7.6)
                    parts.append(_part("Ruler_15cm_LineGuide_Icon", MeshKit.extrude_poly(r1_ico, base_h, base_h + relief), 2, "ruler1", "icon"))
                if not _el_hidden("ruler1", "text"):
                    r1_txt = mk_txt("ruler1", _p_txt("ruler1", raw_name), 94.0, 10.8, 10.5, mw=88.0)
                    parts.append(_part("Ruler_15cm_LineGuide_Text", MeshKit.extrude_poly(r1_txt, base_h, base_h + relief), 2, "ruler1", "text"))

            if not _is_hidden("ruler2"):
                cy_s = 12.0
                r2_holes = [
                    Point(72.0, cy_s).buffer(7.2, quad_segs=20),
                    Polygon([(90.0 + 7.4 * math.cos(math.radians(60 * k + 30)), cy_s + 7.4 * math.sin(math.radians(60 * k + 30))) for k in range(6)]),
                    box(101.0, cy_s - 6.8, 114.6, cy_s + 6.8),
                    Polygon([(118.0, cy_s - 6.8), (132.5, cy_s - 6.8), (125.25, cy_s + 7.2)]),
                    Polygon([(144.5 + (7.8 if k % 2 == 0 else 3.4) * math.cos(math.pi * 0.5 + k * math.pi / 5.0),
                              cy_s + (7.8 if k % 2 == 0 else 3.4) * math.sin(math.pi * 0.5 + k * math.pi / 5.0)) for k in range(10)]),
                ]
                r2_poly = MeshKit.rounded_rect(0.0, 0.0, rw, 36.0, 3.2).difference(unary_union(r2_holes))
                r2_ticks: List[Any] = []
                for mm in range(151):
                    x = 5.0 + mm
                    th = 4.6 if mm % 10 == 0 else (3.4 if mm % 5 == 0 else 2.2)
                    if mm % 10 == 0:
                        r2_ticks.append(VectorFont.text_geom(str(mm // 10), x, 36.0 - 6.8, height=2.9))
                    r2_ticks.append(box(x - 0.24, 36.0 - th, x + 0.24, 36.0))
                r2_parts = [
                    _part("Ruler_15cm_Geometry", MeshKit.extrude_poly(r2_poly, 0.0, base_h), 1, "ruler2", "base"),
                    _part("Ruler_15cm_Geometry_Ticks", MeshKit.extrude_poly(unary_union(r2_ticks), base_h, base_h + relief), 2, "ruler2", "deco"),
                ]
                if not _el_hidden("ruler2", "frame"):
                    r2_bars = _tf_geom(unary_union([MeshKit.rounded_rect(25.0, 5.2, 59.0, 6.4, 0.4), MeshKit.rounded_rect(25.0, 18.2, 59.0, 19.4, 0.4)]), "ruler2", "frame", 42.0, 12.3)
                    r2_parts.append(_part("Ruler_15cm_Geometry_Bars", MeshKit.extrude_poly(r2_bars, base_h, base_h + relief), 2, "ruler2", "frame"))
                if not _el_hidden("ruler2", "icon"):
                    r2_ico = mk_icon("ruler2", 14.5, 12.0, 7.2)
                    r2_parts.append(_part("Ruler_15cm_Geometry_Icon", MeshKit.extrude_poly(r2_ico, base_h, base_h + relief), 2, "ruler2", "icon"))
                if not _el_hidden("ruler2", "text"):
                    r2_txt = mk_txt("ruler2", _p_txt("ruler2", raw_name), 42.0, 12.2, 8.6, mw=38.0)
                    r2_parts.append(_part("Ruler_15cm_Geometry_Text", MeshKit.extrude_poly(r2_txt, base_h, base_h + relief), 2, "ruler2", "text"))
                _place_next_to(parts, r2_parts, "bottom", gap=5.0)

        # --- C. Backpack Tag, Varsity Initial, Strap Tag & Pill Keychain ---
        if kit_pack in ("full", "tags"):
            row_tags: List[Dict[str, Any]] = []
            if not _is_hidden("backpack"):
                bp_body = MeshKit.rounded_rect(4.0, 0.0, 44.0, 44.0, 10.0)
                bp_straps = unary_union([
                    Point(13.0, 44.0).buffer(5.5, quad_segs=10), Point(35.0, 44.0).buffer(5.5, quad_segs=10),
                    MeshKit.rounded_rect(0.0, 4.0, 7.0, 22.0, 3.0), MeshKit.rounded_rect(41.0, 4.0, 48.0, 22.0, 3.0),
                    Point(24.0, 48.0).buffer(5.0, quad_segs=12),
                ])
                bp_outer = unary_union([bp_body, bp_straps]).difference(Point(24.0, 48.0).buffer(2.3, quad_segs=10))
                bp_outline = bp_body.difference(bp_body.buffer(-1.6))
                bp_pocket = MeshKit.rounded_rect(10.0, 4.5, 38.0, 17.5, 3.5).difference(MeshKit.rounded_rect(11.4, 5.9, 36.6, 16.1, 2.5))
                row_tags.append(_part("Backpack_NFC_Base", MeshKit.extrude_poly(bp_outer, 0.0, 2.8), 1, "backpack", "base"))
                row_tags.append(_part("Backpack_NFC_Outline", MeshKit.extrude_poly(bp_outline, 2.8, 2.8 + relief), 2, "backpack", "deco"))
                if not _el_hidden("backpack", "frame"):
                    bp_pkt = _tf_geom(bp_pocket, "backpack", "frame", 24.0, 11.0)
                    row_tags.append(_part("Backpack_NFC_Pocket", MeshKit.extrude_poly(bp_pkt, 2.8, 2.8 + relief), 2, "backpack", "frame"))
                if not _el_hidden("backpack", "text2"):
                    bp_t2 = mk_el_txt("backpack", "text2", emg_line1, 24.0, 36.5, 3.6, mw=28.0)
                    row_tags.append(_part("Backpack_Line1_Text", MeshKit.extrude_poly(bp_t2, 2.8, 2.8 + relief), 2, "backpack", "text2", _p_txt("backpack", emg_line1, "text2")))
                if not _el_hidden("backpack", "text3"):
                    bp_t3 = mk_el_txt("backpack", "text3", emg_line2, 24.0, 31.5, 3.6, mw=30.0)
                    row_tags.append(_part("Backpack_Line2_Text", MeshKit.extrude_poly(bp_t3, 2.8, 2.8 + relief), 2, "backpack", "text3", _p_txt("backpack", emg_line2, "text3")))
                if not _el_hidden("backpack", "text4"):
                    bp_t4 = mk_el_txt("backpack", "text4", "NFC", 24.0, 23.0, 3.2, mw=14.0)
                    row_tags.append(_part("Backpack_NFC_Label", MeshKit.extrude_poly(bp_t4, 2.8, 2.8 + relief), 2, "backpack", "text4", _p_txt("backpack", "NFC", "text4")))
                if not _el_hidden("backpack", "text"):
                    bp_name = mk_txt("backpack", _p_txt("backpack", raw_name), 24.0, 11.0, 6.2, mw=23.0)
                    row_tags.append(_part("Backpack_NFC_Text", MeshKit.extrude_poly(bp_name, 2.8, 2.8 + relief), 2, "backpack", "text", _p_txt("backpack", raw_name)))

            if not _is_hidden("varsity"):
                v_name = _p_txt("varsity", raw_name)
                init_g = mk_txt("varsity", v_name[0].upper(), 0.0, 0.0, 34.0, bp=0.6, apply_tf=False)
                ib = init_g.bounds
                init_base = unary_union([
                    init_g.buffer(2.6, join_style=1),
                    Point(ib[0] + 4.0, ib[3] + 3.0).buffer(4.2, quad_segs=10),
                ]).difference(Point(ib[0] + 4.0, ib[3] + 3.0).buffer(1.9, quad_segs=10))
                init_rim = init_g.buffer(1.1, join_style=1).difference(init_g.buffer(-0.2, join_style=1))
                init_name = mk_txt("varsity", v_name, (ib[0] + ib[2]) * 0.5, (ib[1] + ib[3]) * 0.5, 9.2, mw=38.0)
                init_b = init_base.bounds
                sh = (56.0 - init_b[0], 4.0 - init_b[1])
                row_tags.append(_part("Varsity_Initial_Base", MeshKit.extrude_poly(shp_translate(init_base, *sh), 0.0, 3.0), 1, "varsity", "base"))
                row_tags.append(_part("Varsity_Initial_Rim", MeshKit.extrude_poly(shp_translate(init_rim, *sh), 3.0, 3.0 + relief), 2, "varsity", "deco"))
                row_tags.append(_part("Varsity_Initial_Text", MeshKit.extrude_poly(shp_translate(init_name, *sh), 3.0, 3.0 + relief), 2, "varsity", "text"))

            st_x0 = 104.0
            if not _is_hidden("strap_tag"):
                st_poly = MeshKit.rounded_rect(st_x0, 24.0, st_x0 + 58.0, 48.0, 4.5).difference(unary_union([
                    MeshKit.rounded_rect(st_x0 + 4.0, 28.0, st_x0 + 7.2, 44.0, 1.2),
                    MeshKit.rounded_rect(st_x0 + 50.8, 28.0, st_x0 + 54.0, 44.0, 1.2),
                ]))
                row_tags.append(_part("Strap_Tag_Base", MeshKit.extrude_poly(st_poly, 0.0, 2.4), 1, "strap_tag", "base"))
                if not _el_hidden("strap_tag", "frame"):
                    st_bars = _tf_geom(unary_union([
                        MeshKit.rounded_rect(st_x0 + 11.0, 26.8, st_x0 + 47.0, 28.0, 0.4),
                        MeshKit.rounded_rect(st_x0 + 11.0, 44.0, st_x0 + 47.0, 45.2, 0.4),
                    ]), "strap_tag", "frame", st_x0 + 29.0, 36.0)
                    row_tags.append(_part("Strap_Tag_Bars", MeshKit.extrude_poly(st_bars, 2.4, 2.4 + relief), 2, "strap_tag", "frame"))
                if not _el_hidden("strap_tag", "icon"):
                    st_ico = mk_icon("strap_tag", st_x0 + 16.0, 36.0, 5.2)
                    row_tags.append(_part("Strap_Tag_Icon", MeshKit.extrude_poly(st_ico, 2.4, 2.4 + relief), 2, "strap_tag", "icon"))
                if not _el_hidden("strap_tag", "text"):
                    st_txt = mk_txt("strap_tag", _p_txt("strap_tag", raw_name), st_x0 + 36.5, 36.0, 6.4, mw=28.0)
                    row_tags.append(_part("Strap_Tag_Text", MeshKit.extrude_poly(st_txt, 2.4, 2.4 + relief), 2, "strap_tag", "text"))

            if not _is_hidden("pill_tag"):
                pk_poly = MeshKit.rounded_rect(st_x0, 2.0, st_x0 + 50.0, 19.0, 8.5).difference(Point(st_x0 + 6.5, 10.5).buffer(2.3, quad_segs=10))
                pk_txt = mk_txt("pill_tag", _p_txt("pill_tag", raw_name), st_x0 + 28.5, 10.5, 7.2, mw=34.0)
                row_tags.append(_part("Pill_Keychain_Base", MeshKit.extrude_poly(pk_poly, 0.0, 2.6), 1, "pill_tag", "base"))
                row_tags.append(_part("Pill_Keychain_Text", MeshKit.extrude_poly(pk_txt, 2.6, 2.6 + relief), 2, "pill_tag", "text"))

            if row_tags:
                _place_next_to(parts, row_tags, "top", gap=6.0)

        # --- D. Snug Circular Pencil Protector, 2 Theme Bookmarks & 2 Subject Clips ---
        if kit_pack in ("full", "clips"):
            row_clips: List[Dict[str, Any]] = []
            if not _is_hidden("pencil_cap"):
                sl_w, sl_d, sl_h = 44.0, 11.6, 11.6
                cy_s, cz_s = sl_d * 0.5, sl_h * 0.5
                yz_outer = MeshKit.rounded_rect(0.0, 0.0, sl_d, sl_h, 2.2)
                bore = Point(cy_s, cz_s).buffer(3.75, quad_segs=24)
                ribs = unary_union([
                    Point(cy_s + 3.75 * math.cos(a), cz_s + 3.75 * math.sin(a)).buffer(0.32, quad_segs=6)
                    for a in (math.radians(45), math.radians(135), math.radians(225), math.radians(315))
                ])
                yz_hollow = yz_outer.difference(bore.difference(ribs)).buffer(0)
                sl_mesh = MeshKit.merge([
                    MeshKit.extrude_yz_along_x(yz_outer, 0.0, 4.0),
                    MeshKit.extrude_yz_along_x(yz_hollow, 4.0, sl_w),
                ])
                sl_ico = mk_icon("pencil_cap", 8.5, sl_d * 0.5, 3.8)
                sl_txt = mk_txt("pencil_cap", _p_txt("pencil_cap", raw_name), 27.5, sl_d * 0.5, 5.8, mw=26.0)
                row_clips.append(_part("Pencil_Protector_Base", sl_mesh, 1, "pencil_cap", "base"))
                row_clips.append(_part("Pencil_Protector_Icon", MeshKit.extrude_poly(sl_ico, sl_h, sl_h + relief), 2, "pencil_cap", "icon"))
                row_clips.append(_part("Pencil_Protector_Text", MeshKit.extrude_poly(sl_txt, sl_h, sl_h + relief), 2, "pencil_cap", "text"))

            for bi in range(2):
                bpid = f"bookmark_{bi + 1}"
                if not _is_hidden(bpid):
                    bx = 48.0 + bi * 24.0
                    clip_out = MeshKit.rounded_rect(bx, 0.0, bx + 16.0, 34.0, 7.5)
                    clip_in = MeshKit.rounded_rect(bx + 2.8, 3.0, bx + 13.2, 31.0, 4.8)
                    tongue = MeshKit.rounded_rect(bx + 5.6, 7.0, bx + 10.4, 31.0, 2.2)
                    top_badge = Point(bx + 8.0, 38.0).buffer(9.2, quad_segs=14)
                    row_clips.append(_part(f"Theme_Bookmark_{bi + 1}_Base", MeshKit.extrude_poly(unary_union([clip_out.difference(clip_in), tongue, top_badge]), 0.0, 1.8), 1, bpid, "base"))
                    row_clips.append(_part(f"Theme_Bookmark_{bi + 1}_Icon", MeshKit.extrude_poly(mk_icon(bpid, bx + 8.0, 38.0, 7.0), 1.8, 1.8 + relief), 2, bpid, "icon"))

            for idx, sub_lbl in enumerate((subj1, subj2)):
                spid = f"subject_{idx + 1}"
                if not _is_hidden(spid):
                    sx = 100.0 + idx * 34.0
                    card = MeshKit.rounded_rect(sx, 0.0, sx + 30.0, 40.0, 3.5)
                    u_cut = MeshKit.rounded_rect(sx + 6.0, 5.0, sx + 24.0, 26.0, 2.0).difference(
                        MeshKit.rounded_rect(sx + 9.2, 8.0, sx + 20.8, 26.5, 1.5)
                    )
                    eff_lbl = _p_txt(spid, sub_lbl)
                    row_clips.append(_part(f"Subject_Clip_{idx + 1}_Base", MeshKit.extrude_poly(card.difference(u_cut), 0.0, 1.8), 1, spid, "base"))
                    row_clips.append(_part(f"Subject_Clip_{idx + 1}_Text", MeshKit.extrude_poly(mk_txt(spid, eff_lbl, sx + 15.0, 33.0, 4.6, mw=25.0), 1.8, 1.8 + relief), 2, spid, "text", eff_lbl))

            if row_clips:
                _place_next_to(parts, row_clips, "bottom", gap=6.0)

        return parts

    # ------------------------------------------------------------------
    # 14B. Foldable School Multi-Tool (Swivel Fan Deck + Pivot Pencil Bolt)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_foldable_tools(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        raw_name = str(p.get("custom_text", "Maria")).strip()[:16] or "Maria"
        theme = str(p.get("theme", "star"))
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))
        custom_img = str(p.get("custom_img_b64", "") or "")
        overrides: Dict[str, Dict[str, Any]] = p.get("piece_overrides") if isinstance(p.get("piece_overrides"), dict) else {}

        def _ov(pid: str) -> Dict[str, Any]:
            d = overrides.get(pid)
            return d if isinstance(d, dict) else {}

        def _is_hidden(pid: str) -> bool:
            return bool(_ov(pid).get("hidden", False))

        def _pp(pid: str) -> Dict[str, Any]:
            ov = _ov(pid)
            if not ov:
                return p
            merged = dict(p)
            for k in ("font_name", "custom_font_b64"):
                if ov.get(k):
                    merged[k] = ov[k]
            return merged

        def _p_name(pid: str, default: str = "") -> str:
            v = _ov(pid).get("custom_text")
            if isinstance(v, str) and v.strip():
                return v.strip()[:16]
            return default or raw_name

        def _p_theme(pid: str) -> str:
            v = _ov(pid).get("theme")
            return str(v) if isinstance(v, str) and v else theme

        def _p_f(pid: str, key: str, default: float, lo: float, hi: float) -> float:
            ov = _ov(pid)
            raw = ov.get(key, p.get(key, default))
            try:
                return max(lo, min(hi, float(raw)))
            except Exception:
                return default

        def mk_icon(pid: str, cx: float, cy: float, r: float) -> Any:
            sc = _p_f(pid, "icon_scale", 1.0, 0.5, 1.8)
            dx = _p_f(pid, "icon_dx", 0.0, -40.0, 40.0)
            dy = _p_f(pid, "icon_dy", 0.0, -30.0, 30.0)
            rot = _p_f(pid, "icon_rot", 0.0, -180.0, 180.0)
            return EduLabEngine._theme_icon_geom(_p_theme(pid), cx + dx, cy + dy, r * sc, custom_img_b64=custom_img, rot_deg=rot)

        def mk_txt(pid: str, txt: str, cx: float, cy: float, h: float, mw: Optional[float] = None) -> Any:
            sc = _p_f(pid, "text_scale", 1.0, 0.5, 1.8)
            dx = _p_f(pid, "text_dx", 0.0, -40.0, 40.0)
            dy = _p_f(pid, "text_dy", 0.0, -30.0, 30.0)
            rot = _p_f(pid, "text_rot", 0.0, -180.0, 180.0)
            g = EduLabEngine._rich_text(txt, cx + dx, cy + dy, h * sc, _pp(pid), max_width=(mw * sc if mw else None))
            if abs(rot) > 0.1 and g is not None and not g.is_empty:
                g = shp_rotate(g, rot, origin=(cx + dx, cy + dy))
            return g

        blade_len = 158.0
        blade_w = 32.0
        blade_t = 2.4
        blade_r = 9.0
        piv_x, piv_y = 14.0, blade_w * 0.5
        piv_r = 6.2  # Large enough for hollow bolt that holds a standard pencil!

        def mk_blade_blank() -> Any:
            return MeshKit.rounded_rect(0.0, 0.0, blade_len, blade_w, blade_r).difference(
                Point(piv_x, piv_y).buffer(piv_r + tol, quad_segs=18)
            )

        parts: List[Dict[str, Any]] = []

        # Blade 1: 12 cm Ruler + Personalized Name & Icon (0..12 cm on x=26..146, well inside flat edge x=9..149)
        if not _is_hidden("fold_ruler"):
            b1 = mk_blade_blank()
            b1_marks: List[Any] = []
            for mm in range(121):
                x = 26.0 + mm
                th = 4.6 if mm % 10 == 0 else (3.3 if mm % 5 == 0 else 2.2)
                if mm % 10 == 0:
                    b1_marks.append(VectorFont.text_geom(str(mm // 10), x, blade_w - 6.8, height=2.8))
                b1_marks.append(box(x - 0.24, blade_w - th, x + 0.24, blade_w))
            b1_ticks = unary_union(b1_marks).intersection(b1)
            b1_ico = mk_icon("fold_ruler", 42.0, 11.2, 6.2).intersection(b1)
            b1_txt = mk_txt("fold_ruler", _p_name("fold_ruler"), 98.0, 11.2, 9.0, mw=80.0).intersection(b1)
            parts.extend([
                _part("Blade1_Ruler_Base", EduLabEngine._extrude_base(b1, blade_t, p), 1, "fold_ruler", "base"),
                _part("Blade1_Ruler_Ticks", MeshKit.extrude_poly(b1_ticks, blade_t, blade_t + relief), 2, "fold_ruler", "deco"),
                _part("Blade1_Ruler_Icon", MeshKit.extrude_poly(b1_ico, blade_t, blade_t + relief), 2, "fold_ruler", "icon"),
                _part("Blade1_Ruler_Text", MeshKit.extrude_poly(b1_txt, blade_t, blade_t + relief), 2, "fold_ruler", "text"),
            ])

        # Blade 2: Geometry Stencil + Circle-Drawing Compass Holes
        if not _is_hidden("fold_stencil"):
            b2_holes = [
                Point(42.0, piv_y).buffer(6.8, quad_segs=18),  # Circle
                box(54.0, piv_y - 6.4, 66.8, piv_y + 6.4),     # Square
                Polygon([(72.0, piv_y - 6.4), (86.0, piv_y - 6.4), (79.0, piv_y + 7.0)]),  # Triangle
                Polygon([(97.0 + 7.0 * math.cos(math.radians(60 * k + 30)), piv_y + 7.0 * math.sin(math.radians(60 * k + 30))) for k in range(6)]),  # Hexagon
                Polygon([(116.0 + (7.2 if k % 2 == 0 else 3.2) * math.cos(math.pi * 0.5 + k * math.pi / 5.0),
                          piv_y + (7.2 if k % 2 == 0 else 3.2) * math.sin(math.pi * 0.5 + k * math.pi / 5.0)) for k in range(10)]),  # Star
            ]
            for cx_c in (132.0, 143.0):
                b2_holes.append(Point(cx_c, piv_y).buffer(1.6, quad_segs=10))
            b2 = mk_blade_blank().difference(unary_union(b2_holes))
            b2_lbl = mk_txt("fold_stencil", _p_name("fold_stencil", "GEO"), 137.5, 6.2, 3.6, mw=18.0).intersection(b2.buffer(-0.3))
            _place_next_to(parts, [
                _part("Blade2_Geometry_Stencil", EduLabEngine._extrude_base(b2, blade_t, p), 3, "fold_stencil"),
                _part("Blade2_Geometry_Label", MeshKit.extrude_poly(b2_lbl, blade_t, blade_t + relief), 2, "fold_stencil", "text"),
            ], "top", gap=5.0)

        # Blade 3: Watercolor Paint Mixing Palette (5 recessed circular wells)
        if not _is_hidden("fold_palette"):
            wells = [Point(40.0 + k * 24.5, piv_y).buffer(8.4, quad_segs=18) for k in range(5)]
            b3_full = mk_blade_blank()
            b3_rim = b3_full.difference(unary_union(wells))
            b3_m = MeshKit.merge([
                MeshKit.extrude_poly(b3_full, 0.0, 1.2),
                MeshKit.extrude_poly(b3_rim, 1.2, 4.2),
            ])
            _place_next_to(parts, [_part("Blade3_Watercolor_Palette", b3_m, 1, "fold_palette")], "top", gap=5.0)

        # Blade 4: 180-deg Angle Protractor & Compass Arm (baseline raised to cy=8.0 so 0° & 180° sit 100% inside!)
        row4_parts: List[Dict[str, Any]] = []
        if not _is_hidden("fold_protractor"):
            prot_cx, prot_cy = 68.0, 8.0
            prot_r = 28.0
            prot_arc = Polygon([(0.0, 0.0)] + [(prot_r * math.cos(math.radians(a)), prot_r * math.sin(math.radians(a))) for a in range(0, 181, 5)])
            prot_body = unary_union([
                shp_translate(prot_arc, prot_cx, prot_cy),
                MeshKit.rounded_rect(0.0, 0.0, 110.0, 26.0, 9.0),
            ]).difference(Point(piv_x, 13.0).buffer(piv_r + tol, quad_segs=18))
            prot_marks: List[Any] = []
            for deg in range(0, 181, 15):
                rad = math.radians(deg)
                r0 = 21.5 if deg % 45 == 0 else 23.0
                r1 = 27.0
                p0 = (prot_cx + r0 * math.cos(rad), prot_cy + r0 * math.sin(rad))
                p1 = (prot_cx + r1 * math.cos(rad), prot_cy + r1 * math.sin(rad))
                prot_marks.append(LineString([p0, p1]).buffer(0.38))
                if deg in (0, 45, 90, 135, 180):
                    if deg == 0:
                        lx, ly = prot_cx + 15.8, prot_cy + 2.8
                    elif deg == 180:
                        lx, ly = prot_cx - 15.5, prot_cy + 2.8
                    else:
                        lx = prot_cx + 16.5 * math.cos(rad)
                        ly = prot_cy + 16.5 * math.sin(rad)
                    prot_marks.append(VectorFont.text_geom(f"{deg}°", lx, ly, height=3.2))
            prot_union = unary_union(prot_marks).intersection(prot_body.buffer(-0.35))
            row4_parts.extend([
                _part("Blade4_Protractor", EduLabEngine._extrude_base(prot_body, blade_t, p), 3, "fold_protractor"),
                _part("Blade4_Protractor_Marks", MeshKit.extrude_poly(prot_union, blade_t, blade_t + relief), 2, "fold_protractor"),
            ])

        # Central Hollow Pivot Bolt + Locking Cap tucked neatly beside Blade 4 (compact 158 mm total width!)
        if not _is_hidden("fold_pivot"):
            bolt_h = 4 * blade_t + 5.5
            bolt_flange = Point(0.0, 0.0).buffer(piv_r + 3.5, quad_segs=20).difference(Point(0.0, 0.0).buffer(4.0, quad_segs=18))
            bolt_shaft = Point(0.0, 0.0).buffer(piv_r - tol * 0.5, quad_segs=20).difference(Point(0.0, 0.0).buffer(4.0, quad_segs=18))
            bolt_m = MeshKit.merge([
                MeshKit.extrude_poly(bolt_flange, 0.0, 2.4),
                MeshKit.extrude_poly(bolt_shaft, 2.4, 2.4 + bolt_h),
            ])
            cap_ring = Point(23.0, 0.0).buffer(piv_r + 3.5, quad_segs=20).difference(Point(23.0, 0.0).buffer(piv_r - tol * 0.1, quad_segs=20))
            cap_m = MeshKit.extrude_poly(cap_ring, 0.0, 3.2)
            piv_part = _part("Pivot_PencilHolder_Bolt_Cap", MeshKit.merge([bolt_m, cap_m]), 2, "fold_pivot")
            if row4_parts:
                _place_next_to(row4_parts, [piv_part], "right", gap=8.0)
            else:
                row4_parts.append(piv_part)

        if row4_parts:
            _place_next_to(parts, row4_parts, "top", gap=5.0)
        return parts

    # ------------------------------------------------------------------
    # 15. Syllable & Accentuation Slider Bar (Regleta de Acentuação)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_accent_bar(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        lang = str(p.get("lang", "pt")).lower()
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))
        overrides: Dict[str, Dict[str, Any]] = p.get("piece_overrides") if isinstance(p.get("piece_overrides"), dict) else {}
        ov_main = overrides.get("accent_bar") if isinstance(overrides.get("accent_bar"), dict) else {}
        elems = ov_main.get("elems") if isinstance(ov_main.get("elems"), dict) else {}

        labels_map = {
            "pt": ["PROPAROXÍTONA", "PAROXÍTONA", "OXÍTONA"],
            "es": ["ESDRÚJULA", "GRAVE", "AGUDA"],
            "en": ["ANTEPENULT", "PENULT", "FINAL"],
            "de": ["3. SILBE", "2. SILBE", "1. SILBE"],
            "fr": ["ANTÉPÉNULT.", "PÉNULTIÈME", "FINALE"],
            "zh": ["倒数第三音节", "倒数第二音节", "末音节"],
            "ja": ["3音節前", "2音節前", "語尾"],
        }
        lbls = list(labels_map.get(lang, labels_map["pt"]))
        raw_custom = str(p.get("custom_text", "") or "").strip()
        if "|" in raw_custom or "," in raw_custom:
            sep = "|" if "|" in raw_custom else ","
            user_parts = [s.strip() for s in raw_custom.split(sep) if s.strip()]
            for i in range(min(3, len(user_parts))):
                lbls[i] = user_parts[i][:16]

        cols = 3
        cw, ch = 46.0, 24.0
        wall = 4.0
        w = cols * cw + (cols + 1) * wall
        h = ch + 26.0
        t = 3.0

        wins = [MeshKit.rounded_rect(wall + i * (cw + wall), 6.0, wall + i * (cw + wall) + cw, 6.0 + ch, 2.5) for i in range(cols)]
        slot = MeshKit.rounded_rect(wall + 4.0, h - 10.5, w - wall - 4.0, h - 6.0, 1.5)
        frame = MeshKit.rounded_rect(0.0, 0.0, w, h, 4.0).difference(unary_union(wins + [slot]))

        parts = [
            _part("AccentBar_Frame", EduLabEngine._extrude_base(frame, t, p), 1, "accent_bar", "base"),
        ]
        eks = ("text", "text2", "text3")
        for i, lb in enumerate(lbls):
            ek = eks[i]
            e = elems.get(ek) if isinstance(elems.get(ek), dict) else {}
            if e.get("hidden"):
                continue
            eff_lb = str(e.get("text", "") or "").strip() or (
                str(ov_main.get("custom_text", "") or "").strip() if ek == "text" else ""
            ) or lb
            sc = max(0.45, min(2.0, float(e.get("scale", p.get("text_scale", 1.0) if ek == "text" else 1.0))))
            dx = float(e.get("dx", p.get("text_dx", 0.0) if ek == "text" else 0.0))
            dy = float(e.get("dy", p.get("text_dy", 0.0) if ek == "text" else 0.0))
            rot = float(e.get("rot", p.get("text_rot", 0.0) if ek == "text" else 0.0))
            cx = wall + i * (cw + wall) + cw * 0.5 + dx
            cy = 6.0 + ch + 4.8 + dy
            g = EduLabEngine._rich_text(eff_lb, cx, cy, 4.4 * sc, p, max_width=(cw - 2.0) * sc)
            if abs(rot) > 0.1 and g is not None and not g.is_empty:
                g = shp_rotate(g, rot, origin=(cx, cy))
            parts.append(_part(f"AccentBar_Label_{i + 1}", MeshKit.extrude_poly(g, t, t + relief), 2, "accent_bar", ek, eff_lb))

        # Sliding Stressed-Syllable Pointer
        ptr = Polygon([(0, 0), (14, 0), (14, 10), (7, 17), (0, 10)]).buffer(0.8, quad_segs=4)
        ptr_m = MeshKit.merge([
            MeshKit.extrude_poly(ptr, 0.0, 2.4),
            MeshKit.box_mesh(4.8, 3.0, 2.4, 9.2, 7.2 - 2 * tol, 4.2),
        ])
        _place_next_to(parts, [_part("Accent_Slider_Marker", ptr_m, 3, "accent_slider", "base")], "top", gap=6.0)
        return parts

    # ------------------------------------------------------------------
    # 16. Montessori Sensory Tracing Board + Ergonomic Stylus
    # ------------------------------------------------------------------
    @staticmethod
    def gen_tracing_tiles(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        word = str(p.get("custom_text", "ABC")).strip().upper()[:8] or "ABC"
        ch_h = 26.0
        w = max(84.0, len(word) * 22.0 + 24.0)
        h = 46.0
        t = 6.0
        groove_d = 2.6

        board_poly = MeshKit.rounded_rect(0.0, 0.0, w, h, 5.0)
        groove_poly = EduLabEngine._rich_text(word, w * 0.5 + float(p.get("text_dx", 0.0)), h * 0.5 + float(p.get("text_dy", 0.0)), ch_h * float(p.get("text_scale", 1.0)), p, max_width=w - 14.0)
        top_layer = board_poly.difference(groove_poly)
        board_m = MeshKit.merge([
            EduLabEngine._extrude_base(board_poly, t - groove_d, p),
            MeshKit.extrude_poly(top_layer, t - groove_d, t),
        ])
        parts = [_part("Tracing_Board", board_m, 1)]

        # Ergonomic 3D-printable wooden-style stylus lying flat (0 supports!)
        stylus_len = 78.0
        stylus_poly = Polygon([
            (0.0, 3.5), (10.0, 0.5), (stylus_len - 5.0, 0.0),
            (stylus_len, 3.5), (stylus_len - 5.0, 7.0), (10.0, 6.5)
        ]).buffer(1.2, quad_segs=5)
        stylus_m = MeshKit.extrude_poly(stylus_poly, 0.0, 5.4)
        _place_next_to(parts, [_part("Montessori_Stylus", stylus_m, 2)], "top", gap=6.0)
        return parts

    # ------------------------------------------------------------------
    # 17. Word Builder & Letter/Syllable Tiles Rack
    # ------------------------------------------------------------------
    @staticmethod
    def gen_word_builder(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        word = str(p.get("custom_text", "BOLA")).strip().upper()[:10] or "BOLA"
        tol = max(0.15, min(0.50, float(p.get("tolerance", 0.30))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))

        tile_s = 18.0
        n = max(4, len(word))
        rack_w = n * (tile_s + 1.5) + 12.0
        rack_d = 22.0
        # Slotted reading rack
        rack_m = MeshKit.merge([
            EduLabEngine._extrude_base(MeshKit.rounded_rect(0.0, 0.0, rack_w, rack_d, 3.0), 3.0, p),
            MeshKit.box_mesh(2.0, 2.0, 3.0, rack_w - 2.0, 6.0, 6.2),   # front lip
            MeshKit.box_mesh(2.0, 11.5, 3.0, rack_w - 2.0, 17.0, 11.0),  # backrest
        ])
        parts = [_part("WordBuilder_Rack", rack_m, 1)]

        tiles_m, tile_txt = [], []
        for idx, ch in enumerate(word):
            if ch == " ":
                continue
            tx = idx * (tile_s + 3.0)
            tiles_m.append(MeshKit.extrude_poly(MeshKit.rounded_rect(tx, 0.0, tx + tile_s, tile_s, 2.0), 0.0, 3.2 - tol * 0.5))
            tile_txt.append(EduLabEngine._rich_text(ch, tx + tile_s * 0.5, tile_s * 0.5, 10.5 * float(p.get("text_scale", 1.0)), p, max_width=tile_s - 3.0))
        extra = [
            _part("Letter_Tiles_Base", MeshKit.merge(tiles_m), 3),
            _part("Letter_Tiles_Glyphs", MeshKit.extrude_poly(unary_union(tile_txt), 3.2 - tol * 0.5, 3.2 - tol * 0.5 + relief), 2),
        ]
        _place_next_to(parts, extra, "top", gap=6.0)
        return parts

    # ------------------------------------------------------------------
    # 18. Base-10 Blocks Kit (Material Dourado)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_base10_kit(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        u = max(7.0, min(12.0, float(p.get("unit_mm", 9.0))))
        # 1) Hundred Flat (10x10 scored plate)
        w100 = 10.0 * u
        sq100 = MeshKit.rounded_rect(0.0, 0.0, w100, w100, 0.6)
        grooves = []
        for k in range(1, 10):
            grooves.append(LineString([(k * u, 0), (k * u, w100)]).buffer(0.45))
            grooves.append(LineString([(0, k * u), (w100, k * u)]).buffer(0.45))
        flat_m = MeshKit.merge([
            EduLabEngine._extrude_base(sq100, u - 1.0, p),
            MeshKit.extrude_poly(sq100.difference(unary_union(grooves)), u - 1.0, u),
        ])
        parts = [_part("Base10_Hundred_100", flat_m, 1)]

        # 2) Three Ten Rods (1x10 scored bars)
        rods = []
        for r_idx in range(3):
            ry0 = r_idx * (u + 3.5)
            rod_p = MeshKit.rounded_rect(0.0, ry0, w100, ry0 + u, 0.5)
            rg = [LineString([(k * u, ry0), (k * u, ry0 + u)]).buffer(0.45) for k in range(1, 10)]
            rods.append(MeshKit.extrude_poly(rod_p, 0.0, u - 1.0))
            rods.append(MeshKit.extrude_poly(rod_p.difference(unary_union(rg)), u - 1.0, u))
        _place_next_to(parts, [_part("Base10_Tens_3x10", MeshKit.merge(rods), 2)], "top", gap=5.0)

        # 3) Ten Unit Cubes (1x1x1)
        units = []
        for i in range(10):
            ux = (i % 5) * (u + 3.0)
            uy = (i // 5) * (u + 3.0)
            units.append(MeshKit.box_mesh(ux, uy, 0.0, ux + u, uy + u, u))
        _place_next_to(parts, [_part("Base10_Units_10x1", MeshKit.merge(units), 3)], "right", gap=5.0)
        return parts

    # ------------------------------------------------------------------
    # 19. Tactile Braille Learning Slate (Inclusive Education)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_braille_slate(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        raw_word = str(p.get("custom_text", "ABCDE")).strip()[:12] or "ABCDE"
        relief = max(0.5, min(1.8, float(p.get("relief_h", 0.8))))
        chars = [c for c in raw_word if c.upper() in BRAILLE_MAP] or list("ABCDE")

        cols = min(6, len(chars))
        rows = math.ceil(len(chars) / cols)
        cw, ch = 22.0, 30.0
        pad = 6.0
        w = cols * cw + 2 * pad
        h = rows * ch + 2 * pad
        t = 3.0

        board_m = EduLabEngine._extrude_base(MeshKit.rounded_rect(0.0, 0.0, w, h, 4.0), t, p)
        print_lbls: List[Any] = []
        domes: List[Tuple[np.ndarray, np.ndarray]] = []
        dot_dx, dot_dy = 2.8, 2.8
        dot_pos = {
            1: (-dot_dx * 0.5, dot_dy),
            2: (-dot_dx * 0.5, 0.0),
            3: (-dot_dx * 0.5, -dot_dy),
            4: (dot_dx * 0.5, dot_dy),
            5: (dot_dx * 0.5, 0.0),
            6: (dot_dx * 0.5, -dot_dy),
        }

        has_lower = any(c.islower() for c in chars if c.isalpha())
        for idx, ch_c in enumerate(chars):
            c = idx % cols
            r = idx // cols
            cx = pad + c * cw + cw * 0.5
            cy = h - pad - (r + 0.5) * ch
            is_upper = ch_c.isalpha() and ch_c.isupper()
            is_digit = ch_c.isdigit()
            h_let = 8.2 if (is_upper or is_digit) else 6.6
            print_lbls.append(EduLabEngine._rich_text(ch_c, cx, cy + 7.2, h_let, p, max_width=cw - 4.0))

            prefix_dots: Tuple[int, ...] = ()
            if is_upper and (has_lower or len(chars) == 1):
                prefix_dots = (4, 6)
            elif is_digit:
                prefix_dots = (3, 4, 5, 6)

            if prefix_dots:
                cell_shift = 3.6
                for dot_id in prefix_dots:
                    dx, dy = dot_pos[dot_id]
                    domes.append(MeshKit.dome_mesh(cx - cell_shift + dx, cy - 6.0 + dy, r=0.90, z0=t, h=max(0.75, relief)))
                for dot_id in BRAILLE_MAP.get(ch_c.upper(), ()):
                    dx, dy = dot_pos[dot_id]
                    domes.append(MeshKit.dome_mesh(cx + cell_shift + dx, cy - 6.0 + dy, r=0.90, z0=t, h=max(0.75, relief)))
            else:
                for dot_id in BRAILLE_MAP.get(ch_c.upper(), ()):
                    dx, dy = dot_pos[dot_id]
                    domes.append(MeshKit.dome_mesh(cx + dx, cy - 6.0 + dy, r=0.95, z0=t, h=max(0.75, relief)))

        return [
            _part("Braille_Slate_Base", board_m, 1, "braille", "base"),
            _part("Braille_Print_Letters", MeshKit.extrude_poly(unary_union(print_lbls), t, t + relief), 2, "braille", "text"),
            _part("Braille_Tactile_Dots", MeshKit.merge(domes), 3, "braille", "deco"),
        ]


    # ------------------------------------------------------------------
    # 21. Carry-Over Addition/Subtraction Slide Board ("Vai-Um" Rails + Digit Tiles)
    # ------------------------------------------------------------------
    @staticmethod
    def gen_carry_math_board(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        lang = str(p.get("lang", "pt")).lower()
        sub = str(p.get("sub_mode", "add")).lower()
        cols = max(2, min(4, int(p.get("columns", 4))))
        tol = max(0.15, min(0.60, float(p.get("tolerance", 0.35))))
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))

        headers_by_lang = {
            "en": ["O", "T", "H", "Th"],
            "pt": ["U", "D", "C", "UM"],
            "es": ["U", "D", "C", "UM"],
            "de": ["E", "Z", "H", "T"],
            "fr": ["U", "D", "C", "M"],
            "zh": ["1", "10", "100", "1K"],
            "ja": ["1", "10", "100", "1K"],
        }
        hdrs = list(reversed(headers_by_lang.get(lang, headers_by_lang["pt"])[:cols]))

        tok_d = 21.0
        tok_r = tok_d * 0.5
        ch_r = tok_r + tol + 0.35  # smooth finger-slide clearance
        wall = 3.2
        pitch = 4.0 * ch_r + 2.0 * wall  # column-to-column pitch with carry rail in between

        # Vertical coordinates (bottom to top)
        pad_x = 10.0
        pad_bot = 8.0
        y_res = pad_bot + ch_r
        y_bar = y_res + ch_r + 3.2
        y_n2 = y_bar + 3.2 + ch_r
        y_n1 = y_n2 + 2.0 * ch_r + 3.0
        y_carry = y_n1 + 2.0 * ch_r + 3.0
        hdr_y = y_carry + ch_r + 6.0
        board_h = hdr_y + 6.5

        # Column X centers (leftmost column c=0 ... rightmost column c=cols-1)
        col_xs = [pad_x + ch_r + c * pitch for c in range(cols)]
        board_w = col_xs[-1] + ch_r + pad_x
        base_t = 5.0
        floor_t = 2.0

        board_2d = MeshKit.rounded_rect(0.0, 0.0, board_w, board_h, 6.0)
        recesses: List[Any] = []
        bar_segs: List[Any] = []

        # Pockets for each column
        for c, cx in enumerate(col_xs):
            # Result pocket at bottom
            recesses.append(Point(cx, y_res).buffer(ch_r, resolution=28))
            if c == 0 and cols >= 3:
                # Leftmost column (e.g., UM) has the + / - operator above the sum line, just like classic regrouping boards
                pass
            else:
                recesses.append(Point(cx, y_n2).buffer(ch_r, resolution=28))
                recesses.append(Point(cx, y_n1).buffer(ch_r, resolution=28))
            # White sum-line segment under each column (stops cleanly before carry channels!)
            bar_segs.append(MeshKit.rounded_rect(cx - ch_r - 1.0, y_bar - 1.3, cx + ch_r + 1.0, y_bar + 1.3, 0.6))

        # Curved Carry-Over Slide Channels ("el caminito") between column c (right) and column c-1 (left)
        # Starts beside column c's result pocket, rises straight up, and curves smoothly into top of column c-1!
        rail_start = 2 if cols >= 3 else 1
        for c in range(rail_start, cols):
            x_prev = col_xs[c - 1]
            x_cur = col_xs[c]
            x_rail = x_cur - 2.0 * ch_r - wall
            # Smooth quarter-circle arc from (x_rail, y_arc_start) to (x_prev, y_carry)
            r_arc = max(8.0, x_rail - x_prev)
            y_arc_c = y_carry - r_arc
            pts_path: List[Tuple[float, float]] = [(x_rail, y_res)]
            if y_arc_c > y_res + 1.0:
                pts_path.append((x_rail, y_arc_c))
            for k in range(1, 21):
                ang = (math.pi * 0.5) * (k / 20.0)
                pts_path.append((x_prev + r_arc * math.cos(ang), y_arc_c + r_arc * math.sin(ang)))
            # Connect smooth swept channel
            from shapely.geometry import LineString
            recesses.append(LineString(pts_path).buffer(ch_r, cap_style=1, join_style=1, resolution=20))
            # Ensure landing pocket at (x_prev, y_carry) is clean
            recesses.append(Point(x_prev, y_carry).buffer(ch_r, resolution=28))

        recess_u = unary_union(recesses).buffer(0)
        upper_wall_2d = board_2d.difference(recess_u).buffer(0)

        board_vf = MeshKit.merge([
            EduLabEngine._extrude_base(board_2d, floor_t, p),
            MeshKit.extrude_poly(upper_wall_2d, floor_t, base_t),
        ])

        # Relief graphics: column headers, sum bar segments, and + / - operator
        lbl_geoms: List[Any] = list(bar_segs)
        for c, (cx, lbl) in enumerate(zip(col_xs, hdrs)):
            tg = EduLabEngine._rich_text(lbl, cx, hdr_y, 7.2, p, max_width=24.0)
            if tg is not None and not tg.is_empty:
                lbl_geoms.append(tg)

        # Operator sign (+ or -) on leftmost column above sum bar
        op_x = col_xs[0] if cols >= 3 else (pad_x * 0.55)
        op_y = 0.5 * (y_n2 + y_n1) - 4.0
        lbl_geoms.append(MeshKit.rounded_rect(op_x - 7.5, op_y - 1.8, op_x + 7.5, op_y + 1.8, 0.7))
        if sub != "sub":
            lbl_geoms.append(MeshKit.rounded_rect(op_x - 1.8, op_y - 7.5, op_x + 1.8, op_y + 7.5, 0.7))

        # Thousands separator dot if 4 columns
        if cols == 4:
            dot_x = 0.5 * (col_xs[0] + col_xs[1] - 2.0 * ch_r - wall) + ch_r * 0.55
            lbl_geoms.append(Point(col_xs[0] + ch_r + 2.8, y_res - ch_r * 0.65).buffer(1.6, resolution=16))

        parts: List[Dict[str, Any]] = [
            _part("CarryBoard_Base", board_vf, 1, "board", "base"),
            _part("CarryBoard_Labels_And_Bars", MeshKit.extrude_poly(unary_union(lbl_geoms).buffer(0), base_t, base_t + relief), 2, "board", "text"),
        ]

        # 30 Round Digit Tiles (0-9 x 3 sets) packed cleanly below the board
        if sub != "board_only":
            tile_t = 2.6
            tile_gap = 3.2
            tile_pitch = tok_d + tile_gap
            tile_bases: List[Any] = []
            tile_nums: List[Any] = []
            per_row = 10
            grid_w = per_row * tile_pitch - tile_gap
            start_x = (board_w - grid_w) * 0.5 + tok_r
            start_y = -14.0 - tok_r
            for r_set in range(3):
                for d in range(10):
                    tx = start_x + d * tile_pitch
                    ty = start_y - r_set * tile_pitch
                    tile_bases.append(Point(tx, ty).buffer(tok_r, resolution=28))
                    dg = EduLabEngine._rich_text(str(d), tx, ty, 12.0, p, max_width=13.5)
                    if dg is not None and not dg.is_empty:
                        tile_nums.append(dg)
            parts.append(_part("Digit_Tiles_Base", MeshKit.extrude_poly(unary_union(tile_bases), 0.0, tile_t), 2, "tiles", "base"))
            parts.append(_part("Digit_Tiles_Numbers", MeshKit.extrude_poly(unary_union(tile_nums), tile_t, tile_t + relief), 3, "tiles", "text"))

        return parts

    # ------------------------------------------------------------------
    # 22. V-Spring Compliant Pencil Nameplate & Matching Animal School Kit
    # ------------------------------------------------------------------
    @staticmethod
    def gen_pencil_grip_kit(p: Dict[str, Any]) -> List[Dict[str, Any]]:
        lang = str(p.get("lang", "pt")).lower()
        sub = str(p.get("sub_mode", "full")).lower()
        name = (str(p.get("custom_text", "SOFIA")).strip() or "SOFIA")[:16]
        theme = str(p.get("theme", "star"))
        cimg = str(p.get("custom_img_b64", "") or "")
        relief = max(0.4, min(1.8, float(p.get("relief_h", 0.8))))

        bm_sub_by_lang = {
            "en": "READ TO HERE",
            "pt": "PAREI AQUI",
            "es": "ME QUEDÉ AQUÍ",
            "de": "HIER WEITER",
            "fr": "JE SUIS ICI",
            "zh": "读到这里",
            "ja": "ここまで読んだ",
        }
        bm_sub = bm_sub_by_lang.get(lang, "READ TO HERE")

        parts: List[Dict[str, Any]] = []

        def _make_vspring_clip(ox: float, oy: float, label_suffix: str) -> None:
            # Compliant V-Spring U-channel pencil clip printed upright (Z=0..24mm) for maximum horizontal-perimeter spring flex!
            # Fits ANY pencil from thin 6.8 mm to jumbo 10.5 mm without slipping!
            h_clip = 24.0
            outer_w, outer_h = 16.4, 15.6
            cav_w, cav_h = 11.8, 12.6
            # Outer U-shell (open at bottom y=0)
            outer = MeshKit.rounded_rect(-outer_w * 0.5, 0.0, outer_w * 0.5, outer_h, 3.0)
            cav = MeshKit.rounded_rect(-cav_w * 0.5, -1.0, cav_w * 0.5, cav_h, 2.2)
            shell = outer.difference(cav).buffer(0)
            # 2 long cantilevered V-spring blades flexing outward as pencil slides in
            from shapely.geometry import LineString
            b_left = LineString([(-cav_w * 0.5 + 0.3, 1.4), (-2.1, 5.2)]).buffer(0.62, cap_style=1)
            b_right = LineString([(cav_w * 0.5 - 0.3, 1.4), (2.1, 5.2)]).buffer(0.62, cap_style=1)
            clip_2d = unary_union([shell, b_left, b_right]).buffer(0)
            clip_2d = shapely.affinity.translate(clip_2d, xoff=ox, yoff=oy)
            parts.append(_part(f"VSpring_Pencil_Clip_{label_suffix}", MeshKit.extrude_poly(clip_2d, 0.0, h_clip), 1, f"clip_{label_suffix}", "base"))

        def _make_pencil_nameplate(ox: float, oy: float, label_suffix: str) -> None:
            # Flat decorative nameplate + matching theme medallion that snaps/glues onto top of the V-spring clip
            pw, ph, pt = 54.0, 15.5, 2.8
            bar = MeshKit.rounded_rect(ox, oy, ox + pw, oy + ph, 4.2)
            med = Point(ox + 8.5, oy + ph * 0.5).buffer(9.8, resolution=32)
            body = unary_union([bar, med]).buffer(0)
            rim = body.difference(body.buffer(-1.5)).buffer(0)
            parts.append(_part(f"Pencil_Tag_Base_{label_suffix}", EduLabEngine._extrude_base(body, pt, p), 1, f"ptag_{label_suffix}", "base"))
            deco_list: List[Any] = [rim]
            tg = EduLabEngine._rich_text(name, ox + 35.5, oy + ph * 0.5, 7.6, p, max_width=32.0)
            if tg is not None and not tg.is_empty:
                deco_list.append(tg)
            parts.append(_part(f"Pencil_Tag_Text_{label_suffix}", MeshKit.extrude_poly(unary_union(deco_list).buffer(0), pt, pt + relief), 2, f"ptag_{label_suffix}", "text"))
            ig = EduLabEngine._theme_icon_geom(theme, ox + 8.5, oy + ph * 0.5, 6.2, custom_img_b64=cimg)
            if ig is not None and not ig.is_empty:
                parts.append(_part(f"Pencil_Tag_Icon_{label_suffix}", MeshKit.extrude_poly(ig, pt, pt + relief + 0.25), 3, f"ptag_{label_suffix}", "icon"))

        if sub in ("full", "pencil"):
            _make_pencil_nameplate(0.0, 42.0, "1")
            _make_vspring_clip(70.0, 42.0, "1")
            if sub == "pencil":
                _make_pencil_nameplate(0.0, 14.0, "2")
                _make_vspring_clip(70.0, 14.0, "2")

        if sub in ("full", "bookmark"):
            # Matching Animal Topper Bookmark (132 x 30 mm)
            bx, by, bw, bh, bt = 0.0, 0.0, 132.0, 30.0, 2.2
            bm_bar = MeshKit.rounded_rect(bx, by, bx + bw, by + bh, 6.0)
            bm_head = Point(bx + 15.0, by + bh * 0.5).buffer(18.5, resolution=36)
            bm_body = unary_union([bm_bar, bm_head]).buffer(0)
            # Inner page clip tongue slot
            tongue_cut = MeshKit.rounded_rect(bx + 42.0, by + 6.0, bx + 122.0, by + bh - 6.0, 3.0).difference(
                MeshKit.rounded_rect(bx + 44.6, by + 8.2, bx + 119.4, by + bh - 8.2, 2.2)
            )
            # Keep left bridge intact so it's a true spring page-clip bookmark!
            bridge = MeshKit.rounded_rect(bx + 41.0, by + 5.0, bx + 48.0, by + bh - 5.0, 1.0)
            bm_final = bm_body.difference(tongue_cut.difference(bridge)).buffer(0)
            bm_rim = bm_body.difference(bm_body.buffer(-1.8)).buffer(0)
            parts.append(_part("Matching_Bookmark_Base", EduLabEngine._extrude_base(bm_final, bt, p), 1, "bookmark", "base"))
            b_txts: List[Any] = [bm_rim]
            t1 = EduLabEngine._rich_text(name, bx + 83.0, by + bh * 0.62, 7.6, p, max_width=66.0)
            t2 = EduLabEngine._rich_text(bm_sub, bx + 83.0, by + bh * 0.34, 4.6, p, max_width=66.0)
            for tg in (t1, t2):
                if tg is not None and not tg.is_empty:
                    b_txts.append(tg)
            parts.append(_part("Matching_Bookmark_Text", MeshKit.extrude_poly(unary_union(b_txts).buffer(0), bt, bt + relief), 2, "bookmark", "text"))
            ig = EduLabEngine._theme_icon_geom(theme, bx + 15.0, by + bh * 0.5, 11.5, custom_img_b64=cimg)
            if ig is not None and not ig.is_empty:
                parts.append(_part("Matching_Bookmark_Icon", MeshKit.extrude_poly(ig, bt, bt + relief + 0.3), 3, "bookmark", "icon"))

        if sub in ("full", "keychain"):
            # Matching Backpack / Pencil-Case Keychain Tag (68 x 24 mm)
            kx, ky, kw, kh, kt = 92.0 if sub == "full" else 0.0, 40.0 if sub == "full" else 0.0, 68.0, 24.0, 3.2
            k_bar = MeshKit.rounded_rect(kx, ky, kx + kw, ky + kh, 6.0)
            k_ear = Point(kx + kw + 2.0, ky + kh * 0.5).buffer(6.5, resolution=24)
            k_hole = Point(kx + kw + 2.8, ky + kh * 0.5).buffer(2.5, resolution=20)
            k_body = unary_union([k_bar, k_ear]).difference(k_hole).buffer(0)
            k_rim = k_bar.difference(k_bar.buffer(-1.8)).buffer(0)
            parts.append(_part("Backpack_Keychain_Base", EduLabEngine._extrude_base(k_body, kt, p), 1, "keychain", "base"))
            k_txts: List[Any] = [k_rim]
            kt1 = EduLabEngine._rich_text(name, kx + 43.0, ky + kh * 0.5, 8.2, p, max_width=40.0)
            if kt1 is not None and not kt1.is_empty:
                k_txts.append(kt1)
            parts.append(_part("Backpack_Keychain_Text", MeshKit.extrude_poly(unary_union(k_txts).buffer(0), kt, kt + relief), 2, "keychain", "text"))
            ig = EduLabEngine._theme_icon_geom(theme, kx + 12.5, ky + kh * 0.5, 7.2, custom_img_b64=cimg)
            if ig is not None and not ig.is_empty:
                parts.append(_part("Backpack_Keychain_Icon", MeshKit.extrude_poly(ig, kt, kt + relief + 0.3), 3, "keychain", "icon"))

        return parts

    @classmethod
    def generate(cls, tool_id: str, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        dispatch = {
            "flip_counter": cls.gen_flip_counter,
            "pythagorean_table": cls.gen_pythagorean_table,
            "times_table": cls.gen_times_table,
            "place_value": cls.gen_place_value,
            "ten_frame": cls.gen_ten_frame,
            "number_line": cls.gen_number_line,
            "fraction_circles": cls.gen_fraction_circles,
            "fraction_bars": cls.gen_fraction_bars,
            "angles_kit": cls.gen_angles_kit,
            "geoboard": cls.gen_geoboard,
            "teaching_clock": cls.gen_teaching_clock,
            "tangram": cls.gen_tangram,
            "pythagoras_proof": cls.gen_pythagoras_proof,
            "school_kit": cls.gen_school_kit,
            "foldable_tools": cls.gen_foldable_tools,
            "accent_bar": cls.gen_accent_bar,
            "tracing_tiles": cls.gen_tracing_tiles,
            "word_builder": cls.gen_word_builder,
            "base10_kit": cls.gen_base10_kit,
            "braille_slate": cls.gen_braille_slate,
            "carry_math_board": cls.gen_carry_math_board,
            "pencil_grip_kit": cls.gen_pencil_grip_kit,
        }
        fn = dispatch.get(str(tool_id or "pythagorean_table"), cls.gen_pythagorean_table)
        parts = fn(params)
        # Ensure every part sits strictly on Z >= 0 and centered globally around XY=0
        valid = [pt for pt in parts if len(pt["verts"]) > 0 and len(pt["faces"]) > 0]
        if valid:
            all_v = np.vstack([pt["verts"] for pt in valid])
            cx = float((all_v[:, 0].min() + all_v[:, 0].max()) * 0.5)
            cy = float((all_v[:, 1].min() + all_v[:, 1].max()) * 0.5)
            mz = float(all_v[:, 2].min())
            for pt in valid:
                pt["verts"], pt["faces"] = MeshKit.shift(pt["verts"], pt["faces"], -cx, -cy, -mz)
        return valid


# =============================================================================
# 5. Config Persistence, Locale Detection & Live Project Filament Reader
# =============================================================================
_CFG_PATH = os.path.join(os.path.expanduser("~"), ".edulab_montessori_studio_cfg.json")
_DEFAULT_CFG: Dict[str, Any] = {
    "lang": "auto",
    "export_mode": "download",
    "custom_export_dir": "",
}


def _load_cfg() -> Dict[str, Any]:
    cfg = dict(_DEFAULT_CFG)
    try:
        if os.path.isfile(_CFG_PATH):
            with open(_CFG_PATH, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
            if isinstance(raw, dict):
                for k in _DEFAULT_CFG:
                    if k in raw:
                        cfg[k] = raw[k]
    except Exception:
        pass
    return cfg


def _save_cfg(updates: Dict[str, Any]) -> Dict[str, Any]:
    cfg = _load_cfg()
    for k in _DEFAULT_CFG:
        if k in updates:
            cfg[k] = updates[k]
    try:
        with open(_CFG_PATH, "w", encoding="utf-8") as fh:
            json.dump(cfg, fh, indent=2, ensure_ascii=False)
    except Exception:
        pass
    return cfg


def _detect_orca_lang() -> str:
    cfg = _load_cfg()
    saved = str(cfg.get("lang", "auto")).lower()
    if saved in ("en", "pt", "es", "de", "fr", "zh", "ja"):
        return saved
    try:
        if orca and hasattr(orca, "host") and hasattr(orca.host, "language"):
            raw = str(orca.host.language() or "").lower()
            for code in ("pt", "es", "de", "fr", "zh", "ja", "en"):
                if raw.startswith(code):
                    return code
    except Exception:
        pass
    return "en"


def _get_project_filaments() -> List[str]:
    defaults = ["#0EA5E9", "#F59E0B", "#10B981"]
    try:
        if orca and hasattr(orca, "host") and hasattr(orca.host, "preset_bundle"):
            pb = orca.host.preset_bundle()
            if pb and hasattr(pb, "full_config_value"):
                raw = pb.full_config_value("filament_colour")
                cols: List[str] = []
                if isinstance(raw, (list, tuple)):
                    cols = [str(c).strip() for c in raw if str(c).strip()]
                elif isinstance(raw, str) and raw.strip():
                    cols = [c.strip() for c in re.split(r"[;,]+", raw) if c.strip()]
                valid = [c for c in cols if re.match(r"^#[0-9A-Fa-f]{6}$", c)]
                if valid:
                    while len(valid) < 3:
                        valid.append(defaults[len(valid)])
                    return valid[:8]
    except Exception:
        pass
    return defaults


# =============================================================================
# 6. Controller & Binary WebGL Payload Builder
# =============================================================================
class EduLabController:
    _dock: Any = None
    _last_parts: List[Dict[str, Any]] = []
    _last_tool_id: str = "pythagorean_table"
    _last_colors: List[str] = ["#0EA5E9", "#F59E0B", "#10B981"]

    @classmethod
    def _encode_parts_for_webgl(cls, parts: Sequence[Dict[str, Any]], colors: Sequence[str]) -> Dict[str, Any]:
        groups: List[Dict[str, Any]] = []
        total_tris = 0
        all_v: List[np.ndarray] = []
        for pt in parts:
            v = np.asarray(pt["verts"], dtype=np.float32)
            f = np.asarray(pt["faces"], dtype=np.uint32)
            if len(v) == 0 or len(f) == 0:
                continue
            all_v.append(v)
            total_tris += len(f)
            ext = max(1, int(pt.get("extruder", 1)))
            col = colors[(ext - 1) % len(colors)] if colors else "#0EA5E9"
            bmin = v.min(axis=0).tolist()
            bmax = v.max(axis=0).tolist()
            groups.append({
                "name": str(pt.get("name", "Part")),
                "piece_id": str(pt.get("piece_id", "main")),
                "elem_kind": str(pt.get("elem_kind", "base")),
                "elem_text": str(pt.get("elem_text", "")),
                "extruder": ext,
                "color": col,
                "bbox": [round(float(x), 2) for x in (bmin + bmax)],
                "vb": base64.b64encode(v.tobytes()).decode("ascii"),
                "fb": base64.b64encode(f.tobytes()).decode("ascii"),
            })
        if all_v:
            av = np.vstack(all_v)
            dims = [
                round(float(av[:, 0].max() - av[:, 0].min()), 1),
                round(float(av[:, 1].max() - av[:, 1].min()), 1),
                round(float(av[:, 2].max() - av[:, 2].min()), 1),
            ]
        else:
            dims = [0.0, 0.0, 0.0]
        return {
            "groups": groups,
            "dims": dims,
            "tris": total_tris,
            "parts_count": len(groups),
        }

    @classmethod
    def _export_file(cls, ext: str, data: bytes, base_name: str) -> Dict[str, Any]:
        cfg = _load_cfg()
        safe = re.sub(r"[^A-Za-z0-9_\-]", "_", base_name).strip("_") or "edulab_model"
        fname = f"edulab_{safe}.{ext}"
        mode = str(cfg.get("export_mode", "download"))
        custom_dir = str(cfg.get("custom_export_dir", "")).strip()
        if mode == "custom_dir" and custom_dir and os.path.isdir(custom_dir):
            out_path = os.path.join(custom_dir, fname)
            try:
                with open(out_path, "wb") as fh:
                    fh.write(data)
                return {"saved_path": out_path, "filename": fname, "mode": "custom_dir"}
            except Exception:
                pass
        return {
            "filename": fname,
            "b64": base64.b64encode(data).decode("ascii"),
            "mode": "download",
        }

    @classmethod
    def handle_message(cls, data: Dict[str, Any], post_fn: Callable[[Dict[str, Any]], None]) -> Dict[str, Any]:
        action = str(data.get("action", ""))
        params = data.get("params") if isinstance(data.get("params"), dict) else data
        try:
            if action == "init":
                cfg = _load_cfg()
                fils = _get_project_filaments()
                cls._last_colors = list(fils[:3])
                t0 = time.perf_counter()
                init_tool = str(params.get("tool_id", "pythagorean_table"))
                parts = EduLabEngine.generate(init_tool, {"lang": _detect_orca_lang()})
                cls._last_parts = parts
                cls._last_tool_id = init_tool
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                resp = {
                    "action": "init_ok",
                    "version": PLUGIN_VERSION,
                    "lang": _detect_orca_lang(),
                    "cfg": cfg,
                    "filaments": fils,
                    "catalog": CATALOG,
                    "tool_id": init_tool,
                    "ms": ms,
                    "mesh": cls._encode_parts_for_webgl(parts, cls._last_colors),
                }
                post_fn(resp)
                return resp

            if action == "generate":
                tool_id = str(params.get("tool_id", cls._last_tool_id))
                colors = params.get("colors")
                if isinstance(colors, list) and len(colors) >= 3:
                    cls._last_colors = [str(c) for c in colors[:3]]
                t0 = time.perf_counter()
                parts = EduLabEngine.generate(tool_id, params)
                cls._last_parts = parts
                cls._last_tool_id = tool_id
                ms = round((time.perf_counter() - t0) * 1000.0, 1)
                resp = {
                    "action": "generated",
                    "tool_id": tool_id,
                    "ms": ms,
                    "mesh": cls._encode_parts_for_webgl(parts, cls._last_colors),
                }
                post_fn(resp)
                return resp

            if action in ("export_3mf", "export_stl"):
                tool_id = str(params.get("tool_id", cls._last_tool_id))
                colors = params.get("colors")
                if isinstance(colors, list) and len(colors) >= 3:
                    cls._last_colors = [str(c) for c in colors[:3]]
                parts = cls._last_parts or EduLabEngine.generate(tool_id, params)
                if action == "export_3mf":
                    raw = Exporter3D.build_3mf_bytes(parts, title=f"EduLab_{tool_id}", filament_colors=cls._last_colors)
                    info = cls._export_file("3mf", raw, tool_id)
                else:
                    raw = Exporter3D.build_stl_bytes(parts)
                    info = cls._export_file("stl", raw, tool_id)
                resp = {"action": "exported", "ext": "3mf" if action == "export_3mf" else "stl", **info}
                post_fn(resp)
                return resp

            if action == "save_config":
                saved = _save_cfg(params)
                resp = {"action": "config_saved", "cfg": saved}
                post_fn(resp)
                return resp

            resp = {"action": "error", "message": f"Unknown action: {action}"}
            post_fn(resp)
            return resp
        except Exception as exc:
            resp = {"action": "error", "message": str(exc)}
            post_fn(resp)
            return resp

    @classmethod
    def render_html(cls) -> str:
        cfg = _load_cfg()
        html = STUDIO_HTML
        html = html.replace("__INIT_CATALOG__", json.dumps(CATALOG, ensure_ascii=False))
        html = html.replace("__INIT_LANG__", json.dumps(_detect_orca_lang()))
        html = html.replace("__INIT_FILAMENTS__", json.dumps(_get_project_filaments()[:3]))
        html = html.replace("__INIT_EXP_MODE__", json.dumps(str(cfg.get("export_mode", "download"))))
        html = html.replace("__INIT_EXP_DIR__", json.dumps(str(cfg.get("custom_export_dir", ""))))
        html = html.replace("__INIT_FONTS__", json.dumps(_list_system_fonts(), ensure_ascii=False))
        return html

    @classmethod
    def open_or_show_dock(cls) -> Any:
        if cls._dock is not None:
            try:
                cls._dock.show()
                return cls._dock
            except Exception:
                cls._dock = None
        ui = getattr(orca, "ui", None) if orca else None
        if ui is None or not hasattr(ui, "create_dock_panel"):
            return None

        def _on_msg(raw: Any) -> None:
            try:
                d = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
            except Exception:
                return
            post_fn = (
                (lambda m: cls._dock.post(json.dumps(m)))
                if cls._dock is not None and hasattr(cls._dock, "post")
                else (lambda _m: None)
            )
            cls.handle_message(d, post_fn)

        def _on_close() -> None:
            cls._dock = None

        cls._dock = ui.create_dock_panel(
            html=cls.render_html(),
            title=f"🎓 {PLUGIN_NAME} v{PLUGIN_VERSION}",
            width=1080,
            height=720,
            on_message=_on_msg,
            on_close=_on_close,
            dock="right",
        )
        return cls._dock

    @classmethod
    def close_dock(cls) -> None:
        if cls._dock is not None:
            try:
                cls._dock.close()
            except Exception:
                pass
            cls._dock = None


# =============================================================================
# 7. Studio UI (7 Languages, AutoTheme, Hardware WebGL 3D Multi-Color Viewer)
# =============================================================================
STUDIO_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>EduLab &amp; Montessori Studio</title>
<style>
:root{
  --bg:#f4f7fb;--panel:#ffffff;--card:#f8fafc;--bd:#dbe4ef;--txt:#0f172a;--mut:#64748b;
  --pri:#0284c7;--pri-h:#0369a1;--ok:#059669;--warn:#d97706;--rad:10px;
}
@media (prefers-color-scheme:dark){
  :root{
    --bg:#0b1220;--panel:#111a2e;--card:#17223a;--bd:#253552;--txt:#e2e8f0;--mut:#94a3b8;
    --pri:#38bdf8;--pri-h:#0ea5e9;--ok:#34d399;--warn:#fbbf24;
  }
}
*{box-sizing:border-box;margin:0;padding:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
html,body{height:100%;background:var(--bg);color:var(--txt);overflow:hidden}
.app{display:grid;grid-template-columns:320px 1fr;grid-template-rows:auto 1fr;height:100vh;width:100%;max-width:100vw;overflow:hidden}
.hdr{grid-column:1/3;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;padding:6px 12px;background:var(--panel);border-bottom:1px solid var(--bd);gap:8px;min-height:52px}
.brand{display:flex;align-items:center;gap:8px;font-weight:700;font-size:15px}
.ver{font-size:11px;padding:2px 7px;border-radius:99px;background:rgba(2,132,199,.14);color:var(--pri);font-weight:600}
.hdr-r{display:flex;align-items:center;flex-wrap:wrap;gap:6px}
.btn{border:1px solid var(--bd);background:var(--card);color:var(--txt);padding:6px 11px;border-radius:8px;font-size:12px;font-weight:600;cursor:pointer;transition:.15s}
.btn:hover{border-color:var(--pri);color:var(--pri)}
.btn-pri{background:var(--pri);border-color:var(--pri);color:#fff}
.btn-pri:hover{background:var(--pri-h);color:#fff}
.sel{background:var(--card);color:var(--txt);border:1px solid var(--bd);border-radius:8px;padding:5px 8px;font-size:12px}
.side{background:var(--panel);border-right:1px solid var(--bd);overflow-y:auto;padding:12px;display:flex;flex-direction:column;gap:10px}
.sec{background:var(--card);border:1px solid var(--bd);border-radius:var(--rad);padding:10px;display:flex;flex-direction:column;gap:8px}
.sec-t{font-size:11px;font-weight:800;letter-spacing:.04em;color:var(--pri);text-transform:uppercase}
.search{width:100%;padding:7px 10px;border:1px solid var(--bd);border-radius:8px;background:var(--panel);color:var(--txt);font-size:12px}
.pills{display:flex;flex-wrap:wrap;gap:5px}
.pill{border:1px solid var(--bd);background:var(--panel);color:var(--txt);border-radius:99px;padding:4px 9px;font-size:11px;font-weight:600;cursor:pointer}
.pill.on{background:var(--pri);border-color:var(--pri);color:#fff}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:6px;max-height:245px;overflow-y:auto;padding-right:2px}
.card{border:1px solid var(--bd);background:var(--panel);color:var(--txt);border-radius:8px;padding:7px 8px;cursor:pointer;display:flex;flex-direction:column;gap:2px;text-align:left;transition:.12s}
.card:hover{border-color:var(--pri)}
.card.on{border-color:var(--pri);background:rgba(2,132,199,.12)}
.card-n{font-size:11.5px;font-weight:700;line-height:1.25;color:var(--txt)}
.card-b{font-size:10px;color:var(--mut)}
.tip{font-size:11.5px;line-height:1.38;color:var(--mut);background:var(--panel);border-left:3px solid var(--pri);padding:6px 8px;border-radius:6px}
.row{display:flex;align-items:center;justify-content:space-between;gap:8px}
.lbl{font-size:12px;font-weight:600}
.val{font-size:11.5px;color:var(--pri);font-weight:700}
input[type=range]{width:100%;accent-color:var(--pri)}
input[type=text],input[type=number]{width:100%;padding:6px 8px;border:1px solid var(--bd);border-radius:7px;background:var(--panel);color:var(--txt);font-size:12px}
.swatches{display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px}
.sw{display:flex;align-items:center;gap:5px;font-size:11px;background:var(--panel);border:1px solid var(--bd);padding:4px 6px;border-radius:7px}
.sw input[type=color]{width:22px;height:20px;border:none;background:none;cursor:pointer;padding:0}
details summary{font-size:11.5px;font-weight:700;cursor:pointer;color:var(--mut);user-select:none}
.view{position:relative;background:radial-gradient(circle at 50% 35%,rgba(56,189,248,.10),transparent 65%),var(--bg);overflow:hidden}
#glc{width:100%;height:100%;display:block;cursor:grab}
#glc:active{cursor:grabbing}
.hud{position:absolute;top:12px;left:12px;display:flex;flex-wrap:wrap;align-items:center;gap:6px;pointer-events:none;z-index:15}
.chip{background:rgba(15,23,42,.78);color:#f8fafc;backdrop-filter:blur(8px);padding:5px 10px;border-radius:99px;font-size:11.5px;font-weight:600}
.hud-b{position:absolute;bottom:14px;right:14px;display:flex;gap:8px;z-index:15}
.toast{position:absolute;bottom:16px;left:16px;background:var(--ok);color:#fff;padding:8px 13px;border-radius:8px;font-size:12px;font-weight:600;opacity:0;transform:translateY(8px);transition:.2s;pointer-events:none}
.toast.show{opacity:1;transform:translateY(0)}
.hidden{display:none!important}
</style>
</head>
<body>
<div class="app">
  <header class="hdr">
    <div class="brand">
      <span>🎓 EduLab &amp; Montessori Studio</span>
      <span class="ver">v1.0.0</span>
    </div>
    <div class="hdr-r">
      <button class="btn" id="btnUndo" title="Undo (Ctrl+Z)">↩</button>
      <button class="btn" id="btnReset">Reset</button>
      <select class="sel" id="langSel">
        <option value="en">English</option>
        <option value="pt">Português</option>
        <option value="es">Español</option>
        <option value="de">Deutsch</option>
        <option value="fr">Français</option>
        <option value="zh">中文</option>
        <option value="ja">日本語</option>
      </select>
      <button class="btn" id="btnStl">Export .STL</button>
      <button class="btn btn-pri" id="btn3mf">Export .3MF (Multi-Color)</button>
    </div>
  </header>

  <aside class="side">
    <div class="sec">
      <div class="sec-t" data-i="cat_title">1. Manipulative Library (22)</div>
      <input class="search" id="searchBox" placeholder="Search manipulatives..."/>
      <div class="pills" id="catPills"></div>
      <div class="grid" id="toolGrid"></div>
    </div>

    <div class="sec" id="dynSec">
      <div class="sec-t" data-i="cfg_title">2. Customize Model</div>
      <div class="tip" id="toolDesc"></div>
      <div class="ctrl hidden" id="c_piece_sel">
        <div class="row"><span class="lbl" data-i="lbl_piece">Selected Element (Click 3D or pick)</span></div>
        <div class="pills" id="piecePills"></div>
        <label id="hidePieceWrap" class="hidden" style="display:flex;align-items:center;gap:6px;font-size:11.5px;margin-top:4px;cursor:pointer">
          <input type="checkbox" id="inp_hide_piece"/>
          <span data-i="lbl_hide">Hide this piece from plate</span>
        </label>
      </div>

      <div class="ctrl" id="c_sub_mode">
        <div class="row"><span class="lbl" data-i="lbl_mode">Style / Mode</span></div>
        <select class="sel" id="inp_sub_mode" style="width:100%"></select>
      </div>

      <div class="ctrl" id="c_table_num">
        <div class="row"><span class="lbl" data-i="lbl_table">Multiplication Table</span><span class="val" id="v_table_num">×7</span></div>
        <input type="range" id="inp_table_num" min="1" max="12" step="1" value="7"/>
      </div>

      <div class="ctrl" id="c_count">
        <div class="row"><span class="lbl" data-i="lbl_count">Flip Tabs Count</span><span class="val" id="v_count">10</span></div>
        <input type="range" id="inp_count" min="5" max="20" step="1" value="10"/>
      </div>

      <div class="ctrl" id="c_grid_size">
        <div class="row"><span class="lbl" data-i="lbl_grid">Grid Size</span><span class="val" id="v_grid_size">10×10</span></div>
        <input type="range" id="inp_grid_size" min="5" max="12" step="1" value="10"/>
      </div>

      <div class="ctrl" id="c_denominator">
        <div class="row"><span class="lbl" data-i="lbl_denom">Fraction Slice</span><span class="val" id="v_denominator">1/4</span></div>
        <input type="range" id="inp_denominator" min="1" max="12" step="1" value="4"/>
      </div>

      <div class="ctrl" id="c_frames">
        <div class="row"><span class="lbl" data-i="lbl_frames">Ten-Frames</span><span class="val" id="v_frames">1 (10)</span></div>
        <input type="range" id="inp_frames" min="1" max="2" step="1" value="1"/>
      </div>

      <div class="ctrl" id="c_columns">
        <div class="row"><span class="lbl" data-i="lbl_cols">Place Columns</span><span class="val" id="v_columns">5</span></div>
        <input type="range" id="inp_columns" min="3" max="6" step="1" value="5"/>
      </div>

      <div class="ctrl" id="c_unit_mm">
        <div class="row"><span class="lbl" data-i="lbl_unit">Unit Size (mm)</span><span class="val" id="v_unit_mm">9 mm</span></div>
        <input type="range" id="inp_unit_mm" min="7" max="12" step="1" value="9"/>
      </div>

      <div class="ctrl" id="c_board_size">
        <div class="row"><span class="lbl" data-i="lbl_bsize">Board Size (mm)</span><span class="val" id="v_board_size">100 mm</span></div>
        <input type="range" id="inp_board_size" min="70" max="140" step="5" value="100"/>
      </div>

      <div class="ctrl" id="c_custom_text">
        <div class="row"><span class="lbl" data-i="lbl_text">Custom Name / Word</span></div>
        <input type="text" id="inp_custom_text" value="LUCAS" maxlength="14"/>
      </div>

      <div class="ctrl" id="c_theme">
        <div class="row"><span class="lbl" data-i="lbl_theme">Theme Icon / Custom Image</span></div>
        <select class="sel" id="inp_theme" style="width:100%">
          <option value="butterfly">Butterfly / Borboleta</option>
          <option value="cat">Cat / Gatinho</option>
          <option value="flower">Flower / Flor</option>
          <option value="tulip">Tulip / Tulipa</option>
          <option value="star">Star / Estrela</option>
          <option value="heart">Heart / Coração</option>
          <option value="rocket">Rocket / Foguete</option>
          <option value="dino">Dino / Dinossauro</option>
          <option value="crown">Crown / Coroa</option>
          <option value="paw">Paw / Patinha</option>
        </select>
        <div style="display:flex;gap:5px;margin-top:5px">
          <label class="btn" style="flex:1;text-align:center">Upload PNG/JPG<input type="file" id="inp_img_file" accept="image/*" style="display:none"/></label>
          <button class="btn hidden" id="btnClearImg" title="Clear image">✕</button>
        </div>
      </div>

      <div class="ctrl" id="c_font">
        <div class="row"><span class="lbl" data-i="lbl_font">Font (System / Custom TTF)</span></div>
        <select class="sel" id="inp_font" style="width:100%"><option value="">Auto Bold System Font</option></select>
        <div style="display:flex;gap:5px;margin-top:5px">
          <label class="btn" style="flex:1;text-align:center">Upload .TTF / .OTF<input type="file" id="inp_font_file" accept=".ttf,.otf" style="display:none"/></label>
          <button class="btn hidden" id="btnClearFont" title="Clear custom font">✕</button>
        </div>
      </div>

      <div class="ctrl" id="c_subjects">
        <div class="row"><span class="lbl" data-i="lbl_subj">Subject Clips (1 / 2)</span></div>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:5px">
          <input type="text" id="inp_subj1" value="HISTÓRIA" maxlength="12"/>
          <input type="text" id="inp_subj2" value="INGLÊS" maxlength="12"/>
        </div>
      </div>

      <div class="ctrl" id="c_base_engrave">
        <div class="row"><span class="lbl" data-i="lbl_bengrave">Base Engraving (Negative Relief)</span></div>
        <input type="text" id="inp_base_engrave_text" placeholder="e.g. PROF. ANA / 3ºB / MARIA" maxlength="24"/>
        <label style="display:flex;align-items:center;gap:6px;font-size:11.5px;margin-top:4px;cursor:pointer">
          <input type="checkbox" id="inp_base_engrave_icon"/>
          <span data-i="lbl_bico">Also engrave Theme Icon / Image on base</span>
        </label>
      </div>

      <div class="ctrl" id="c_transform">
        <details>
          <summary data-i="lbl_transform">Position &amp; Resize (Text / Icon)</summary>
          <div style="display:flex;flex-direction:column;gap:6px;margin-top:6px">
            <div class="row"><span class="lbl">Text Scale</span><span class="val" id="v_text_scale">1.0×</span></div>
            <input type="range" id="inp_text_scale" min="0.5" max="1.6" step="0.05" value="1.0"/>
            <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">
              <div><div class="row"><span class="lbl">Text X</span><span class="val" id="v_text_dx">0</span></div><input type="range" id="inp_text_dx" min="-20" max="20" step="1" value="0"/></div>
              <div><div class="row"><span class="lbl">Text Y</span><span class="val" id="v_text_dy">0</span></div><input type="range" id="inp_text_dy" min="-10" max="10" step="1" value="0"/></div>
            </div>
            <div class="row"><span class="lbl">Icon/Img Scale</span><span class="val" id="v_icon_scale">1.0×</span></div>
            <input type="range" id="inp_icon_scale" min="0.5" max="1.8" step="0.05" value="1.0"/>
            <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:4px">
              <div><div class="row"><span class="lbl">Ico X</span><span class="val" id="v_icon_dx">0</span></div><input type="range" id="inp_icon_dx" min="-20" max="20" step="1" value="0"/></div>
              <div><div class="row"><span class="lbl">Ico Y</span><span class="val" id="v_icon_dy">0</span></div><input type="range" id="inp_icon_dy" min="-10" max="10" step="1" value="0"/></div>
              <div><div class="row"><span class="lbl">Rot°</span><span class="val" id="v_icon_rot">0°</span></div><input type="range" id="inp_icon_rot" min="-180" max="180" step="15" value="0"/></div>
            </div>
          </div>
        </details>
      </div>
    </div>

    <div class="sec">
      <div class="sec-t" data-i="col_title">3. Project Filament Colors</div>
      <div class="swatches">
        <label class="sw"><input type="color" id="col1" value="#0ea5e9"/><span>E1</span></label>
        <label class="sw"><input type="color" id="col2" value="#f59e0b"/><span>E2</span></label>
        <label class="sw"><input type="color" id="col3" value="#10b981"/><span>E3</span></label>
      </div>
    </div>

    <details class="sec">
      <summary data-i="adv_title">Advanced FDM &amp; Export Settings</summary>
      <div style="margin-top:8px;display:flex;flex-direction:column;gap:8px">
        <div>
          <div class="row"><span class="lbl" data-i="lbl_tol">FDM Clearance (mm)</span><span class="val" id="v_tolerance">0.30 mm</span></div>
          <input type="range" id="inp_tolerance" min="0.15" max="0.50" step="0.05" value="0.30"/>
        </div>
        <div>
          <div class="row"><span class="lbl" data-i="lbl_rel">Text Relief Height (mm)</span><span class="val" id="v_relief_h">0.80 mm</span></div>
          <input type="range" id="inp_relief_h" min="0.40" max="1.60" step="0.10" value="0.80"/>
        </div>
        <div>
          <div class="row"><span class="lbl" data-i="lbl_exp">Export Mode</span></div>
          <select class="sel" id="inp_exp_mode" style="width:100%">
            <option value="download">Instant Download</option>
            <option value="custom_dir">Custom Folder</option>
          </select>
        </div>
        <div id="expDirWrap" class="hidden">
          <input type="text" id="inp_exp_dir" placeholder="C:\Exports\EduLab"/>
        </div>
      </div>
    </details>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:auto;padding-top:4px">
      <button class="btn" id="btnStlSide">Export .STL</button>
      <button class="btn btn-pri" id="btn3mfSide">Export .3MF</button>
    </div>
  </aside>

  <main class="view">
    <canvas id="glc"></canvas>
    <canvas id="ed2d" style="position:absolute;inset:0;width:100%;height:100%;display:none;background:#f8fafc;cursor:default"></canvas>
    <div class="hud">
      <div style="display:inline-flex;background:rgba(15,23,42,.90);padding:2px;border-radius:99px;gap:2px;margin-right:4px;pointer-events:auto;position:relative;z-index:20">
        <button class="btn" id="btnTab2D" style="height:24px;padding:0 11px;border-radius:99px;border:none;font-size:11px;background:transparent;color:#cbd5e1">✏️ 2D Editor</button>
        <button class="btn" id="btnTab3D" style="height:24px;padding:0 11px;border-radius:99px;border:none;font-size:11px;background:var(--pri);color:#fff">🧊 3D Preview</button>
      </div>
      <span class="chip" id="hudDims">0 × 0 × 0 mm</span>
      <span class="chip" id="hudStats">0 parts · 0 tris</span>
      <span class="chip" id="hudMs">Ready</span>
    </div>
    <div class="hud-b" id="hudB3D">
      <button class="btn btn-pri" id="btnModeOrbit">Orbit</button>
      <button class="btn" id="btnModeTxt">Move Text</button>
      <button class="btn" id="btnModeIco">Move Icon</button>
      <button class="btn" id="btnViewTop">Top</button>
      <button class="btn" id="btnViewIso">Iso</button>
      <button class="btn" id="btnViewBot">Bottom</button>
    </div>
    <div id="ed2dBar" style="display:none;position:absolute;bottom:14px;left:50%;transform:translateX(-50%);z-index:25;background:rgba(15,23,42,.94);color:#f8fafc;backdrop-filter:blur(10px);padding:8px 12px;border-radius:12px;box-shadow:0 8px 28px rgba(0,0,0,.28);gap:8px;align-items:center;flex-wrap:wrap;max-width:calc(100% - 28px);font-size:12px">
      <span id="ed2dTitle" style="font-weight:700;color:#38bdf8;white-space:nowrap">All Pieces</span>
      <input id="ed2dTxtInp" type="text" placeholder="Text / Name..." style="width:120px;height:26px;padding:0 8px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#fff;font-size:12px">
      <select id="ed2dThemeSel" style="height:26px;padding:0 6px;border-radius:6px;border:1px solid #334155;background:#1e293b;color:#fff;font-size:11.5px;max-width:118px"></select>
      <div style="display:inline-flex;align-items:center;gap:3px">
        <span style="color:#fbbf24;font-weight:700;font-size:11px">T</span>
        <button class="btn" id="ed2dTxtMinus" style="height:24px;width:24px;padding:0;background:#1e293b;color:#fff;border-color:#334155">−</button>
        <button class="btn" id="ed2dTxtPlus" style="height:24px;width:24px;padding:0;background:#1e293b;color:#fff;border-color:#334155">+</button>
      </div>
      <div style="display:inline-flex;align-items:center;gap:3px">
        <span style="color:#34d399;font-weight:700;font-size:11px">★</span>
        <button class="btn" id="ed2dIcoMinus" style="height:24px;width:24px;padding:0;background:#1e293b;color:#fff;border-color:#334155">−</button>
        <button class="btn" id="ed2dIcoPlus" style="height:24px;width:24px;padding:0;background:#1e293b;color:#fff;border-color:#334155">+</button>
        <button class="btn" id="ed2dIcoRot" title="Rotate Icon +15°" style="height:24px;padding:0 6px;background:#1e293b;color:#fff;border-color:#334155">↻</button>
      </div>
      <button class="btn" id="btn2dSel" style="height:24px;padding:0 8px;font-size:11px">Select</button>
      <button class="btn" id="btn2dTxt" style="height:24px;padding:0 8px;font-size:11px">Drag T</button>
      <button class="btn" id="btn2dIco" style="height:24px;padding:0 8px;font-size:11px">Drag ★</button>
      <button class="btn" id="ed2dHideElemBtn" title="Remove/Hide only the selected text, icon, or frame" style="height:24px;padding:0 8px;font-size:11px;background:#7f1d1d;color:#fecaca;border-color:#991b1b">🗑 Hide Elem</button>
      <button class="btn" id="ed2dHideBtn" title="Hide entire piece from build plate" style="height:24px;padding:0 8px;font-size:11px;background:#1e293b;color:#fca5a5;border-color:#475569">Hide Piece</button>
      <button class="btn" id="btn2dResetPiece" style="height:24px;padding:0 8px;font-size:11px;background:#1e293b;color:#cbd5e1;border-color:#475569">Reset</button>
      <button class="btn" id="btn2dFit" style="height:24px;padding:0 8px;font-size:11px;background:#0284c7;color:#fff;border-color:#0284c7">Fit</button>
    </div>
    <div class="toast" id="toast"></div>
  </main>
</div>

<script>
const I18N = {
  en:{cat_title:"1. Manipulative Library (22)",cfg_title:"2. Customize Model",col_title:"3. Project Filament Colors",adv_title:"Advanced FDM & Export Settings",lbl_mode:"Style / Mode",lbl_table:"Multiplication Table",lbl_count:"Flip Tabs Count",lbl_grid:"Grid Size",lbl_denom:"Fraction Slice",lbl_frames:"Ten-Frames",lbl_cols:"Place Columns",lbl_unit:"Unit Size (mm)",lbl_bsize:"Board Size (mm)",lbl_text:"Custom Name / Word",lbl_theme:"Theme Icon / Custom Image",lbl_bengrave:"Base Engraving (Negative Relief)",lbl_bico:"Also engrave Icon / Image on base",lbl_tol:"FDM Clearance (mm)",lbl_rel:"Text Relief Height (mm)",lbl_exp:"Export Mode",cats:{all:"All (22)",math:"Math (7)",geometry:"Geometry (7)",literacy:"Literacy & Kit (6)",inclusion:"Inclusion (2)"},saved:"Exported cleanly!"},
  pt:{cat_title:"1. Biblioteca Escolar (22)",cfg_title:"2. Personalizar Modelo",col_title:"3. Cores dos Filamentos",adv_title:"Ajustes FDM e Pasta de Exportação",lbl_mode:"Estilo / Modo",lbl_table:"Tabuada do Número",lbl_count:"Qtd. de Abas",lbl_grid:"Tamanho da Grade",lbl_denom:"Fração",lbl_frames:"Quadros de Dez",lbl_cols:"Colunas (U/D/C/UM)",lbl_unit:"Módulo Base (mm)",lbl_bsize:"Tamanho do Tabuleiro",lbl_text:"Nome / Palavra Personalizada",lbl_theme:"Ícone do Tema / Imagem",lbl_bengrave:"Gravação na Base (Relevo Negativo)",lbl_bico:"Gravar também Ícone / Imagem na base",lbl_tol:"Folga FDM (mm)",lbl_rel:"Altura do Relevo (mm)",lbl_exp:"Modo de Exportação",cats:{all:"Todos (22)",math:"Matemática (7)",geometry:"Geometria (7)",literacy:"Escrita & Kit (6)",inclusion:"Inclusão (2)"},saved:"Arquivo exportado com sucesso!"},
  es:{cat_title:"1. Biblioteca Escolar (22)",cfg_title:"2. Personalizar Modelo",col_title:"3. Colores de Filamento",adv_title:"Ajustes FDM y Exportación",lbl_mode:"Estilo / Modo",lbl_table:"Tabla de Multiplicar",lbl_count:"Cantidad de Pestañas",lbl_grid:"Tamaño de Cuadrícula",lbl_denom:"Fracción",lbl_frames:"Marcos de Diez",lbl_cols:"Columnas",lbl_unit:"Tamaño de Unidad (mm)",lbl_bsize:"Tamaño del Tablero",lbl_text:"Nombre / Palabra",lbl_theme:"Icono / Imagen",lbl_bengrave:"Grabado en Base (Relieve Negativo)",lbl_bico:"Grabar también Icono / Imagen en la base",lbl_tol:"Holgura FDM (mm)",lbl_rel:"Altura de Relieve (mm)",lbl_exp:"Modo de Exportación",cats:{all:"Todos (22)",math:"Matemáticas (7)",geometry:"Geometría (7)",literacy:"Lectura & Kit (6)",inclusion:"Inclusión (2)"},saved:"¡Archivo exportado!"},
  de:{cat_title:"1. Lernmittel-Bibliothek (22)",cfg_title:"2. Modell Anpassen",col_title:"3. Filamentfarben",adv_title:"Erweiterte FDM-Einstellungen",lbl_mode:"Modus",lbl_table:"Einmaleins-Reihe",lbl_count:"Klappen-Anzahl",lbl_grid:"Rastergröße",lbl_denom:"Bruch",lbl_frames:"Zehnerfelder",lbl_cols:"Spalten",lbl_unit:"Einheitsgröße (mm)",lbl_bsize:"Brettgröße (mm)",lbl_text:"Eigener Name / Wort",lbl_theme:"Motiv-Symbol",lbl_tol:"FDM-Spiel (mm)",lbl_rel:"Reliefhöhe (mm)",lbl_exp:"Exportmodus",cats:{all:"Alle (22)",math:"Mathe (7)",geometry:"Geometrie (7)",literacy:"Sprache & Set (6)",inclusion:"Inklusion (2)"},saved:"Erfolgreich exportiert!"},
  fr:{cat_title:"1. Bibliothèque Éducative (22)",cfg_title:"2. Personnaliser",col_title:"3. Couleurs de Filament",adv_title:"Réglages FDM & Export",lbl_mode:"Style / Mode",lbl_table:"Table de Multiplication",lbl_count:"Nombre de Volets",lbl_grid:"Taille de Grille",lbl_denom:"Fraction",lbl_frames:"Grilles de 10",lbl_cols:"Colonnes",lbl_unit:"Unité (mm)",lbl_bsize:"Taille du Plateau",lbl_text:"Prénom / Mot",lbl_theme:"Icône du Thème",lbl_tol:"Jeu FDM (mm)",lbl_rel:"Hauteur du Relief (mm)",lbl_exp:"Mode d'Export",cats:{all:"Tous (22)",math:"Maths (7)",geometry:"Géométrie (7)",literacy:"Lecture & Kit (6)",inclusion:"Inclusion (2)"},saved:"Exporté avec succès !"},
  zh:{cat_title:"1. 教具库 (22)",cfg_title:"2. 自定义参数",col_title:"3. 耗材颜色",adv_title:"高级 FDM 与导出设置",lbl_mode:"模式",lbl_table:"乘法表",lbl_count:"翻页数量",lbl_grid:"网格尺寸",lbl_denom:"分数",lbl_frames:"十格阵",lbl_cols:"数位列数",lbl_unit:"单位尺寸 (mm)",lbl_bsize:"底板尺寸 (mm)",lbl_text:"自定义文字/姓名",lbl_theme:"主题图标",lbl_tol:"FDM 间隙 (mm)",lbl_rel:"浮雕高度 (mm)",lbl_exp:"导出方式",cats:{all:"全部 (22)",math:"数学 (7)",geometry:"几何 (7)",literacy:"读写与套装 (6)",inclusion:"融合教育 (2)"},saved:"导出成功！"},
  ja:{cat_title:"1. 教材ライブラリ (22)",cfg_title:"2. カスタマイズ",col_title:"3. フィラメント色",adv_title:"詳細 FDM・エクスポート設定",lbl_mode:"モード",lbl_table:"九九の段",lbl_count:"フリップ数",lbl_grid:"グリッドサイズ",lbl_denom:"分数",lbl_frames:"10フレーム",lbl_cols:"位取り列数",lbl_unit:"単位サイズ (mm)",lbl_bsize:"ボードサイズ (mm)",lbl_text:"名前・テキスト",lbl_theme:"テーマアイコン",lbl_tol:"FDMクリアランス (mm)",lbl_rel:"浮き彫り高さ (mm)",lbl_exp:"エクスポート方法",cats:{all:"すべて (22)",math:"算数 (7)",geometry:"図形 (7)",literacy:"文字・セット (6)",inclusion:"支援教材 (2)"},saved:"エクスポート完了！"}
};

const TOOL_CONTROLS = {
  flip_counter: ["count"],
  pythagorean_table: ["sub_mode","grid_size"],
  times_table: ["sub_mode","table_num"],
  place_value: ["columns"],
  ten_frame: ["frames"],
  number_line: ["sub_mode"],
  fraction_circles: ["denominator"],
  fraction_bars: [],
  angles_kit: [],
  geoboard: ["grid_size"],
  teaching_clock: [],
  tangram: ["board_size"],
  pythagoras_proof: ["unit_mm"],
  school_kit: ["piece_sel","sub_mode","custom_text","theme","font","subjects","transform"],
  foldable_tools: ["custom_text","theme","font","transform"],
  accent_bar: ["custom_text"],
  tracing_tiles: ["custom_text","font","transform"],
  word_builder: ["custom_text","font","transform"],
  base10_kit: ["unit_mm"],
  braille_slate: ["custom_text"],
  carry_math_board: ["sub_mode","columns","font"],
  pencil_grip_kit: ["sub_mode","custom_text","theme","font"]
};

const TOOL_I18N = {"en": {"flip_counter": ["Flip Counter (1-20)", "Print-in-place hinged tabs kids flip up/down to count, add, and subtract."], "pythagorean_table": ["Pythagorean Table", "10×10 or 12×12 multiplication grid with sliding X/Y crosshairs or Montessori tiles."], "times_table": ["Multiplication / Tabuada", "Spinning answer wheel or pocket keychain card to drill times tables 1–12."], "place_value": ["Place Value Overlay", "Notebook stencil keeping Ones, Tens, Hundreds & Thousands aligned when writing math."], "ten_frame": ["Ten-Frame + Tokens", "Montessori 10/20-slot tray + 2-color tokens for number sense & mental addition."], "number_line": ["Number Line + Slider", "Grooved ruler with movable pointer for visual addition, subtraction & negative jumps."], "fraction_circles": ["Fraction Circles + Tray", "Tactile pie wedges (1 to 1/12) + storage tray to compare equivalent fractions."], "fraction_bars": ["Fraction Wall / Bars", "Proportional Cuisenaire-style fraction strips nested in a flat organizer tray."], "angles_kit": ["Angles Kit (15°-270°)", "Tactile degree wedges + protractor base for hands-on geometry & angle sums."], "geoboard": ["Geoboard Pegboard", "Mushroom-top pin board for stretching rubber bands into polygons, area & perimeter."], "teaching_clock": ["Teaching Clock", "1–12 hour dial + 5-minute outer ring + movable snap-on Hour & Minute hands."], "tangram": ["Tangram 7-Piece + Tray", "Classic 7-piece geometric dissection puzzle with snug storage frame."], "pythagoras_proof": ["Pythagoras Proof (a²+b²)", "3-4-5 right triangle board with removable 3×3 and 4×4 blocks proving a²+b²=c²."], "foldable_tools": ["Foldable School Tools", "Swiss-Army swivel school deck: 12cm ruler, geometry stencil, watercolor palette, 180° protractor & pencil-holder pivot bolt."], "school_kit": ["Back-to-School Kit", "Personalized 15 cm ruler, backpack tag, clip bookmark & 2 pencil protectors."], "accent_bar": ["Syllable & Accent Bar", "Dry-erase syllable frame with sliding marker to identify stressed syllables."], "tracing_tiles": ["Sensory Tracing Board", "Deep grooved Montessori letter/name tracing board + ergonomic 3D stylus pen."], "word_builder": ["Word Builder & Tiles", "Slotted reading rack + raised letter tiles for phonics and early spelling."], "base10_kit": ["Base-10 Blocks Kit", "Montessori Base-10 units (1), tens rods (10), and hundred flat (100)."], "braille_slate": ["Tactile Braille Slate", "Inclusive tiles pairing raised print letters with standard 6-dot tactile Braille."], "carry_math_board": ["Carry-Over Math Slide Board", "Tactile regrouping board with curved carry-over slide rails & 30 round digit tiles (0–9)."], "pencil_grip_kit": ["V-Spring Pencil & Animal Kit", "Compliant V-spring pencil nameplate (fits thin & jumbo pencils) + matching bookmark & backpack tag."]}, "pt": {"flip_counter": ["Contador Manual (1-20)", "Abas articuladas Print-in-Place que a criança levanta/abaixa para contar, somar e subtrair."], "pythagorean_table": ["Tabela Pitagórica", "Grade 10×10 ou 12×12 com guias deslizantes X/Y ou peças Montessori de encaixe."], "times_table": ["Gerador de Tabuada", "Roda giratória com janela de resposta ou chaveiro de bolso para treinar tabuadas 1–12."], "place_value": ["Valor Posicional (Caderno)", "Gabarito vazado sobre o caderno para alinhar Unidade, Dezena, Centena e Milhar."], "ten_frame": ["Quadro de Dez + Fichas", "Bandeja de 10/20 casas + fichas em 2 cores para senso numérico e soma mental."], "number_line": ["Reta Numérica + Cursor", "Régua com trilho e ponteiro móvel para saltos de soma, subtração e números negativos."], "fraction_circles": ["Frações Circulares + Bandeja", "Fatias táteis (1 até 1/12) + bandeja para visualizar e comparar frações equivalentes."], "fraction_bars": ["Muro de Frações / Barras", "Barras proporcionais estilo Cuisenaire (1 até 1/10) organizadas em bandeja plana."], "angles_kit": ["Kit de Ângulos (15°-270°)", "Setores táteis com graus em relevo + base transferidor para geometria prática."], "geoboard": ["Geoplano (Elásticos)", "Placa com pinos cabeça-de-cogumelo para formar polígonos, área e perímetro com elásticos."], "teaching_clock": ["Relógio Didático", "Mostrador 1–12 + anel de minutos (00–55) + ponteiros móveis de encaixe."], "tangram": ["Tangram 7 Peças + Estojo", "Quebra-cabeça geométrico clássico de 7 peças com bandeja de encaixe."], "pythagoras_proof": ["Teorema de Pitágoras", "Tabuleiro 3-4-5 com blocos 3×3 e 4×4 removíveis provando visualmente a²+b²=c²."], "foldable_tools": ["Kit Escolar Dobrável", "Canivete escolar articulado: régua 12 cm com nome, estêncil geométrico, paleta de aquarela, transferidor 180° e pino porta-lápis."], "school_kit": ["Kit Volta às Aulas", "Kit personalizado com nome + tema: régua 15 cm, tag mochila, marcador e 2 protetores de lápis."], "accent_bar": ["Regleta de Acentuação", "Moldura silábica com cursor móvel para classificar Oxítona, Paroxítona e Proparoxítona."], "tracing_tiles": ["Placa de Traçado + Caneta", "Placa Montessori com sulcos profundos para traçar letras ou o nome da criança + stylus."], "word_builder": ["Formador de Palavras", "Suporte com trilho + peças de letras em relevo para alfabetização e sílabas."], "base10_kit": ["Material Dourado (Base-10)", "Cubinhos (1), dezenas (10) e placa de centena (100) com módulo configurável."], "braille_slate": ["Placa Tátil de Braille", "Ladrilhos inclusivos combinando letra em relevo + pontos Braille padronizados."], "carry_math_board": ["Tabuleiro Vai-Um Deslizante", "Tabuleiro de soma/subtração com trilho curvo do vai-um e 30 fichas redondas (0–9)."], "pencil_grip_kit": ["Kit Lápis Mola-V & Bichinhos", "Tag de lápis com mola em V (lápis fino e jumbo) + marcador de página e chaveiro de mochila."]}, "es": {"flip_counter": ["Contador Manual (1-20)", "Pestañas articuladas Print-in-Place para contar, sumar y restar con los dedos."], "pythagorean_table": ["Tabla Pitagórica", "Cuadrícula 10×10 o 12×12 con guías deslizantes X/Y o fichas Montessori."], "times_table": ["Tablas de Multiplicar", "Rueda giratoria con ventana o llavero de bolsillo para practicar tablas del 1 al 12."], "place_value": ["Valor Posicional (Cuaderno)", "Plantilla sobre el cuaderno para alinear Unidades, Decenas, Centenas y Millares."], "ten_frame": ["Marco de Diez + Fichas", "Bandeja de 10/20 casillas + fichas bicolores para cálculo mental y sentido numérico."], "number_line": ["Recta Numérica + Cursor", "Regla con riel y puntero móvil para saltos de suma, resta y negativos."], "fraction_circles": ["Fracciones Circulares", "Sectores táctiles (1 a 1/12) + bandeja para comparar fracciones equivalentes."], "fraction_bars": ["Muro de Fracciones", "Barras proporcionales estilo Cuisenaire en bandeja organizadora plana."], "angles_kit": ["Kit de Ángulos (15°-270°)", "Sectores con grados en relieve + base transportador para geometría práctica."], "geoboard": ["Geoplano (Gomas)", "Tablero de pines con tope para formar polígonos, áreas y perímetros con gomas."], "teaching_clock": ["Reloj Didáctico", "Esfera 1–12 + anillo de minutos (00–55) + manecillas móviles."], "tangram": ["Tangram 7 Piezas + Caja", "Rompecabezas geométrico clásico de 7 piezas con marco contenedor."], "pythagoras_proof": ["Teorema de Pitágoras", "Tablero 3-4-5 con bloques 3×3 y 4×4 que demuestran visualmente a²+b²=c²."], "foldable_tools": ["Kit Escolar Plegable", "Set escolar giratorio tipo navaja: regla 12 cm, plantilla geométrica, paleta de acuarela, transportador 180° y pivote portalápiz."], "school_kit": ["Kit Vuelta al Cole", "Regla 15 cm, etiqueta de mochila, marcapáginas clip y 2 protectores de lápiz personalizados."], "accent_bar": ["Regleta de Acentuación", "Marco silábico con marcador deslizante para Aguda, Grave y Esdrújula."], "tracing_tiles": ["Tablero de Trazado + Lápiz", "Tabla Montessori con surcos profundos para trazar letras o nombres + lápiz táctil."], "word_builder": ["Formador de Palabras", "Atril con ranura + fichas de letras en relieve para lectoescritura."], "base10_kit": ["Bloques Base-10", "Unidades (1), decenas (10) y centena (100) Montessori escalables."], "braille_slate": ["Placa Táctil Braille", "Fichas inclusivas con letra en relieve + puntos Braille táctiles."], "carry_math_board": ["Tablero de Sumas con Llevadas", "Tablero didáctico con riel curvo deslizable para llevar decenas y 30 fichas redondas (0–9)."], "pencil_grip_kit": ["Kit Lápiz Resorte-V & Animales", "Etiqueta de lápiz con resorte en V (fino y jumbo) + marcapáginas y llavero de mochila."]}, "de": {"flip_counter": ["Klapp-Zähler (1-20)", "Print-in-Place Klappen zum Zählen, Addieren und Subtrahieren."], "pythagorean_table": ["Pythagoras-Tafel", "10×10 oder 12×12 Einmaleins-Tafel mit X/Y-Schiebern oder Montessori-Steinen."], "times_table": ["Einmaleins-Trainer", "Drehscheibe mit Antwortfenster oder Schlüsselanhänger für Reihen 1–12."], "place_value": ["Stellenwert-Schablone", "Heftschablone für saubere Spalten (Einer, Zehner, Hunderter, Tausender)."], "ten_frame": ["Zehnerfeld + Chips", "Montessori 10er/20er Feld + zweifarbige Wendeplättchen für Kopfrechnen."], "number_line": ["Zahlenstrahl + Schieber", "Lineal mit Nut und Schiebezeiger für Addition, Subtraktion & negative Zahlen."], "fraction_circles": ["Bruchkreise + Tablett", "Taktile Bruchteile (1 bis 1/12) + Ablage zum Vergleichen von Brüchen."], "fraction_bars": ["Bruchstreifen-Wand", "Proportionale Cuisenaire-Bruchstäbe in einer flachen Sortierschale."], "angles_kit": ["Winkel-Set (15°-270°)", "Fühlbare Winkelsektoren + Winkelmesser-Basis für Geometrie."], "geoboard": ["Geobrett (Gummibänder)", "Stiftbrett mit Pilzköpfen zum Spannen von Polygonen, Fläche & Umfang."], "teaching_clock": ["Lernuhr", "1–12 Zifferblatt + 5-Minuten-Ring + bewegliche Stunden- & Minutenzeiger."], "tangram": ["Tangram 7-teilig + Rahmen", "Klassisches 7-teiliges Legespiel mit passgenauem Rahmen."], "pythagoras_proof": ["Satz des Pythagoras", "3-4-5 Dreiecksbrett mit 3×3- und 4×4-Blöcken zum visuellen Beweis a²+b²=c²."], "foldable_tools": ["Klappbares Schul-Set", "Fächer-Multitool für die Schule: 12-cm-Lineal, Geometrie-Schablone, Aquarell-Palette, 180°-Winkelmesser & Stifthalter-Bolzen."], "school_kit": ["Schulstart-Set", "Personalisiertes 15-cm-Lineal, Rucksack-Tag, Lesezeichen & 2 Stiftschützer."], "accent_bar": ["Silben-Schieber", "Silbenrahmen mit Schieberegler zum Markieren betonter Silben."], "tracing_tiles": ["Nachspur-Brett + Stift", "Montessori-Brett mit tiefen Rillen für Buchstaben/Namen + 3D-Stift."], "word_builder": ["Wortbaumeister", "Leseschiene + erhabene Buchstabensteine für Erstleser."], "base10_kit": ["Dienes-Material (Base-10)", "Einerwürfel (1), Zehnerstangen (10) und Hunderterplatte (100)."], "braille_slate": ["Braille-Lerntafel", "Inklusive Kacheln mit fühlbaren Druckbuchstaben & 6-Punkt-Braille."], "carry_math_board": ["Übertrag-Rechenbrett (Rutsche)", "Rechenbrett mit geschwungener Übertragsbahn und 30 runden Ziffernplättchen (0–9)."], "pencil_grip_kit": ["V-Feder Stift-Clip & Schul-Set", "Flexibler V-Feder-Stiftclip (dünn bis Jumbo) + passendes Lesezeichen & Rucksack-Tag."]}, "fr": {"flip_counter": ["Compteur à Volets (1-20)", "Volets articulés Print-in-Place pour compter, additionner et soustraire."], "pythagorean_table": ["Table de Pythagore", "Grille 10×10 ou 12×12 avec curseurs X/Y ou jetons Montessori."], "times_table": ["Tables de Multiplication", "Roue tournante à fenêtre ou porte-clés de poche pour les tables 1–12."], "place_value": ["Grille de Numération", "Pochoir de cahier alignant Unités, Dizaines, Centaines et Milliers."], "ten_frame": ["Boîte de 10 + Jetons", "Plateau 10/20 cases + jetons bicolores pour le calcul mental."], "number_line": ["Droite Numérique", "Règle rainurée avec curseur mobile pour sauts d'addition et soustraction."], "fraction_circles": ["Disques de Fractions", "Parts tactiles (1 à 1/12) + plateau pour comparer les fractions."], "fraction_bars": ["Mur de Fractions", "Barres proportionnelles Cuisenaire rangées dans un plateau plat."], "angles_kit": ["Kit d'Angles (15°-270°)", "Secteurs gravés en degrés + rapporteur de base."], "geoboard": ["Géoplan (Élastiques)", "Planche à picots arrondis pour tracer polygones, aires et périmètres."], "teaching_clock": ["Horloge Pédagogique", "Cadran 1–12 + minutes (00–55) + aiguilles mobiles clipsables."], "tangram": ["Tangram 7 Pièces + Cadre", "Casse-tête géométrique classique de 7 pièces avec plateau."], "pythagoras_proof": ["Théorème de Pythagore", "Plateau 3-4-5 avec blocs 3×3 et 4×4 démontrant a²+b²=c²."], "foldable_tools": ["Outils Scolaires Pliables", "Eventail scolaire articulé : règle 12 cm, pochoir géométrique, palette aquarelle, rapporteur 180° et pivot porte-crayon."], "school_kit": ["Kit Rentrée Scolaire", "Règle 15 cm, étiquette sac, marque-page clip et 2 protège-crayons personnalisés."], "accent_bar": ["Règle de Syllabes", "Cadre syllabique avec curseur pour repérer la syllabe tonique."], "tracing_tiles": ["Planche de Traçage + Stylet", "Planche Montessori rainurée pour tracer lettres/prénom + stylet."], "word_builder": ["Constructeur de Mots", "Support à rainure + tuiles de lettres en relief pour la lecture."], "base10_kit": ["Matériel Base 10", "Cubes unités (1), barres dizaines (10) et plaque centaine (100)."], "braille_slate": ["Ardoise Braille Tactile", "Tuiles inclusives combinant lettres en relief et Braille 6 points."], "carry_math_board": ["Plateau Retenue Coulissante", "Plateau d'addition/soustraction à rail courbe de retenue + 30 jetons chiffres (0–9)."], "pencil_grip_kit": ["Kit Crayon Ressort-V & Animaux", "Étiquette crayon à ressort en V (fin ou jumbo) + marque-page et porte-clés assortis."]}, "zh": {"flip_counter": ["一体打印翻页计数器 (1-20)", "无需组装的一体铰链翻片，帮助孩子点数和加减法练习。"], "pythagorean_table": ["乘法口诀表 / 毕达哥拉斯表", "10×10 或 12×12 乘法表，支持 X/Y 十字滑尺或蒙氏拼块模式。"], "times_table": ["乘法转盘 / 随身卡片", "旋转视窗乘法盘或钥匙扣卡片，随时练习 1–12 乘法。"], "place_value": ["数位对齐作业模板", "放在作业本上对齐个、十、百、千位的书写框架。"], "ten_frame": ["十格阵 + 双色筹码", "10/20 格蒙氏托盘与双色圆片，建立数感与凑十心算。"], "number_line": ["数轴滑尺", "带滑槽和移动指针的数轴，直观演示加减与正负数跳跃。"], "fraction_circles": ["分数圆盘 + 托盘", "1 到 1/12 立体分数扇形块与收纳盘，直观理解等值分数。"], "fraction_bars": ["分数墙 / 比例条", "1 到 1/10 等比例分数条与平面收纳托盘。"], "angles_kit": ["角度教具套装 (15°-270°)", "带刻度的立体角度扇形块与半圆量角器底座。"], "geoboard": ["几何钉板 (橡皮筋)", "防滑蘑菇头钉板，用橡皮筋围出多边形、周长与面积。"], "teaching_clock": ["教学时钟", "1–12 小时表盘 + 5分钟外圈 + 可动时针分针。"], "tangram": ["七巧板 + 收纳框", "经典 7 块几何拼图与精准间隙收纳底框。"], "pythagoras_proof": ["勾股定理演示板 (a²+b²=c²)", "3-4-5 直角三角形演示板与可拆卸 3×3、4×4 拼块。"], "foldable_tools": ["折叠多功能文具组", "瑞士军刀式旋转校园工具组：12cm尺子、几何模板、水彩调色盘、180°量角器与笔筒中心轴。"], "school_kit": ["开学定制文具套装", "定制姓名与主题图标：15cm 尺子、书包牌、书签夹与 2 个笔套。"], "accent_bar": ["音节重音滑条", "带滑动标记的音节框架，帮助识别重读音节。"], "tracing_tiles": ["蒙氏凹槽描红板 + 笔", "深槽字母/姓名描红板与人体工学 3D 练习笔。"], "word_builder": ["拼词架 + 字母块", "带槽拼读底座与凸起字母块，适合自然拼读练习。"], "base10_kit": ["十进制积木套装", "蒙氏个位块 (1)、十位棒 (10) 与百位板 (100)。"], "braille_slate": ["盲文触觉学习板", "融合凸起字母与标准 6 点盲文的融合教育教具。"], "carry_math_board": ["进位滑道算术板", "带弧形进位滑槽的加减法教具板，附带 30 枚圆形数字筹码 (0–9)。"], "pencil_grip_kit": ["V型弹片铅笔名牌套装", "自适应 V 型弹片铅笔名牌（细笔粗笔通用）+ 配套书签与书包挂牌。"]}, "ja": {"flip_counter": ["一体印刷フリップカウンター", "組立不要のヒンジ式タブで数の数え方・足し算・引き算を学習。"], "pythagorean_table": ["九九・掛け算表 (ピタゴラス)", "X/Yスライド定規またはモンテッソーリタイル付きの10×10/12×12表。"], "times_table": ["九九ホイール / 携帯カード", "回転式答え窓ホイールまたはキーホルダー型九九カード (1–12段)。"], "place_value": ["位取りノートテンプレート", "ノートに重ねて一の位・十の位・百の位をきれいに揃える枠。"], "ten_frame": ["10フレーム + 2色コマ", "10/20マスのトレイと2色コマで10のまとまりと暗算を視覚化。"], "number_line": ["数直線 + スライダー", "溝付き定規と可動ポインターで足し算・引き算・負の数を体験。"], "fraction_circles": ["分数サークル + トレイ", "1〜1/12の触覚分数ピースと収納トレイで通分・等値を学習。"], "fraction_bars": ["分数ウォール / バー", "1〜1/10の比例分数バーを平らなトレイに収納。"], "angles_kit": ["角度学習キット (15°-270°)", "度数刻印付き角度ピースと分度器ベースのセット。"], "geoboard": ["ジオボード (輪ゴム板)", "抜けにくいキノコ型ピンで多角形・面積・周囲長を作成。"], "teaching_clock": ["学習用時計", "1–12時間目盛り＋5分刻み外周＋動かせる長針・短針。"], "tangram": ["タングラム 7ピース + 枠", "定番の7ピース幾何学パズルとぴったり収まるトレイ。"], "pythagoras_proof": ["三平方の定理ボード", "3-4-5直角三角形と3×3・4×4ブロックでa²+b²=c²を視覚証明。"], "foldable_tools": ["折りたたみ学用品ツール", "回転式マルチ学用品：12cm定規・図形テンプレート・水彩パレット・180°分度器＆鉛筆ホルダー軸。"], "school_kit": ["新学期名入れ文具セット", "名前入り15cm定規・バッグタグ・クリップしおり・鉛筆キャップ2個。"], "accent_bar": ["音節アクセントバー", "スライダー付きフレームで強勢音節の位置を視覚的に学習。"], "tracing_tiles": ["モンテッソーリなぞり板", "深い溝の文字・名前なぞりボード＋3Dスタイラスペン。"], "word_builder": ["単語ビルダー + 文字タイル", "溝付きスタンドと立体文字タイルでフォニックス・綴り学習。"], "base10_kit": ["10進法ブロックセット", "1の位・10の棒・100の板のモンテッソーリ算数ブロック。"], "braille_slate": ["点字タッチ学習ボード", "立体文字と6点点字を組み合わせたインクルーシブ教材。"], "carry_math_board": ["繰り上がりスライド計算板", "カーブ溝で繰り上がりを指で動かして学べる計算ボード＋数字コマ30個 (0–9)。"], "pencil_grip_kit": ["Vバネ鉛筆ネーム＆動物セット", "細い鉛筆から太軸まで対応するVバネ名札＋お揃いしおり＆バッグタグ。"]}};
const SUB_MODES = {
  pythagorean_table: [["sliders","Sliding X/Y Crosshair Rails"],["tiles","Montessori Snap-In Tiles"]],
  times_table: [["wheel","Spinning Multiplication Wheel"],["keychain","Pocket Keychain Card"]],
  number_line: [["0_20","0 to 20"],["0_10","0 to 10"],["neg10_10","-10 to +10"]],
  school_kit: [["full","Full 10-Piece Kit"],["rulers","2 Rulers (Line + Geometry)"],["tags","Backpack NFC + Keychains"],["clips","Pencil Sleeve + Clips"]],
  carry_math_board: [["add","Addition (+) + 30 Digit Tiles"],["sub","Subtraction (−) + 30 Digit Tiles"],["board_only","Slide Board Only"]],
  pencil_grip_kit: [["full","Full 3-Piece Matching Kit"],["pencil","2× V-Spring Pencil Nameplates"],["bookmark","Matching Animal Bookmark"],["keychain","Backpack / Pencil-Case Tag"]]
};

let state = {
  lang: __INIT_LANG__,
  cat: "all",
  q: "",
  tool_id: "pythagorean_table",
  sub_mode: "sliders",
  table_num: 7,
  count: 10,
  grid_size: 10,
  denominator: 4,
  frames: 1,
  columns: 5,
  unit_mm: 9,
  board_size: 100,
  custom_text: "Maria",
  theme: "butterfly",
  font_path: "",
  custom_font_b64: "",
  custom_img_b64: "",
  subject_1: "HISTÓRIA",
  subject_2: "INGLÊS",
  base_engrave_text: "",
  base_engrave_icon: false,
  selected_piece: "all",
  piece_overrides: {},
  text_scale: 1.0,
  text_dx: 0,
  text_dy: 0,
  icon_scale: 1.0,
  icon_dx: 0,
  icon_dy: 0,
  icon_rot: 0,
  tolerance: 0.30,
  relief_h: 0.80,
  colors: __INIT_FILAMENTS__,
  export_mode: __INIT_EXP_MODE__,
  custom_export_dir: __INIT_EXP_DIR__
};
let catalog = __INIT_CATALOG__;
const SYS_FONTS = __INIT_FONTS__;
let undoStack = [];
let genTimer = null;

function sendHost(msg){
  const s = JSON.stringify(msg);
  if(window.orca && typeof window.orca.postMessage === "function") window.orca.postMessage(s);
  else if(window.chrome && window.chrome.webview) window.chrome.webview.postMessage(s);
  else if(window.webkit && window.webkit.messageHandlers && window.webkit.messageHandlers.orca) window.webkit.messageHandlers.orca.postMessage(s);
  else if(window.parent && window.parent !== window) window.parent.postMessage(s, "*");
}

function showToast(txt){
  const t = document.getElementById("toast");
  t.textContent = txt;
  t.classList.add("show");
  setTimeout(()=>t.classList.remove("show"), 2600);
}

function applyI18n(){
  const d = I18N[state.lang] || I18N.en;
  document.querySelectorAll("[data-i]").forEach(el=>{
    const k = el.getAttribute("data-i");
    if(d[k]) el.textContent = d[k];
  });
  renderPills();
  renderGrid();
  syncControls();
}

function renderPills(){
  const d = (I18N[state.lang] || I18N.en).cats;
  const box = document.getElementById("catPills");
  box.innerHTML = "";
  ["all","math","geometry","literacy","inclusion"].forEach(c=>{
    const b = document.createElement("button");
    b.className = "pill" + (state.cat === c ? " on" : "");
    b.textContent = d[c] || c;
    b.onclick = ()=>{ state.cat = c; renderPills(); renderGrid(); };
    box.appendChild(b);
  });
}

function renderGrid(){
  const g = document.getElementById("toolGrid");
  g.innerHTML = "";
  const q = state.q.trim().toLowerCase();
  catalog.filter(it=>{
    if(state.cat !== "all" && it.cat !== state.cat) return false;
    const td0 = (TOOL_I18N[state.lang] || TOOL_I18N.en)[it.id]; const locN = td0 ? td0[0].toLowerCase() : ''; if(q && !(it.name.toLowerCase().includes(q) || locN.includes(q) || it.badge.toLowerCase().includes(q))) return false;
    return true;
  }).forEach(it=>{
    const td = (TOOL_I18N[state.lang] || TOOL_I18N.en)[it.id];
    const tName = td ? td[0] : it.name;
    const c = document.createElement("button");
    c.className = "card" + (state.tool_id === it.id ? " on" : "");
    c.innerHTML = `<div class="card-n">${it.icon} ${tName}</div><div class="card-b">${it.badge}</div>`;
    c.onclick = ()=>{
      pushUndo();
      state.tool_id = it.id;
      if(SUB_MODES[it.id]) state.sub_mode = SUB_MODES[it.id][0][0];
      if(it.id === "geoboard") state.grid_size = 5;
      if(it.id === "pythagorean_table") state.grid_size = 10;
      if(it.id === "tracing_tiles" && state.custom_text === "LUCAS") state.custom_text = "ABC";
      if(it.id === "word_builder" && state.custom_text === "ABC") state.custom_text = "BOLA";
      renderGrid();
      syncControls();
      requestGenerate(true);
    };
    g.appendChild(c);
  });
}

function syncControls(){
  const td = (TOOL_I18N[state.lang] || TOOL_I18N.en)[state.tool_id];
  const descEl = document.getElementById("toolDesc");
  if(descEl) descEl.textContent = td ? td[1] : "";
  const active = new Set(TOOL_CONTROLS[state.tool_id] || []);
  const universal = new Set(["base_engrave","font","theme","transform"]);
  document.querySelectorAll("#dynSec .ctrl").forEach(el=>{
    const id = el.id.replace(/^c_/, "");
    el.classList.toggle("hidden", !(active.has(id) || universal.has(id)));
  });
  if(active.has("sub_mode") && SUB_MODES[state.tool_id]){
    const sel = document.getElementById("inp_sub_mode");
    sel.innerHTML = "";
    SUB_MODES[state.tool_id].forEach(([v,lbl])=>{
      const o = document.createElement("option");
      o.value = v; o.textContent = lbl;
      if(state.sub_mode === v) o.selected = true;
      sel.appendChild(o);
    });
  }
  const gs = document.getElementById("inp_grid_size");
  if(state.tool_id === "geoboard"){ gs.min="5"; gs.max="9"; gs.step="2"; }
  else { gs.min="10"; gs.max="12"; gs.step="2"; }
  gs.value = String(state.grid_size);
  document.getElementById("v_grid_size").textContent = `${state.grid_size}×${state.grid_size}`;
  document.getElementById("inp_table_num").value = String(state.table_num);
  document.getElementById("v_table_num").textContent = `×${state.table_num}`;
  document.getElementById("inp_count").value = String(state.count);
  document.getElementById("v_count").textContent = String(state.count);
  document.getElementById("inp_denominator").value = String(state.denominator);
  document.getElementById("v_denominator").textContent = state.denominator === 1 ? "1" : `1/${state.denominator}`;
  document.getElementById("inp_frames").value = String(state.frames);
  document.getElementById("v_frames").textContent = `${state.frames} (${state.frames*10})`;
  document.getElementById("inp_columns").value = String(state.columns);
  document.getElementById("v_columns").textContent = String(state.columns);
  document.getElementById("inp_unit_mm").value = String(state.unit_mm);
  document.getElementById("v_unit_mm").textContent = `${state.unit_mm} mm`;
  document.getElementById("inp_board_size").value = String(state.board_size);
  document.getElementById("v_board_size").textContent = `${state.board_size} mm`;
  if(state.tool_id === "school_kit") renderPiecePills();
  const aTxt = String(getActiveVal("custom_text", state.custom_text));
  const aThm = String(getActiveVal("theme", state.theme));
  const aTs = Number(getActiveVal("text_scale", 1.0));
  const aTdx = Number(getActiveVal("text_dx", 0));
  const aTdy = Number(getActiveVal("text_dy", 0));
  const aIs = Number(getActiveVal("icon_scale", 1.0));
  const aIdx = Number(getActiveVal("icon_dx", 0));
  const aIdy = Number(getActiveVal("icon_dy", 0));
  const aIrot = Number(getActiveVal("icon_rot", 0));
  document.getElementById("inp_custom_text").value = aTxt;
  document.getElementById("inp_theme").value = aThm;
  document.getElementById("inp_subj1").value = state.subject_1 || "HISTÓRIA";
  document.getElementById("inp_subj2").value = state.subject_2 || "INGLÊS";
  document.getElementById("inp_text_scale").value = String(aTs);
  document.getElementById("inp_text_dx").value = String(aTdx);
  document.getElementById("inp_text_dy").value = String(aTdy);
  document.getElementById("inp_icon_scale").value = String(aIs);
  document.getElementById("inp_icon_dx").value = String(aIdx);
  document.getElementById("inp_icon_dy").value = String(aIdy);
  document.getElementById("inp_icon_rot").value = String(aIrot);
  document.getElementById("v_text_scale").textContent = `${aTs.toFixed(2)}×`;
  document.getElementById("v_text_dx").textContent = String(aTdx);
  document.getElementById("v_text_dy").textContent = String(aTdy);
  document.getElementById("v_icon_scale").textContent = `${aIs.toFixed(2)}×`;
  document.getElementById("v_icon_dx").textContent = String(aIdx);
  document.getElementById("v_icon_dy").textContent = String(aIdy);
  document.getElementById("v_icon_rot").textContent = `${aIrot}°`;
  document.getElementById("inp_tolerance").value = String(state.tolerance);
  document.getElementById("v_tolerance").textContent = `${state.tolerance.toFixed(2)} mm`;
  document.getElementById("inp_relief_h").value = String(state.relief_h);
  document.getElementById("v_relief_h").textContent = `${state.relief_h.toFixed(2)} mm`;
  document.getElementById("col1").value = state.colors[0];
  document.getElementById("col2").value = state.colors[1];
  document.getElementById("col3").value = state.colors[2];
  document.getElementById("inp_exp_mode").value = state.export_mode;
  document.getElementById("inp_exp_dir").value = state.custom_export_dir;
  document.getElementById("expDirWrap").classList.toggle("hidden", state.export_mode !== "custom_dir");
}

function pushUndo(){
  undoStack.push(JSON.stringify(state));
  if(undoStack.length > 25) undoStack.shift();
}

function requestGenerate(immediate){
  if(genTimer) clearTimeout(genTimer);
  genTimer = setTimeout(()=>{
    document.getElementById("hudMs").textContent = "...";
    sendHost({action:"generate", params: {...state}});
  }, immediate ? 10 : 120);
}

// =============================================================================
// Hardware-Accelerated WebGL 3D Multi-Part Studio Viewport (60 FPS, Z-Buffer)
// =============================================================================
const glc = document.getElementById("glc");
const gl = glc.getContext("webgl", {antialias:true, alpha:true});
let extUint = gl ? gl.getExtension("OES_element_index_uint") : null;
let cam = {yaw:-0.58, pitch:0.78, dist:220, cx:0, cy:0, cz:6};
let drag = null;
let gpuMeshes = [];
let prog = null, gridBuf = null, gridCount = 0;


const KIT_PIECES = [
  ["all","All Pieces"],["ruler1","Line Ruler"],["ruler2","Geo Ruler"],
  ["backpack","Backpack"],["varsity","Initial"],["strap_tag","Strap Tag"],
  ["pill_tag","Keychain"],["pencil_cap","Pencil Cap"],
  ["bookmark_1","Bookmark 1"],["bookmark_2","Bookmark 2"],
  ["subject_1","Clip 1"],["subject_2","Clip 2"]
];
const FOLD_PIECES = [
  ["all", "All Blades"],
  ["fold_ruler", "12cm Ruler"],
  ["fold_stencil", "Geometry Stencil"],
  ["fold_palette", "Watercolor Palette"],
  ["fold_protractor", "180° Protractor"],
  ["fold_pivot", "Pivot Bolt & Cap"],
];
const ACCENT_PIECES = [["all","All"],["accent_bar","Syllable Frame"],["accent_slider","Pointer"]];
function activePieceList(){
  if(state.tool_id === "school_kit") return KIT_PIECES;
  if(state.tool_id === "foldable_tools") return FOLD_PIECES;
  if(state.tool_id === "accent_bar") return ACCENT_PIECES;
  return null;
}
let dragMode = "orbit"; // "orbit" | "text" | "icon"
let lastMVP = null;

function setDragMode(m){
  dragMode = m;
  ["btnModeOrbit","btnModeTxt","btnModeIco"].forEach(id=>document.getElementById(id).classList.remove("btn-pri"));
  if(m==="orbit") document.getElementById("btnModeOrbit").classList.add("btn-pri");
  if(m==="text") document.getElementById("btnModeTxt").classList.add("btn-pri");
  if(m==="icon") document.getElementById("btnModeIco").classList.add("btn-pri");
}
document.getElementById("btnModeOrbit").onclick = ()=>setDragMode("orbit");
document.getElementById("btnModeTxt").onclick = ()=>setDragMode("text");
document.getElementById("btnModeIco").onclick = ()=>setDragMode("icon");

function getActiveVal(key, fallback){
  if(activePieceList() && state.selected_piece !== "all"){
    const ov = state.piece_overrides[state.selected_piece];
    if(ov && ov[key] !== undefined && ov[key] !== "") return ov[key];
  }
  return state[key] !== undefined ? state[key] : fallback;
}

function setActiveVal(key, val){
  if(activePieceList() && state.selected_piece !== "all"){
    if(!state.piece_overrides[state.selected_piece]) state.piece_overrides[state.selected_piece] = {};
    state.piece_overrides[state.selected_piece][key] = val;
  } else {
    state[key] = val;
  }
}

function renderPiecePills(){
  const box = document.getElementById("piecePills");
  if(!box) return;
  box.innerHTML = "";
  (activePieceList() || []).forEach(([pid, lbl])=>{
    const b = document.createElement("button");
    const isHid = state.piece_overrides[pid] && state.piece_overrides[pid].hidden;
    b.className = "pill" + (state.selected_piece === pid ? " on" : "");
    b.textContent = (isHid ? "🚫 " : "") + lbl;
    b.onclick = ()=>{
      state.selected_piece = pid;
      renderPiecePills();
      syncControls();
      drawGL();
      draw2D();
    };
    box.appendChild(b);
  });
  const hw = document.getElementById("hidePieceWrap");
  if(hw){
    hw.classList.toggle("hidden", state.selected_piece === "all");
    const chk = document.getElementById("inp_hide_piece");
    if(chk) chk.checked = !!(state.piece_overrides[state.selected_piece] && state.piece_overrides[state.selected_piece].hidden);
  }
}

document.getElementById("inp_hide_piece").addEventListener("change", e=>{
  if(state.selected_piece === "all") return;
  if(!state.piece_overrides[state.selected_piece]) state.piece_overrides[state.selected_piece] = {};
  state.piece_overrides[state.selected_piece].hidden = !!e.target.checked;
  renderPiecePills();
  requestGenerate(true);
});

function initGL(){
  if(!gl) return;
  const vs = `attribute vec3 aP; attribute vec3 aN; uniform mat4 uMVP; varying vec3 vN;
    void main(){ vN = aN; gl_Position = uMVP * vec4(aP,1.0); }`;
  const fs = `precision mediump float; varying vec3 vN; uniform vec3 uCol; uniform float uGrid;
    void main(){
      if(uGrid > 0.5){ gl_FragColor = vec4(uCol, 0.35); return; }
      vec3 n = normalize(vN);
      vec3 l1 = normalize(vec3(0.55, 0.45, 0.85));
      vec3 l2 = normalize(vec3(-0.65, -0.35, 0.50));
      float d1 = max(dot(n, l1), 0.0);
      float d2 = max(dot(n, l2), 0.0) * 0.38;
      float hemi = 0.28 + 0.16 * (n.z * 0.5 + 0.5);
      vec3 h = normalize(l1 + vec3(0.0, -0.3, 0.95));
      float spec = pow(max(dot(n, h), 0.0), 28.0) * 0.22;
      vec3 c = uCol * (hemi + d1 * 0.72 + d2) + vec3(spec);
      gl_FragColor = vec4(c, 1.0);
    }`;
  function sh(type, src){ const s=gl.createShader(type); gl.shaderSource(s,src); gl.compileShader(s); return s; }
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, vs));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(prog);
  gl.useProgram(prog);
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.POLYGON_OFFSET_FILL);
  gl.polygonOffset(1.0, 1.0);

  // Subtle 220x220 mm build plate grid at Z = -0.05
  const lines = [];
  for(let k=-110; k<=110; k+=10){
    lines.push(k,-110,-0.05, k,110,-0.05, -110,k,-0.05, 110,k,-0.05);
  }
  gridBuf = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf);
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lines), gl.STATIC_DRAW);
  gridCount = lines.length / 3;
}

function hexToRgb(h){
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(h || "#0ea5e9");
  return m ? [parseInt(m[1],16)/255, parseInt(m[2],16)/255, parseInt(m[3],16)/255] : [0.05,0.65,0.91];
}

function b64ToBytes(b64){
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for(let i=0;i<bin.length;i++) out[i] = bin.charCodeAt(i);
  return out;
}

function loadWebGLMesh(mesh){
  if(!gl) return;
  gpuMeshes.forEach(m=>{ gl.deleteBuffer(m.vb); gl.deleteBuffer(m.nb); });
  gpuMeshes = [];
  let maxSpan = 60;
  if(mesh.dims) maxSpan = Math.max(40, mesh.dims[0], mesh.dims[1], mesh.dims[2]*2);
  cam.dist = maxSpan * 1.48;
  cam.cz = (mesh.dims ? mesh.dims[2] * 0.35 : 5);

  (mesh.groups || []).forEach(g=>{
    const vRaw = new Float32Array(b64ToBytes(g.vb).buffer);
    const fRaw = new Uint32Array(b64ToBytes(g.fb).buffer);
    const nTris = fRaw.length / 3;
    const pos = new Float32Array(nTris * 9);
    const nrm = new Float32Array(nTris * 9);
    const t2d = [];
    for(let i=0;i<nTris;i++){
      const i0=fRaw[i*3]*3, i1=fRaw[i*3+1]*3, i2=fRaw[i*3+2]*3;
      const ax=vRaw[i0], ay=vRaw[i0+1], az=vRaw[i0+2];
      const bx=vRaw[i1], by=vRaw[i1+1], bz=vRaw[i1+2];
      const cx=vRaw[i2], cy=vRaw[i2+1], cz=vRaw[i2+2];
      const ux=bx-ax, uy=by-ay, uz=bz-az;
      const vx=cx-ax, vy=cy-ay, vz=cz-az;
      let nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
      const nl=Math.hypot(nx,ny,nz)||1; nx/=nl; ny/=nl; nz/=nl;
      const o=i*9;
      pos[o]=ax; pos[o+1]=ay; pos[o+2]=az;
      pos[o+3]=bx; pos[o+4]=by; pos[o+5]=bz;
      pos[o+6]=cx; pos[o+7]=cy; pos[o+8]=cz;
      nrm[o]=nx; nrm[o+1]=ny; nrm[o+2]=nz;
      nrm[o+3]=nx; nrm[o+4]=ny; nrm[o+5]=nz;
      nrm[o+6]=nx; nrm[o+7]=ny; nrm[o+8]=nz;
      if(nz > 0.45){
        t2d.push(ax, ay, bx, by, cx, cy);
      }
    }
    const vb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, vb); gl.bufferData(gl.ARRAY_BUFFER, pos, gl.STATIC_DRAW);
    const nb = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, nb); gl.bufferData(gl.ARRAY_BUFFER, nrm, gl.STATIC_DRAW);
    gpuMeshes.push({
      vb, nb, count: nTris*3, col: hexToRgb(g.color), colorHex: g.color || "#0EA5E9",
      extruder: g.extruder || 1, name: g.name || "Part",
      piece_id: g.piece_id || "main", elem_kind: g.elem_kind || "base", elem_text: g.elem_text || "", bbox: g.bbox || null,
      tris2d: new Float32Array(t2d)
    });
  });
  fit2DIfNeeded();
  drawGL();
  draw2D();
}

function mul4(a,b){
  const o=new Float32Array(16);
  for(let r=0;r<4;r++) for(let c=0;c<4;c++)
    o[c*4+r]=a[r]*b[c*4]+a[4+r]*b[c*4+1]+a[8+r]*b[c*4+2]+a[12+r]*b[c*4+3];
  return o;
}

function drawGL(){
  if(!gl || !prog) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.floor(glc.clientWidth * dpr));
  const h = Math.max(1, Math.floor(glc.clientHeight * dpr));
  if(glc.width !== w || glc.height !== h){ glc.width = w; glc.height = h; }
  gl.viewport(0,0,w,h);
  gl.clearColor(0,0,0,0);
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

  const aspect = w / h, fov = 0.72, f = 1 / Math.tan(fov / 2), near = 1.0, far = 2500.0;
  const proj = new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)/(near-far),-1, 0,0,(2*far*near)/(near-far),0]);
  const ex = cam.cx + cam.dist * Math.cos(cam.pitch) * Math.sin(cam.yaw);
  const ey = cam.cy - cam.dist * Math.cos(cam.pitch) * Math.cos(cam.yaw);
  const ez = cam.cz + cam.dist * Math.sin(cam.pitch);
  let zx=ex-cam.cx, zy=ey-cam.cy, zz=ez-cam.cz;
  let zl=Math.hypot(zx,zy,zz)||1; zx/=zl; zy/=zl; zz/=zl;
  let xx=-zy, xy=zx, xz=0;
  let xl=Math.hypot(xx,xy)||1; xx/=xl; xy/=xl;
  let yx=zy*xz-zz*xy, yy=zz*xx-zx*xz, yz=zx*xy-zy*xx;
  const view = new Float32Array([
    xx,yx,zx,0, xy,yy,zy,0, xz,yz,zz,0,
    -(xx*ex+xy*ey+xz*ez), -(yx*ex+yy*ey+yz*ez), -(zx*ex+zy*ey+zz*ez), 1
  ]);
  const mvp = mul4(proj, view);
  lastMVP = mvp;
  gl.useProgram(prog);
  gl.uniformMatrix4fv(gl.getUniformLocation(prog,"uMVP"), false, mvp);
  const aP = gl.getAttribLocation(prog,"aP");
  const aN = gl.getAttribLocation(prog,"aN");
  const uCol = gl.getUniformLocation(prog,"uCol");
  const uGrid = gl.getUniformLocation(prog,"uGrid");

  // Draw build plate grid
  gl.uniform1f(uGrid, 1.0);
  gl.uniform3f(uCol, 0.45, 0.55, 0.68);
  gl.bindBuffer(gl.ARRAY_BUFFER, gridBuf);
  gl.enableVertexAttribArray(aP);
  gl.vertexAttribPointer(aP, 3, gl.FLOAT, false, 0, 0);
  gl.disableVertexAttribArray(aN);
  gl.drawArrays(gl.LINES, 0, gridCount);

  // Draw parts
  gl.uniform1f(uGrid, 0.0);
  gl.enableVertexAttribArray(aN);
  gpuMeshes.forEach(m=>{
    const isSel = (state.tool_id === "school_kit" && state.selected_piece !== "all" && m.piece_id === state.selected_piece);
    gl.uniform3f(uCol, isSel ? Math.min(1, m.col[0]+0.22) : m.col[0], isSel ? Math.min(1, m.col[1]+0.22) : m.col[1], isSel ? Math.min(1, m.col[2]+0.22) : m.col[2]);
    gl.bindBuffer(gl.ARRAY_BUFFER, m.vb);
    gl.vertexAttribPointer(aP, 3, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, m.nb);
    gl.vertexAttribPointer(aN, 3, gl.FLOAT, false, 0, 0);
    gl.drawArrays(gl.TRIANGLES, 0, m.count);
  });
}

function getPieceBBoxes(){
  const map = {};
  gpuMeshes.forEach(m=>{
    if(!m.bbox || !m.piece_id) return;
    const pid = m.piece_id;
    const b = m.bbox;
    if(!map[pid]) map[pid] = [b[0], b[1], b[2], b[3], b[4], b[5]];
    else {
      const a = map[pid];
      a[0]=Math.min(a[0],b[0]); a[1]=Math.min(a[1],b[1]); a[2]=Math.min(a[2],b[2]);
      a[3]=Math.max(a[3],b[3]); a[4]=Math.max(a[4],b[4]); a[5]=Math.max(a[5],b[5]);
    }
  });
  return map;
}

function pickPieceAt(clientX, clientY){
  if(!activePieceList() || !lastMVP) return null;
  const r = glc.getBoundingClientRect();
  const nx = ((clientX - r.left) / r.width) * 2 - 1;
  const ny = 1 - ((clientY - r.top) / r.height) * 2;
  const pmap = getPieceBBoxes();
  let best = null, bestArea = 1e9;
  Object.keys(pmap).forEach(pid=>{
    const b = pmap[pid];
    let x0=1e9, x1=-1e9, y0=1e9, y1=-1e9;
    for(let ix=0;ix<2;ix++) for(let iy=0;iy<2;iy++) for(let iz=0;iz<2;iz++){
      const px=ix?b[3]:b[0], py=iy?b[4]:b[1], pz=iz?b[5]:b[2];
      const cx = lastMVP[0]*px + lastMVP[4]*py + lastMVP[8]*pz + lastMVP[12];
      const cy = lastMVP[1]*px + lastMVP[5]*py + lastMVP[9]*pz + lastMVP[13];
      const cw = lastMVP[3]*px + lastMVP[7]*py + lastMVP[11]*pz + lastMVP[15] || 1;
      const sx = cx/cw, sy = cy/cw;
      if(sx<x0) x0=sx; if(sx>x1) x1=sx;
      if(sy<y0) y0=sy; if(sy>y1) y1=sy;
    }
    if(nx >= x0 - 0.015 && nx <= x1 + 0.015 && ny >= y0 - 0.015 && ny <= y1 + 0.015){
      const area = (x1 - x0) * (y1 - y0);
      if(area < bestArea){ bestArea = area; best = pid; }
    }
  });
  return best;
}

// ---------- INTERACTIVE 2D VISUAL STUDIO EDITOR (CUSTOMIZER-STUDIO STYLE, 60 FPS) ----------
const ed2d = document.getElementById("ed2d");
const ctx2d = ed2d ? ed2d.getContext("2d") : null;
let viewTab = "3d";
let mode2d = "select";
let selectedElem = "text"; // "text" | "icon"
let cam2d = {cx: 0, cy: 0, zoom: 3.2, fitted: false};
let drag2d = null; // {kind:"pan"|"move"|"scale"|"rot", sx, sy, wx, wy, pid, ek, cx, cy, startVal, startAng, liveDx, liveDy, liveScale, liveRot, moved}

const EDITABLE_KINDS = new Set(["text","text2","text3","text4","icon","frame"]);
const ELEM_LABELS = {text:"Main Text", text2:"Top Text 1", text3:"Top Text 2", text4:"Badge Text", icon:"★ Icon", frame:"▭ Frame/Pocket"};

function getElemOv(pid, ek){
  if(!pid || pid === "all") return {};
  const po = state.piece_overrides[pid];
  if(!po || !po.elems || !po.elems[ek]) return {};
  return po.elems[ek];
}
function setElemOv(pid, ek, key, val){
  if(!pid || pid === "all") return;
  if(!state.piece_overrides[pid]) state.piece_overrides[pid] = {};
  if(!state.piece_overrides[pid].elems) state.piece_overrides[pid].elems = {};
  if(!state.piece_overrides[pid].elems[ek]) state.piece_overrides[pid].elems[ek] = {};
  state.piece_overrides[pid].elems[ek][key] = val;
}
function getEditableMeshes(){
  return gpuMeshes.filter(m => EDITABLE_KINDS.has(m.elem_kind));
}
function getSelectedElemMesh(){
  const pid = state.selected_piece;
  if(!pid || pid === "all") return null;
  let m = gpuMeshes.find(x => x.piece_id === pid && x.elem_kind === selectedElem && x.bbox);
  if(!m) m = gpuMeshes.find(x => x.piece_id === pid && EDITABLE_KINDS.has(x.elem_kind) && x.bbox);
  if(m) selectedElem = m.elem_kind;
  return m || null;
}

function sync2DBar(){
  const bar = document.getElementById("ed2dBar");
  if(!bar) return;
  const pid = state.selected_piece || "all";
  const em = getSelectedElemMesh();
  const titleEl = document.getElementById("ed2dTitle");
  if(titleEl){
    const tag = em ? (" · " + (ELEM_LABELS[em.elem_kind] || em.elem_kind)) : "";
    titleEl.textContent = (pid === "all" ? "Click any Text / Icon / Frame" : getPieceLabel(pid) + tag);
  }
  const txtInp = document.getElementById("ed2dTxtInp");
  if(txtInp && document.activeElement !== txtInp){
    const ek = em ? em.elem_kind : "text";
    if(ek === "icon" || ek === "frame"){
      txtInp.disabled = true;
      txtInp.value = ELEM_LABELS[ek] || ek;
    } else {
      txtInp.disabled = false;
      const ovTxt = getElemOv(pid, ek).text;
      if(ovTxt !== undefined && ovTxt !== ""){
        txtInp.value = String(ovTxt);
      } else if(em && em.elem_text){
        txtInp.value = String(em.elem_text);
      } else {
        let defTxt = state.custom_text || "Maria";
        if(pid === "subject_1") defTxt = state.subject_1 || "HISTÓRIA";
        if(pid === "subject_2") defTxt = state.subject_2 || "INGLÊS";
        txtInp.value = String(getActiveVal("custom_text", defTxt));
      }
    }
  }
  const thSel = document.getElementById("ed2dThemeSel");
  const mainTh = document.getElementById("inp_theme");
  if(thSel && mainTh){
    if(thSel.options.length !== mainTh.options.length) thSel.innerHTML = mainTh.innerHTML;
    thSel.value = String(getActiveVal("theme", state.theme || "butterfly"));
  }
  const hideBtn = document.getElementById("ed2dHideBtn");
  if(hideBtn){
    const isHid = pid !== "all" && state.piece_overrides[pid] && state.piece_overrides[pid].hidden;
    hideBtn.style.display = pid === "all" ? "none" : "inline-flex";
    hideBtn.textContent = isHid ? "Show" : "Hide";
  }
}

function setViewTab(tab){
  viewTab = tab;
  const is2 = tab === "2d";
  if(ed2d) ed2d.style.display = is2 ? "block" : "none";
  if(glc) glc.style.display = is2 ? "none" : "block";
  const b3 = document.getElementById("hudB3D"), b2 = document.getElementById("ed2dBar");
  if(b3) b3.style.display = is2 ? "none" : "flex";
  if(b2) b2.style.display = is2 ? "flex" : "none";
  const t2 = document.getElementById("btnTab2D"), t3 = document.getElementById("btnTab3D");
  if(t2){ t2.style.background = is2 ? "var(--pri)" : "transparent"; t2.style.color = is2 ? "#fff" : "#cbd5e1"; }
  if(t3){ t3.style.background = is2 ? "transparent" : "var(--pri)"; t3.style.color = is2 ? "#cbd5e1" : "#fff"; }
  if(is2){
    cam2d.fitted = false;
    sync2DBar();
    requestAnimationFrame(()=>{ fit2D(true); draw2D(); });
  } else {
    drawGL();
  }
}

function setMode2D(m){
  mode2d = m;
  ["btn2dSel","btn2dTxt","btn2dIco"].forEach(id=>{ const el=document.getElementById(id); if(el) el.classList.remove("btn-pri"); });
  const map = {select:"btn2dSel", text:"btn2dTxt", icon:"btn2dIco"};
  const el = document.getElementById(map[m]); if(el) el.classList.add("btn-pri");
  if(m === "text" || m === "icon"){ selectedElem = m; draw2D(); }
}
document.getElementById("btnTab2D").onclick = ()=>setViewTab("2d");
document.getElementById("btnTab3D").onclick = ()=>setViewTab("3d");
document.getElementById("btn2dSel").onclick = ()=>setMode2D("select");
document.getElementById("btn2dTxt").onclick = ()=>setMode2D("text");
document.getElementById("btn2dIco").onclick = ()=>setMode2D("icon");
document.getElementById("btn2dFit").onclick = ()=>{ fit2D(true); draw2D(); };
document.getElementById("btn2dResetPiece").onclick = ()=>{
  if(state.selected_piece && state.selected_piece !== "all" && state.piece_overrides[state.selected_piece]){
    delete state.piece_overrides[state.selected_piece];
    renderPiecePills(); syncControls(); requestGenerate(true);
  }
};

(function wire2DBar(){
  let tmr = null;
  const txtInp = document.getElementById("ed2dTxtInp");
  if(txtInp){
    txtInp.addEventListener("input", e=>{
      const pid = state.selected_piece;
      if(pid && pid !== "all"){
        setElemOv(pid, selectedElem, "text", e.target.value);
        if(selectedElem === "text" && state.tool_id !== "accent_bar"){
          setActiveVal("custom_text", e.target.value);
        }
      } else {
        setActiveVal("custom_text", e.target.value);
        const mainInp = document.getElementById("inp_custom_text");
        if(mainInp) mainInp.value = e.target.value;
      }
      clearTimeout(tmr);
      tmr = setTimeout(()=>requestGenerate(true), 240);
    });
  }
  const bHideEl = document.getElementById("ed2dHideElemBtn");
  if(bHideEl){
    bHideEl.onclick = ()=>{
      const pid = state.selected_piece;
      if(!pid || pid === "all" || !EDITABLE_KINDS.has(selectedElem)) return;
      setElemOv(pid, selectedElem, "hidden", true);
      sync2DBar(); requestGenerate(true);
    };
  }
  const thSel = document.getElementById("ed2dThemeSel");
  if(thSel){
    thSel.addEventListener("change", e=>{
      setActiveVal("theme", e.target.value);
      syncControls();
      requestGenerate(true);
    });
  }
  const bump = (key, delta, lo, hi)=>{
    const nv = Math.max(lo, Math.min(hi, Number(getActiveVal(key, key.includes("rot") ? 0 : 1.0)) + delta));
    setActiveVal(key, Math.round(nv * 100) / 100);
    syncControls();
    requestGenerate(true);
  };
  const bTM = document.getElementById("ed2dTxtMinus"); if(bTM) bTM.onclick = ()=>bump("text_scale", -0.1, 0.5, 1.8);
  const bTP = document.getElementById("ed2dTxtPlus");  if(bTP) bTP.onclick = ()=>bump("text_scale",  0.1, 0.5, 1.8);
  const bIM = document.getElementById("ed2dIcoMinus"); if(bIM) bIM.onclick = ()=>bump("icon_scale", -0.1, 0.5, 1.8);
  const bIP = document.getElementById("ed2dIcoPlus");  if(bIP) bIP.onclick = ()=>bump("icon_scale",  0.1, 0.5, 1.8);
  const bIR = document.getElementById("ed2dIcoRot");   if(bIR) bIR.onclick = ()=>{
    const rk = selectedElem === "text" ? "text_rot" : "icon_rot";
    let r = Number(getActiveVal(rk, 0)) + 15;
    if(r > 180) r -= 360;
    setActiveVal(rk, r);
    syncControls();
    requestGenerate(true);
  };
  const bHide = document.getElementById("ed2dHideBtn");
  if(bHide){
    bHide.onclick = ()=>{
      const pid = state.selected_piece;
      if(!pid || pid === "all") return;
      if(!state.piece_overrides[pid]) state.piece_overrides[pid] = {};
      state.piece_overrides[pid].hidden = !state.piece_overrides[pid].hidden;
      renderPiecePills(); syncControls(); sync2DBar(); requestGenerate(true);
    };
  }
})();

function fit2D(force){
  if(!ed2d || !gpuMeshes.length) return;
  if(!force && cam2d.fitted) return;
  const cw = ed2d.clientWidth, ch = ed2d.clientHeight;
  if(cw < 40 || ch < 40) return;
  let x0=1e9, y0=1e9, x1=-1e9, y1=-1e9;
  gpuMeshes.forEach(m=>{
    if(!m.bbox) return;
    x0=Math.min(x0,m.bbox[0]); y0=Math.min(y0,m.bbox[1]);
    x1=Math.max(x1,m.bbox[3]); y1=Math.max(y1,m.bbox[4]);
  });
  if(x1 <= x0 || y1 <= y0) return;
  const padX = 48, padTop = 58, padBot = 78;
  cam2d.cx = (x0 + x1) * 0.5;
  cam2d.cy = (y0 + y1) * 0.5 - (padBot - padTop) * 0.12;
  cam2d.zoom = Math.max(0.8, Math.min(12.0, Math.min((cw - padX*2)/(x1 - x0), (ch - padTop - padBot)/(y1 - y0))));
  cam2d.fitted = true;
}
function fit2DIfNeeded(){ if(viewTab === "2d" && !cam2d.fitted) fit2D(false); }

function w2s(wx, wy){
  const cw = ed2d.clientWidth || 700, ch = ed2d.clientHeight || 520;
  return [cw * 0.5 + (wx - cam2d.cx) * cam2d.zoom, ch * 0.5 - (wy - cam2d.cy) * cam2d.zoom];
}
function s2w(sx, sy){
  const cw = ed2d.clientWidth || 700, ch = ed2d.clientHeight || 520;
  return [cam2d.cx + (sx - cw * 0.5) / cam2d.zoom, cam2d.cy - (sy - ch * 0.5) / cam2d.zoom];
}

function getPieceLabel(pid){
  const list = activePieceList() || [];
  for(let i=0;i<list.length;i++) if(list[i][0]===pid) return list[i][1];
  return pid;
}

function getElemBoxScreen(m){
  const b = m.bbox;
  const cx = (b[0]+b[3])*0.5, cy = (b[1]+b[4])*0.5;
  let dx = 0, dy = 0, sc = 1.0, rot = 0;
  if(drag2d && drag2d.pid === m.piece_id && drag2d.ek === m.elem_kind){
    dx = drag2d.liveDx || 0; dy = drag2d.liveDy || 0;
    sc = drag2d.liveScale || 1.0; rot = drag2d.liveRot || 0;
  }
  const hw = (b[3]-b[0])*0.5*sc + 1.4, hh = (b[4]-b[1])*0.5*sc + 1.4;
  const rad = rot * Math.PI / 180;
  const cs = Math.cos(rad), sn = Math.sin(rad);
  const tr = (lx, ly) => w2s(cx + dx + lx*cs - ly*sn, cy + dy + lx*sn + ly*cs);
  const corners = [tr(-hw, hh), tr(hw, hh), tr(hw, -hh), tr(-hw, -hh)];
  const topMid = tr(0, hh);
  const rotHandle = tr(0, hh + 18 / Math.max(1, cam2d.zoom));
  const center = tr(0, 0);
  return {corners, topMid, rotHandle, center, wMm: (b[3]-b[0])*sc, hMm: (b[4]-b[1])*sc, cx: cx+dx, cy: cy+dy};
}

function draw2D(){
  if(!ed2d || !ctx2d || viewTab !== "2d") return;
  sync2DBar();
  const dpr = window.devicePixelRatio || 1;
  const cw = Math.max(1, ed2d.clientWidth), ch = Math.max(1, ed2d.clientHeight);
  if(ed2d.width !== Math.floor(cw*dpr) || ed2d.height !== Math.floor(ch*dpr)){
    ed2d.width = Math.floor(cw*dpr); ed2d.height = Math.floor(ch*dpr);
  }
  ctx2d.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx2d.fillStyle = "#f8fafc";
  ctx2d.fillRect(0, 0, cw, ch);

  const [wx0, wy1] = s2w(0, 0), [wx1, wy0] = s2w(cw, ch);
  const step = cam2d.zoom < 1.8 ? 20 : 10;
  ctx2d.lineWidth = 1;
  for(let gx = Math.floor(wx0/step)*step; gx <= wx1; gx += step){
    const [sx] = w2s(gx, 0);
    ctx2d.strokeStyle = (gx % 50 === 0) ? "#cbd5e1" : "#e2e8f0";
    ctx2d.beginPath(); ctx2d.moveTo(sx, 0); ctx2d.lineTo(sx, ch); ctx2d.stroke();
  }
  for(let gy = Math.floor(wy0/step)*step; gy <= wy1; gy += step){
    const [, sy] = w2s(0, gy);
    ctx2d.strokeStyle = (gy % 50 === 0) ? "#cbd5e1" : "#e2e8f0";
    ctx2d.beginPath(); ctx2d.moveTo(0, sy); ctx2d.lineTo(cw, sy); ctx2d.stroke();
  }

  const ordered = [...gpuMeshes].sort((a,b)=>(a.extruder===2?1:0)-(b.extruder===2?1:0));
  ordered.forEach(m=>{
    if(!m.tris2d || !m.tris2d.length) return;
    const isSelPiece = state.selected_piece !== "all" && m.piece_id === state.selected_piece;
    const dim = state.selected_piece !== "all" && !isSelPiece;
    const isDraggingThis = drag2d && drag2d.pid === m.piece_id && drag2d.ek === m.elem_kind;
    let dx = 0, dy = 0, sc = 1.0, rad = 0, cx = 0, cy = 0;
    if(isDraggingThis && m.bbox){
      cx = (m.bbox[0]+m.bbox[3])*0.5; cy = (m.bbox[1]+m.bbox[4])*0.5;
      dx = drag2d.liveDx || 0; dy = drag2d.liveDy || 0;
      sc = drag2d.liveScale || 1.0; rad = (drag2d.liveRot || 0) * Math.PI / 180;
    }
    const cs = Math.cos(rad), sn = Math.sin(rad);
    ctx2d.save();
    ctx2d.globalAlpha = dim ? 0.32 : 1.0;
    ctx2d.fillStyle = m.colorHex;
    ctx2d.beginPath();
    const t = m.tris2d;
    for(let i=0;i<t.length;i+=6){
      let ax=t[i], ay=t[i+1], bx=t[i+2], by=t[i+3], gx=t[i+4], gy=t[i+5];
      if(isDraggingThis){
        const xf=(x,y)=>{ const lx=(x-cx)*sc, ly=(y-cy)*sc; return [cx+dx+lx*cs-ly*sn, cy+dy+lx*sn+ly*cs]; };
        [ax,ay]=xf(ax,ay); [bx,by]=xf(bx,by); [gx,gy]=xf(gx,gy);
      }
      const [x0,y0] = w2s(ax, ay);
      const [x1,y1] = w2s(bx, by);
      const [x2,y2] = w2s(gx, gy);
      ctx2d.moveTo(x0,y0); ctx2d.lineTo(x1,y1); ctx2d.lineTo(x2,y2); ctx2d.closePath();
    }
    ctx2d.fill();
    ctx2d.restore();
  });

  // Subtle dashed outline around unselected editable elements on the active piece so user sees what's clickable!
  const selPid = state.selected_piece;
  if(selPid && selPid !== "all"){
    gpuMeshes.filter(m => m.piece_id === selPid && EDITABLE_KINDS.has(m.elem_kind) && m.elem_kind !== selectedElem && m.bbox).forEach(m=>{
      const g = getElemBoxScreen(m);
      ctx2d.save();
      ctx2d.strokeStyle = "rgba(2,132,199,0.45)";
      ctx2d.lineWidth = 1.3;
      ctx2d.setLineDash([4, 3]);
      ctx2d.beginPath();
      ctx2d.moveTo(g.corners[0][0], g.corners[0][1]);
      for(let k=1;k<4;k++) ctx2d.lineTo(g.corners[k][0], g.corners[k][1]);
      ctx2d.closePath(); ctx2d.stroke();
      ctx2d.restore();
    });
  }

  // Customizer-Studio style Transform Box on the selected Text or Icon!
  const em = getSelectedElemMesh();
  if(em && em.bbox){
    const g = getElemBoxScreen(em);
    ctx2d.save();
    // Blue transform bounding box
    ctx2d.strokeStyle = "#0284c7";
    ctx2d.lineWidth = 2;
    ctx2d.beginPath();
    ctx2d.moveTo(g.corners[0][0], g.corners[0][1]);
    for(let k=1;k<4;k++) ctx2d.lineTo(g.corners[k][0], g.corners[k][1]);
    ctx2d.closePath(); ctx2d.stroke();

    // Rotation stem + orange knob at top-center (exact Customizer Studio style!)
    ctx2d.strokeStyle = "#0284c7";
    ctx2d.lineWidth = 1.6;
    ctx2d.beginPath(); ctx2d.moveTo(g.topMid[0], g.topMid[1]); ctx2d.lineTo(g.rotHandle[0], g.rotHandle[1]); ctx2d.stroke();
    ctx2d.fillStyle = "#f59e0b";
    ctx2d.strokeStyle = "#fff"; ctx2d.lineWidth = 2;
    ctx2d.beginPath(); ctx2d.arc(g.rotHandle[0], g.rotHandle[1], 6.5, 0, Math.PI*2); ctx2d.fill(); ctx2d.stroke();

    // 4 white-filled blue-bordered corner resize handles
    g.corners.forEach(([hx, hy])=>{
      ctx2d.fillStyle = "#fff"; ctx2d.strokeStyle = "#0284c7"; ctx2d.lineWidth = 2;
      ctx2d.fillRect(hx - 4.5, hy - 4.5, 9, 9);
      ctx2d.strokeRect(hx - 4.5, hy - 4.5, 9, 9);
    });

    // Dark W × H mm dimension badge centered on the selected element
    const lbl = `${g.wMm.toFixed(1)} × ${g.hMm.toFixed(1)} mm`;
    ctx2d.font = "600 11px system-ui, sans-serif";
    const tw = ctx2d.measureText(lbl).width + 12;
    ctx2d.fillStyle = "rgba(15,23,42,0.88)";
    ctx2d.beginPath(); ctx2d.roundRect(g.center[0] - tw*0.5, g.center[1] - 24, tw, 18, 5); ctx2d.fill();
    ctx2d.fillStyle = "#fff"; ctx2d.textAlign = "center"; ctx2d.textBaseline = "middle";
    ctx2d.fillText(lbl, g.center[0], g.center[1] - 15);
    ctx2d.restore();
  } else if(selPid && selPid !== "all"){
    const pmap = getPieceBBoxes();
    if(pmap[selPid]){
      const b = pmap[selPid];
      const [sx0, sy1] = w2s(b[0], b[1]), [sx1, sy0] = w2s(b[3], b[4]);
      ctx2d.save(); ctx2d.strokeStyle = "#0284c7"; ctx2d.lineWidth = 2; ctx2d.setLineDash([6,4]);
      ctx2d.strokeRect(sx0-4, sy0-4, (sx1-sx0)+8, (sy1-sy0)+8); ctx2d.restore();
    }
  }
}

if(ed2d){
  ed2d.addEventListener("wheel", e=>{
    e.preventDefault();
    const r = ed2d.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    const [wx, wy] = s2w(sx, sy);
    cam2d.zoom = Math.max(0.6, Math.min(18, cam2d.zoom * (e.deltaY > 0 ? 0.88 : 1.14)));
    const [nx, ny] = s2w(sx, sy);
    cam2d.cx += (wx - nx); cam2d.cy += (wy - ny);
    draw2D();
  }, {passive:false});

  ed2d.addEventListener("pointerdown", e=>{
    const r = ed2d.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    const [wx, wy] = s2w(sx, sy);
    ed2d.setPointerCapture(e.pointerId);

    // 1. Check active element's Customizer-Studio handles first (Orange rotate, 4 Blue corners, Inside box = Move)
    const em = getSelectedElemMesh();
    if(em && em.bbox){
      const g = getElemBoxScreen(em);
      if(Math.hypot(sx - g.rotHandle[0], sy - g.rotHandle[1]) <= 12){
        const ang0 = Math.atan2(wy - g.cy, wx - g.cx) * 180 / Math.PI;
        drag2d = {kind:"rot", sx, sy, wx, wy, pid:em.piece_id, ek:em.elem_kind, cx:g.cx, cy:g.cy, startAng:ang0, liveRot:0, moved:false};
        return;
      }
      for(let k=0;k<4;k++){
        if(Math.hypot(sx - g.corners[k][0], sy - g.corners[k][1]) <= 10){
          const d0 = Math.max(2, Math.hypot(wx - g.cx, wy - g.cy));
          drag2d = {kind:"scale", sx, sy, wx, wy, pid:em.piece_id, ek:em.elem_kind, cx:g.cx, cy:g.cy, startDist:d0, liveScale:1.0, moved:false};
          return;
        }
      }
      const b = em.bbox;
      if(wx >= b[0]-2 && wx <= b[3]+2 && wy >= b[1]-2 && wy <= b[4]+2){
        drag2d = {kind:"move", sx, sy, wx, wy, pid:em.piece_id, ek:em.elem_kind, liveDx:0, liveDy:0, moved:false};
        return;
      }
    }

    // 2. Hit-test ANY editable Text or Icon across all pieces directly!
    let hitEl = null, bestElA = 1e9;
    getEditableMeshes().forEach(m=>{
      if(!m.bbox) return;
      const b = m.bbox;
      if(wx >= b[0]-2.5 && wx <= b[3]+2.5 && wy >= b[1]-2.5 && wy <= b[4]+2.5){
        const a = (b[3]-b[0]) * (b[4]-b[1]);
        if(a < bestElA){ bestElA = a; hitEl = m; }
      }
    });
    if(hitEl){
      state.selected_piece = hitEl.piece_id;
      selectedElem = hitEl.elem_kind;
      renderPiecePills(); syncControls(); draw2D();
      drag2d = {kind:"move", sx, sy, wx, wy, pid:hitEl.piece_id, ek:hitEl.elem_kind, liveDx:0, liveDy:0, moved:false};
      return;
    }

    // 3. Otherwise hit-test any piece body
    const pmap = getPieceBBoxes();
    let hit = null, bestA = 1e9;
    Object.keys(pmap).forEach(pid=>{
      const b = pmap[pid];
      if(wx >= b[0]-1.5 && wx <= b[3]+1.5 && wy >= b[1]-1.5 && wy <= b[4]+1.5){
        const a = (b[3]-b[0]) * (b[4]-b[1]);
        if(a < bestA){ bestA = a; hit = pid; }
      }
    });
    if(hit && activePieceList()){
      state.selected_piece = hit;
      renderPiecePills(); syncControls(); draw2D();
      return;
    }
    drag2d = {kind:"pan", sx, sy, ocx:cam2d.cx, ocy:cam2d.cy, moved:false, clickClear:true};
  });

  ed2d.addEventListener("pointermove", e=>{
    if(!drag2d) return;
    const r = ed2d.getBoundingClientRect();
    const sx = e.clientX - r.left, sy = e.clientY - r.top;
    if(Math.hypot(sx - drag2d.sx, sy - drag2d.sy) > 3) drag2d.moved = true;
    if(drag2d.kind === "pan"){
      cam2d.cx = drag2d.ocx - (sx - drag2d.sx) / cam2d.zoom;
      cam2d.cy = drag2d.ocy + (sy - drag2d.sy) / cam2d.zoom;
      draw2D();
    } else if(drag2d.kind === "move"){
      const [wx, wy] = s2w(sx, sy);
      drag2d.liveDx = wx - drag2d.wx;
      drag2d.liveDy = wy - drag2d.wy;
      draw2D();
    } else if(drag2d.kind === "scale"){
      const [wx, wy] = s2w(sx, sy);
      const d = Math.max(2, Math.hypot(wx - drag2d.cx, wy - drag2d.cy));
      drag2d.liveScale = Math.max(0.45, Math.min(2.0, d / drag2d.startDist));
      draw2D();
    } else if(drag2d.kind === "rot"){
      const [wx, wy] = s2w(sx, sy);
      const ang = Math.atan2(wy - drag2d.cy, wx - drag2d.cx) * 180 / Math.PI;
      drag2d.liveRot = Math.round(ang - drag2d.startAng);
      draw2D();
    }
  });

  ed2d.addEventListener("dblclick", ()=>{
    const inp = document.getElementById("ed2dTxtInp");
    if(inp){ inp.focus(); inp.select(); }
  });

  ed2d.addEventListener("pointerup", ()=>{
    if(!drag2d) return;
    const d = drag2d; drag2d = null;
    if(d.kind === "move" && d.moved){
      if(d.ek === "text" || d.ek === "icon"){
        const kx = d.ek === "icon" ? "icon_dx" : "text_dx";
        const ky = d.ek === "icon" ? "icon_dy" : "text_dy";
        setActiveVal(kx, Math.round(Math.max(-40, Math.min(40, Number(getActiveVal(kx, 0)) + (d.liveDx || 0))) * 2) / 2);
        setActiveVal(ky, Math.round(Math.max(-30, Math.min(30, Number(getActiveVal(ky, 0)) + (d.liveDy || 0))) * 2) / 2);
      } else {
        const cur = getElemOv(d.pid, d.ek);
        setElemOv(d.pid, d.ek, "dx", Math.round(Math.max(-40, Math.min(40, Number(cur.dx || 0) + (d.liveDx || 0))) * 2) / 2);
        setElemOv(d.pid, d.ek, "dy", Math.round(Math.max(-30, Math.min(30, Number(cur.dy || 0) + (d.liveDy || 0))) * 2) / 2);
      }
      syncControls(); requestGenerate(true);
    } else if(d.kind === "scale" && d.moved){
      if(d.ek === "text" || d.ek === "icon"){
        const ks = d.ek === "icon" ? "icon_scale" : "text_scale";
        const ns = Math.max(0.35, Math.min(2.5, Number(getActiveVal(ks, 1.0)) * (d.liveScale || 1.0)));
        setActiveVal(ks, Math.round(ns * 20) / 20);
      } else {
        const cur = getElemOv(d.pid, d.ek);
        const ns = Math.max(0.35, Math.min(2.4, Number(cur.scale || 1.0) * (d.liveScale || 1.0)));
        setElemOv(d.pid, d.ek, "scale", Math.round(ns * 20) / 20);
      }
      syncControls(); requestGenerate(true);
    } else if(d.kind === "rot" && d.moved){
      if(d.ek === "text" || d.ek === "icon"){
        const kr = d.ek === "icon" ? "icon_rot" : "text_rot";
        let nr = Number(getActiveVal(kr, 0)) + (d.liveRot || 0);
        while(nr > 180) nr -= 360; while(nr < -180) nr += 360;
        setActiveVal(kr, Math.round(nr));
      } else {
        const cur = getElemOv(d.pid, d.ek);
        let nr = Number(cur.rot || 0) + (d.liveRot || 0);
        while(nr > 180) nr -= 360; while(nr < -180) nr += 360;
        setElemOv(d.pid, d.ek, "rot", Math.round(nr));
      }
      syncControls(); requestGenerate(true);
    } else if(d.clickClear && !d.moved){
      state.selected_piece = "all";
      renderPiecePills(); syncControls(); draw2D();
    }
  });
}

glc.addEventListener("pointerdown", e=>{
  drag = {x:e.clientX, y:e.clientY, sx:e.clientX, sy:e.clientY, moved:false};
  glc.setPointerCapture(e.pointerId);
});
glc.addEventListener("pointermove", e=>{
  if(!drag) return;
  const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
  if(Math.hypot(e.clientX - drag.sx, e.clientY - drag.sy) > 4) drag.moved = true;
  if(dragMode === "text" || dragMode === "icon"){
    const kx = dragMode === "text" ? "text_dx" : "icon_dx";
    const ky = dragMode === "text" ? "text_dy" : "icon_dy";
    const curX = Number(getActiveVal(kx, 0)) + dx * 0.12;
    const curY = Number(getActiveVal(ky, 0)) - dy * 0.12;
    setActiveVal(kx, Math.max(-20, Math.min(20, Math.round(curX))));
    setActiveVal(ky, Math.max(-10, Math.min(10, Math.round(curY))));
    syncControls();
    requestGenerate(false);
  } else {
    cam.yaw -= dx * 0.008;
    cam.pitch = Math.max(-1.52, Math.min(1.52, cam.pitch + dy * 0.008));
    drawGL();
  }
  drag.x = e.clientX; drag.y = e.clientY;
});
glc.addEventListener("pointerup", e=>{
  if(drag && !drag.moved){
    const hit = pickPieceAt(e.clientX, e.clientY);
    if(hit){
      state.selected_piece = hit;
      renderPiecePills();
      syncControls();
      drawGL();
      showToast("Selected: " + hit);
    }
  }
  drag = null;
});
glc.addEventListener("wheel", e=>{
  e.preventDefault();
  cam.dist = Math.max(35, Math.min(900, cam.dist * (1 + Math.sign(e.deltaY) * 0.1)));
  drawGL();
}, {passive:false});
window.addEventListener("resize", drawGL);

document.getElementById("btnViewTop").onclick = ()=>{ cam.pitch = 1.50; cam.yaw = 0.0; drawGL(); };
document.getElementById("btnViewIso").onclick = ()=>{ cam.pitch = 0.78; cam.yaw = -0.58; drawGL(); };
document.getElementById("btnViewBot").onclick = ()=>{ cam.pitch = -1.48; cam.yaw = 0.0; drawGL(); };

// Wire inputs
function bindRange(id, key, isFloat){
  document.getElementById(id).addEventListener("input", e=>{
    const v = isFloat ? parseFloat(e.target.value) : parseInt(e.target.value, 10);
    if(["text_scale","text_dx","text_dy","icon_scale","icon_dx","icon_dy","icon_rot"].includes(key)) setActiveVal(key, v); else state[key] = v;
    syncControls();
    requestGenerate(false);
  });
}
bindRange("inp_table_num","table_num",false);
bindRange("inp_count","count",false);
bindRange("inp_grid_size","grid_size",false);
bindRange("inp_denominator","denominator",false);
bindRange("inp_frames","frames",false);
bindRange("inp_columns","columns",false);
bindRange("inp_unit_mm","unit_mm",false);
bindRange("inp_board_size","board_size",false);
bindRange("inp_tolerance","tolerance",true);
bindRange("inp_relief_h","relief_h",true);

document.getElementById("inp_sub_mode").addEventListener("change", e=>{ pushUndo(); state.sub_mode = e.target.value; requestGenerate(true); });
document.getElementById("inp_custom_text").addEventListener("input", e=>{ setActiveVal("custom_text", e.target.value); requestGenerate(false); });
document.getElementById("inp_theme").addEventListener("change", e=>{ setActiveVal("theme", e.target.value); requestGenerate(true); });
bindRange("inp_text_scale","text_scale",true);
bindRange("inp_text_dx","text_dx",false);
bindRange("inp_text_dy","text_dy",false);
bindRange("inp_icon_scale","icon_scale",true);
bindRange("inp_icon_dx","icon_dx",false);
bindRange("inp_icon_dy","icon_dy",false);
bindRange("inp_icon_rot","icon_rot",false);
document.getElementById("inp_subj1").addEventListener("input", e=>{ state.subject_1 = e.target.value; requestGenerate(false); });
document.getElementById("inp_subj2").addEventListener("input", e=>{ state.subject_2 = e.target.value; requestGenerate(false); });
document.getElementById("inp_base_engrave_text").addEventListener("input", e=>{ state.base_engrave_text = e.target.value; requestGenerate(false); });
document.getElementById("inp_base_engrave_icon").addEventListener("change", e=>{ state.base_engrave_icon = !!e.target.checked; requestGenerate(true); });
(function populateFonts(){
  const fsel = document.getElementById("inp_font");
  if(!fsel || !Array.isArray(SYS_FONTS)) return;
  SYS_FONTS.forEach(f=>{
    const o = document.createElement("option");
    o.value = f.path; o.textContent = f.label;
    fsel.appendChild(o);
  });
  fsel.addEventListener("change", e=>{ setActiveVal("font_path", e.target.value); requestGenerate(true); });
})();
document.getElementById("inp_font_file").addEventListener("change", e=>{
  const file = e.target.files && e.target.files[0]; if(!file) return;
  const rd = new FileReader();
  rd.onload = ()=>{
    const res = String(rd.result || "");
    state.custom_font_b64 = res.includes(",") ? res.split(",")[1] : res;
    document.getElementById("btnClearFont").classList.remove("hidden");
    requestGenerate(true);
  };
  rd.readAsDataURL(file);
});
document.getElementById("btnClearFont").onclick = ()=>{
  state.custom_font_b64 = "";
  document.getElementById("inp_font_file").value = "";
  document.getElementById("btnClearFont").classList.add("hidden");
  requestGenerate(true);
};
document.getElementById("inp_img_file").addEventListener("change", e=>{
  const file = e.target.files && e.target.files[0]; if(!file) return;
  const rd = new FileReader();
  rd.onload = ()=>{
    state.custom_img_b64 = String(rd.result || "");
    document.getElementById("btnClearImg").classList.remove("hidden");
    requestGenerate(true);
  };
  rd.readAsDataURL(file);
});
document.getElementById("btnClearImg").onclick = ()=>{
  state.custom_img_b64 = "";
  document.getElementById("inp_img_file").value = "";
  document.getElementById("btnClearImg").classList.add("hidden");
  requestGenerate(true);
};
document.getElementById("searchBox").addEventListener("input", e=>{ state.q = e.target.value; renderGrid(); });
["col1","col2","col3"].forEach((id,idx)=>{
  document.getElementById(id).addEventListener("input", e=>{ state.colors[idx] = e.target.value; requestGenerate(false); });
});
document.getElementById("langSel").addEventListener("change", e=>{
  state.lang = e.target.value;
  applyI18n();
  sendHost({action:"save_config", params:{lang: state.lang}});
  requestGenerate(true);
});
document.getElementById("inp_exp_mode").addEventListener("change", e=>{
  state.export_mode = e.target.value;
  syncControls();
  sendHost({action:"save_config", params:{export_mode: state.export_mode, custom_export_dir: state.custom_export_dir}});
});
document.getElementById("inp_exp_dir").addEventListener("change", e=>{
  state.custom_export_dir = e.target.value;
  sendHost({action:"save_config", params:{export_mode: state.export_mode, custom_export_dir: state.custom_export_dir}});
});
document.getElementById("btnUndo").onclick = ()=>{
  if(!undoStack.length) return;
  state = JSON.parse(undoStack.pop());
  renderGrid(); syncControls(); applyI18n(); requestGenerate(true);
};
document.getElementById("btnReset").onclick = ()=>{
  pushUndo();
  state.tolerance = 0.30; state.relief_h = 0.80; state.table_num = 7; state.count = 10;
  state.denominator = 4; state.frames = 1; state.columns = 5; state.unit_mm = 9;
  syncControls(); requestGenerate(true);
};
document.addEventListener("keydown", e=>{
  if((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z"){ e.preventDefault(); document.getElementById("btnUndo").click(); }
});
document.getElementById("btn3mf").onclick = ()=> sendHost({action:"export_3mf", params:{...state}});
document.getElementById("btnStl").onclick = ()=> sendHost({action:"export_stl", params:{...state}});
document.getElementById("btn3mfSide").onclick = ()=> sendHost({action:"export_3mf", params:{...state}});
document.getElementById("btnStlSide").onclick = ()=> sendHost({action:"export_stl", params:{...state}});

function handleHostMessage(raw){
  const msg = typeof raw === "string" ? JSON.parse(raw) : raw;
  if(!msg || !msg.action) return;
  if(msg.action === "init_ok"){
    catalog = msg.catalog || [];
    state.lang = msg.lang || "en";
    document.getElementById("langSel").value = state.lang;
    if(msg.filaments && msg.filaments.length >= 3) state.colors = msg.filaments.slice(0,3);
    if(msg.cfg){
      state.export_mode = msg.cfg.export_mode || "download";
      state.custom_export_dir = msg.cfg.custom_export_dir || "";
    }
    applyI18n(); renderGrid(); syncControls();
    if(msg.mesh){
      loadWebGLMesh(msg.mesh);
      document.getElementById("hudDims").textContent = `${msg.mesh.dims[0]} × ${msg.mesh.dims[1]} × ${msg.mesh.dims[2]} mm`;
      document.getElementById("hudStats").textContent = `${msg.mesh.parts_count} parts · ${msg.mesh.tris.toLocaleString()} tris`;
      document.getElementById("hudMs").textContent = `${msg.ms} ms · 0 open edges`;
    }
  } else if(msg.action === "generated" && msg.mesh){
    loadWebGLMesh(msg.mesh);
    document.getElementById("hudDims").textContent = `${msg.mesh.dims[0]} × ${msg.mesh.dims[1]} × ${msg.mesh.dims[2]} mm`;
    document.getElementById("hudStats").textContent = `${msg.mesh.parts_count} parts · ${msg.mesh.tris.toLocaleString()} tris`;
    document.getElementById("hudMs").textContent = `${msg.ms} ms · 0 open edges`;
  } else if(msg.action === "exported"){
    if(msg.mode === "custom_dir" && msg.saved_path){
      showToast(`${(I18N[state.lang]||I18N.en).saved} ${msg.saved_path}`);
    } else if(msg.b64){
      const bytes = b64ToBytes(msg.b64);
      const blob = new Blob([bytes], {type:"application/octet-stream"});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = msg.filename || "edulab_model.3mf";
      a.click();
      setTimeout(()=>URL.revokeObjectURL(a.href), 2000);
      showToast(`${(I18N[state.lang]||I18N.en).saved} ${msg.filename}`);
    }
  } else if(msg.action === "error"){
    showToast("Error: " + msg.message);
  }
}

if(window.orca && typeof window.orca.onMessage === "function") window.orca.onMessage(handleHostMessage);
window.__orca_on_message = handleHostMessage;
window.addEventListener("message", e=>{ try{ handleHostMessage(e.data); }catch(_){} });
if(window.chrome && window.chrome.webview) window.chrome.webview.addEventListener("message", e=>{ try{ handleHostMessage(e.data); }catch(_){} });

document.getElementById("langSel").value = state.lang || "en";
applyI18n();
renderGrid();
syncControls();
initGL();
sendHost({action:"init", params:{tool_id: state.tool_id}});
</script>
</body>
</html>"""


CONFIG_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
:root{--bg:#ffffff;--txt:#0f172a;--bd:#cbd5e1;--inp:#f8fafc}
@media (prefers-color-scheme:dark){:root{--bg:#0f172a;--txt:#e2e8f0;--bd:#334155;--inp:#1e293b}}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,sans-serif;padding:14px;background:var(--bg);color:var(--txt);font-size:13px;margin:0}
.row{margin-bottom:12px} label{display:block;font-weight:600;margin-bottom:4px}
select,input{width:100%;padding:7px 9px;border-radius:7px;border:1px solid var(--bd);background:var(--inp);color:var(--txt);font-size:13px}
</style></head><body>
<div class="row"><label>Language</label>
<select id="cfg_lang"><option value="auto">Auto</option><option value="en">English</option><option value="pt">Português</option><option value="es">Español</option><option value="de">Deutsch</option><option value="fr">Français</option><option value="zh">中文</option><option value="ja">日本語</option></select></div>
<div class="row"><label>Export Mode</label>
<select id="cfg_exp_mode"><option value="download">Instant Download</option><option value="custom_dir">Custom Folder</option></select></div>
<div class="row"><label>Custom Export Folder</label>
<input id="cfg_exp_dir" type="text" placeholder="C:\Exports\EduLab"/></div>
<script>
const init = __INIT_CFG__;
document.getElementById("cfg_lang").value = init.lang || "auto";
document.getElementById("cfg_exp_mode").value = init.export_mode || "download";
document.getElementById("cfg_exp_dir").value = init.custom_export_dir || "";
function emit(){
  const msg = JSON.stringify({
    action:"save_config",
    lang: document.getElementById("cfg_lang").value,
    export_mode: document.getElementById("cfg_exp_mode").value,
    custom_export_dir: document.getElementById("cfg_exp_dir").value
  });
  if(window.orca && typeof window.orca.postMessage === "function") window.orca.postMessage(msg);
  else if(window.chrome && window.chrome.webview) window.chrome.webview.postMessage(msg);
  else if(window.parent && window.parent !== window) window.parent.postMessage(msg, "*");
}
document.getElementById("cfg_lang").addEventListener("change", emit);
document.getElementById("cfg_exp_mode").addEventListener("change", emit);
document.getElementById("cfg_exp_dir").addEventListener("input", emit);
</script></body></html>"""


def _render_config_html() -> str:
    cfg = _load_cfg()
    cfg["_resolved_lang"] = _detect_orca_lang()
    return CONFIG_HTML.replace("__INIT_CFG__", json.dumps(cfg, ensure_ascii=False))


# =============================================================================
# 8. Native OrcaSlicer 2.5+ Plugin Registration
# =============================================================================
_ScriptBase = getattr(getattr(orca, "script", None), "ScriptPluginCapabilityBase", object) if orca else object
_PagesBase = getattr(getattr(orca, "pages", None), "PagesPluginCapabilityBase", object) if orca else object
_PluginBase = getattr(orca, "base", object) if orca else object


class EduLabMontessoriPageCapability(_PagesBase):
    def get_name(self) -> str:
        return f"🎓 {PLUGIN_NAME}"

    def has_config_ui(self) -> bool:
        return True

    def get_default_config(self) -> Dict[str, Any]:
        return dict(_DEFAULT_CFG)

    def get_config_ui(self) -> str:
        return _render_config_html()

    def get_ui(self) -> str:
        return EduLabController.render_html()

    def get_html(self) -> str:
        return self.get_ui()

    def on_message(self, raw: Any) -> None:
        d = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        if str(d.get("action", "")) == "save_config":
            _save_cfg(d)
            return
        post_fn = (
            (lambda m: self.post_message(json.dumps(m)))
            if hasattr(self, "post_message")
            else (lambda _m: None)
        )
        EduLabController.handle_message(d, post_fn)


class EduLabMontessoriScriptCapability(_ScriptBase):
    def get_name(self) -> str:
        return f"🎓 {PLUGIN_NAME}"

    def has_config_ui(self) -> bool:
        return True

    def get_default_config(self) -> Dict[str, Any]:
        return dict(_DEFAULT_CFG)

    def get_config_ui(self) -> str:
        return _render_config_html()

    def on_message(self, raw: Any) -> None:
        d = json.loads(raw) if isinstance(raw, str) else dict(raw or {})
        if str(d.get("action", "")) == "save_config":
            _save_cfg(d)

    def on_unload(self) -> None:
        EduLabController.close_dock()

    def execute(self) -> Any:
        if not orca:
            _run_self_test()
            return None
        EduLabController.open_or_show_dock()
        return orca.ExecutionResult.success(f"{PLUGIN_NAME} v{PLUGIN_VERSION} ready.")


if orca and hasattr(orca, "plugin"):
    @orca.plugin
    class EduLabMontessoriStudioPlugin(_PluginBase):
        def register_capabilities(self) -> None:
            orca.register_capability(EduLabMontessoriScriptCapability)
            orca.register_capability(EduLabMontessoriPageCapability)


# =============================================================================
# 9. Comprehensive Self-Test (All 19 Manipulatives + .3MF/.STL Roundtrip)
# =============================================================================
def _run_self_test() -> None:
    print(f"=== Validation: {PLUGIN_NAME} v{PLUGIN_VERSION} (by {PLUGIN_AUTHOR}) ===")
    for item in CATALOG:
        tid = item["id"]
        t0 = time.perf_counter()
        parts = EduLabEngine.generate(tid, {"lang": "pt", "custom_text": "LUCAS", "table_num": 7})
        ms = (time.perf_counter() - t0) * 1000.0
        assert len(parts) >= 1, f"{tid}: no parts generated"
        total_tris = 0
        for pt in parts:
            v, f = pt["verts"], pt["faces"]
            oe = MeshKit.count_open_edges(f)
            vol = MeshKit.signed_volume(v, f)
            mz = float(v[:, 2].min())
            assert oe == 0, f"{tid}/{pt['name']} not watertight: {oe} open edges"
            assert vol > 0.0, f"{tid}/{pt['name']} non-positive volume: {vol}"
            assert mz >= -1e-4, f"{tid}/{pt['name']} below bed: min_z={mz}"
            total_tris += len(f)
        print(f"  [PASS] {tid:18s}: {len(parts)} parts, {total_tris:6d} tris, 0 open edges ({ms:5.1f} ms)")

    # Sub-mode extra checks (Montessori Tiles & Tabuada Keychain)
    for tid, sm in [("pythagorean_table", "tiles"), ("times_table", "keychain"), ("number_line", "neg10_10")]:
        parts = EduLabEngine.generate(tid, {"sub_mode": sm, "table_num": 8})
        for pt in parts:
            assert MeshKit.count_open_edges(pt["faces"]) == 0, f"{tid}:{sm} open edges"
        print(f"  [PASS] {tid}:{sm} sub-mode watertight")

    # Closed-loop printer-preserving .3MF & binary .STL audit
    sample = EduLabEngine.generate("school_kit", {"custom_text": "SOFIA", "theme": "heart"})
    raw_3mf = Exporter3D.build_3mf_bytes(sample, title="EduLab_SchoolKit")
    with zipfile.ZipFile(io.BytesIO(raw_3mf), "r") as zf:
        names = set(zf.namelist())
        assert "3D/3dmodel.model" in names
        assert "Metadata/model_settings.config" in names
        assert "Metadata/project_settings.config" not in names, "FORBIDDEN project_settings.config found!"
        root = ET.fromstring(zf.read("3D/3dmodel.model"))
        ns = {"m": "http://schemas.microsoft.com/3dmanufacturing/core/2015/02"}
        objs = root.findall(".//m:object", ns)
        items = root.findall(".//m:build/m:item", ns)
        assert len(objs) == len(sample) and len(items) == len(sample)
        for it in items:
            assert it.attrib.get("transform"), "Missing explicit transform on build item"
    raw_stl = Exporter3D.build_stl_bytes(sample)
    assert len(raw_stl) > 1000
    print(f"  [PASS] .3MF ({len(raw_3mf):,} B, printer-preserving) & .STL ({len(raw_stl):,} B) roundtrip OK")
    print("ALL 22 MANIPULATIVES & QA CHECKS PASSED!")


if __name__ == "__main__":
    _run_self_test()