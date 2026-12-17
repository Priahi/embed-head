"""Minimal WKB and GeoJSON readers for placing a geometry in a spatial block.

Representative coordinates are the mean of the vertices. Polygon rings drop a
repeated closing vertex. This is a block assignment aid for point samples and
small polygons, not a cartographic centroid.
"""

from __future__ import annotations

import json
import struct
from typing import NoReturn

import numpy as np


def pack_point(x: float, y: float) -> bytes:
    """ISO WKB point, little endian."""
    return struct.pack("<BIdd", 1, 1, float(x), float(y))


def representative_xy(blob: bytes | bytearray | memoryview) -> tuple[float, float]:
    """Return the vertex-mean ``(x, y)`` of a WKB geometry."""
    reader = _Reader(bytes(blob))
    try:
        points = reader.read_geometry()
    except struct.error as exc:
        raise ValueError("truncated WKB geometry") from exc
    if reader.offset != len(reader.data):
        # Trailing bytes are ignored only when the geometry itself parsed.
        pass
    if not points:
        raise ValueError("empty WKB geometry")
    sx = sum(point[0] for point in points)
    sy = sum(point[1] for point in points)
    n = len(points)
    return sx / n, sy / n


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.offset = 0
        self.endian = "<"

    def read_geometry(self) -> list[tuple[float, float]]:
        self._endian()
        base, has_z, has_m = self._type()
        if base == 1:
            return [self._coord(has_z, has_m)]
        if base == 2:
            return self._coords(self._u32(), has_z, has_m)
        if base == 3:
            return self._polygon(has_z, has_m)
        if base == 4:
            return self._parts(self._u32())
        if base == 5:
            return self._parts(self._u32())
        if base == 6:
            return self._parts(self._u32())
        if base == 7:
            return self._parts(self._u32())
        return _unsupported(base)

    def _endian(self) -> None:
        order = self._u8()
        if order == 0:
            self.endian = ">"
        elif order == 1:
            self.endian = "<"
        else:
            raise ValueError(f"bad WKB byte order {order}")

    def _type(self) -> tuple[int, bool, bool]:
        raw = self._u32()
        if raw & 0xE0000000:
            has_z = bool(raw & 0x80000000)
            has_m = bool(raw & 0x40000000)
            if raw & 0x20000000:
                self._u32()
            base = raw & 0xFF
        else:
            thousand = raw // 1000
            base = raw % 1000
            has_z = thousand in (1, 3)
            has_m = thousand in (2, 3)
        if base not in (1, 2, 3, 4, 5, 6, 7):
            raise ValueError(f"unsupported WKB type {raw}")
        return base, has_z, has_m

    def _polygon(self, has_z: bool, has_m: bool) -> list[tuple[float, float]]:
        points: list[tuple[float, float]] = []
        for _ in range(self._u32()):
            ring = self._coords(self._u32(), has_z, has_m)
            if len(ring) >= 2 and ring[0] == ring[-1]:
                ring = ring[:-1]
            points.extend(ring)
        return points

    def _parts(self, count: int) -> list[tuple[float, float]]:
        points: list[tuple[float, float]] = []
        for _ in range(count):
            points.extend(self.read_geometry())
        return points

    def _coords(self, count: int, has_z: bool, has_m: bool) -> list[tuple[float, float]]:
        return [self._coord(has_z, has_m) for _ in range(count)]

    def _coord(self, has_z: bool, has_m: bool) -> tuple[float, float]:
        x = self._f64()
        y = self._f64()
        if has_z:
            self._f64()
        if has_m:
            self._f64()
        return x, y

    def _u8(self) -> int:
        value = self.data[self.offset]
        self.offset += 1
        return value

    def _u32(self) -> int:
        value = struct.unpack_from(self.endian + "I", self.data, self.offset)[0]
        self.offset += 4
        return value

    def _f64(self) -> float:
        value = struct.unpack_from(self.endian + "d", self.data, self.offset)[0]
        self.offset += 8
        return value


def _unsupported(base: int) -> NoReturn:
    raise ValueError(f"unsupported WKB type {base}")


def geojson_xy(value: object, index: int) -> tuple[float, float]:
    """Vertex-mean ``(x, y)`` of one GeoJSON geometry. Points return that point."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise ValueError(f"row {index}: .geo is not JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"row {index}: .geo is not a GeoJSON geometry")
    points = _geojson_positions(value, index)
    if not points:
        raise ValueError(f"row {index}: empty geometry")
    array = np.asarray(points, dtype=np.float64)
    return float(array[:, 0].mean()), float(array[:, 1].mean())


def _geojson_positions(geom: dict[str, object], index: int) -> list[tuple[float, float]]:
    kind = geom.get("type")
    coordinates = geom.get("coordinates")
    if kind == "Point":
        return [_position(coordinates, index)]
    if kind in {"MultiPoint", "LineString"}:
        return [_position(point, index) for point in _as_list(coordinates, index)]
    if kind == "Polygon":
        return _ring_positions(coordinates, index)
    if kind == "MultiLineString":
        points: list[tuple[float, float]] = []
        for line in _as_list(coordinates, index):
            points.extend(_position(point, index) for point in _as_list(line, index))
        return points
    if kind == "MultiPolygon":
        points = []
        for polygon in _as_list(coordinates, index):
            points.extend(_ring_positions(polygon, index))
        return points
    if kind == "GeometryCollection":
        points = []
        for part in _as_list(geom.get("geometries"), index):
            if not isinstance(part, dict):
                raise ValueError(f"row {index}: .geo part is not a geometry")
            points.extend(_geojson_positions(part, index))
        return points
    raise ValueError(f"row {index}: unsupported GeoJSON type {kind!r}")


def _ring_positions(coordinates: object, index: int) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for ring in _as_list(coordinates, index):
        ring_points = [_position(point, index) for point in _as_list(ring, index)]
        if len(ring_points) >= 2 and ring_points[0] == ring_points[-1]:
            ring_points = ring_points[:-1]
        points.extend(ring_points)
    return points


def _as_list(value: object, index: int) -> list[object]:
    if isinstance(value, list):
        return value
    raise ValueError(f"row {index}: .geo coordinates are not a list")


def _position(value: object, index: int) -> tuple[float, float]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        try:
            return float(value[0]), float(value[1])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"row {index}: .geo coordinate is not numeric") from exc
    raise ValueError(f"row {index}: .geo position needs two coordinates")
