"""Assetto Corsa .kn5 model files: reader (for verification) and writer.

Layout (little endian, strings are int32 length + bytes):
    "sc6969", int32 version (5; >5 adds an int32)
    textures:  int32 n, n x (int32 active, str name, int32 size, bytes)
    materials: int32 n, n x (str name, str shader, u8 blend, u8 alphaTested, int32 depthMode,
               int32 nProps, nProps x (str, f32 A, f32[2] B, f32[3] C, f32[4] D),
               int32 nTex, nTex x (str sampler, int32 slot, str texture))
    node tree: int32 class (1 dummy, 2 mesh, 3 skinned), str name, int32 children, u8 active,
               dummy: f32[16] matrix (row-major, row vector convention)
               mesh:  u8 castShadows, u8 visible, u8 transparent,
                      int32 nVerts, nVerts x (pos3, normal3, uv2, tangent3),
                      int32 nIdx, u16[nIdx], int32 material, int32 layer, f32 lodIn, f32 lodOut,
                      f32[3] sphereCenter, f32 sphereRadius, u8 renderable
               then the children.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

VERTEX = np.dtype([("pos", "<f4", 3), ("nrm", "<f4", 3), ("uv", "<f4", 2), ("tan", "<f4", 3)])


@dataclass
class Material:
    name: str
    shader: str
    props: dict = field(default_factory=dict)      # name -> float or tuple
    textures: dict = field(default_factory=dict)   # sampler -> texture name
    blend: int = 0          # 0 opaque, 1 alpha blend, 2 alpha to coverage
    alpha_tested: bool = False
    depth_mode: int = 0     # 0 normal, 1 read only, 2 off


@dataclass
class Node:
    name: str
    cls: int = 1
    matrix: np.ndarray | None = None
    children: list = field(default_factory=list)
    # mesh only
    verts: np.ndarray | None = None
    indices: np.ndarray | None = None
    material: int = 0
    cast_shadows: bool = True
    visible: bool = True
    transparent: bool = False
    layer: int = 0
    lod_in: float = 0.0
    lod_out: float = 0.0
    renderable: bool = True
    active: bool = True


# -- reading -----------------------------------------------------------------
class _R:
    def __init__(self, data: bytes):
        self.d, self.o = data, 0

    def take(self, fmt):
        v = struct.unpack_from("<" + fmt, self.d, self.o)
        self.o += struct.calcsize("<" + fmt)
        return v if len(v) > 1 else v[0]

    def str(self):
        n = self.take("i")
        s = self.d[self.o:self.o + n].decode("utf-8", "replace")
        self.o += n
        return s

    def raw(self, n):
        b = self.d[self.o:self.o + n]
        self.o += n
        return b


def read(path, with_texture_data=False):
    r = _R(open(path, "rb").read())
    assert r.raw(6) == b"sc6969", "not a kn5"
    version = r.take("i")
    if version > 5:
        r.take("i")
    textures = {}
    for _ in range(r.take("i")):
        r.take("i")
        name = r.str()
        size = r.take("i")
        blob = r.raw(size)
        textures[name] = blob if with_texture_data else blob[:4]
    materials = []
    for _ in range(r.take("i")):
        m = Material(r.str(), r.str())
        m.blend, m.alpha_tested, m.depth_mode = r.take("B"), bool(r.take("B")), r.take("i")
        for _ in range(r.take("i")):
            pname = r.str()
            vals = r.take("10f")
            m.props[pname] = vals
        for _ in range(r.take("i")):
            sampler = r.str()
            r.take("i")
            m.textures[sampler] = r.str()
        materials.append(m)
    root = _read_node(r)
    assert r.o == len(r.d), f"{len(r.d) - r.o} trailing bytes"
    return version, textures, materials, root


def _read_node(r):
    cls = r.take("i")
    n = Node(r.str(), cls)
    count = r.take("i")
    n.active = bool(r.take("B"))
    if cls == 1:
        n.matrix = np.array(r.take("16f")).reshape(4, 4)
    elif cls in (2, 3):
        n.cast_shadows, n.visible, n.transparent = (bool(x) for x in r.take("3B"))
        if cls == 3:
            for _ in range(r.take("i")):
                r.str()
                r.raw(64)
        nv = r.take("i")
        if cls == 3:
            n.verts = np.frombuffer(r.raw(nv * 76), dtype=np.uint8)
        else:
            n.verts = np.frombuffer(r.raw(nv * VERTEX.itemsize), dtype=VERTEX)
        ni = r.take("i")
        n.indices = np.frombuffer(r.raw(ni * 2), dtype="<u2")
        n.material = r.take("i")
        n.layer = r.take("i")
        n.lod_in, n.lod_out = r.take("2f")
        if cls == 2:
            r.take("4f")
            n.renderable = bool(r.take("B"))
        else:
            r.take("i")
    n.children = [_read_node(r) for _ in range(count)]
    return n


def walk(node, depth=0):
    yield node, depth
    for c in node.children:
        yield from walk(c, depth + 1)


# -- writing -----------------------------------------------------------------
class Writer:
    """Collects textures, materials and a node tree, then writes a kn5."""

    def __init__(self):
        self.textures: dict[str, bytes] = {}
        self.materials: list[Material] = []
        self._mat_index: dict[str, int] = {}
        self.root = Node("irlmap", 1, np.eye(4, dtype=np.float32))

    def texture(self, name: str, data: bytes):
        self.textures[name] = data
        return name

    def material(self, m: Material) -> int:
        if m.name not in self._mat_index:
            self._mat_index[m.name] = len(self.materials)
            self.materials.append(m)
        return self._mat_index[m.name]

    def write(self, path):
        out = bytearray(b"sc6969")
        out += struct.pack("<i", 5)
        out += struct.pack("<i", len(self.textures))
        for name, blob in self.textures.items():
            out += struct.pack("<i", 1) + _s(name) + struct.pack("<i", len(blob)) + blob
        out += struct.pack("<i", len(self.materials))
        for m in self.materials:
            out += _s(m.name) + _s(m.shader) + struct.pack("<BBi", m.blend, int(m.alpha_tested), m.depth_mode)
            out += struct.pack("<i", len(m.props))
            for pname, v in m.props.items():
                vals = list(v) if isinstance(v, (tuple, list)) else [float(v)]
                a = vals[0]
                # A, B[2], C[3], D[4]: a scalar fills A, a vec3 fills C, etc.
                packed = [0.0] * 10
                if len(vals) == 1:
                    packed[0] = a
                elif len(vals) == 2:
                    packed[1:3] = vals
                elif len(vals) == 3:
                    packed[3:6] = vals
                elif len(vals) == 4:
                    packed[6:10] = vals
                else:
                    packed = vals[:10]
                out += _s(pname) + struct.pack("<10f", *packed)
            out += struct.pack("<i", len(m.textures))
            for slot, (sampler, tex) in enumerate(m.textures.items()):
                out += _s(sampler) + struct.pack("<i", slot) + _s(tex)
        _write_node(out, self.root)
        with open(path, "wb") as f:
            f.write(out)


def _s(text: str) -> bytes:
    b = text.encode("utf-8")
    return struct.pack("<i", len(b)) + b


def _write_node(out: bytearray, n: Node):
    out += struct.pack("<i", n.cls) + _s(n.name) + struct.pack("<iB", len(n.children), int(n.active))
    if n.cls == 1:
        m = n.matrix if n.matrix is not None else np.eye(4)
        out += np.asarray(m, dtype="<f4").tobytes()
    else:
        v = n.verts
        out += struct.pack("<BBB", int(n.cast_shadows), int(n.visible), int(n.transparent))
        out += struct.pack("<i", len(v)) + np.ascontiguousarray(v, dtype=VERTEX).tobytes()
        idx = np.ascontiguousarray(n.indices, dtype="<u2")
        out += struct.pack("<i", len(idx)) + idx.tobytes()
        pos = v["pos"].astype(np.float64)
        lo, hi = pos.min(axis=0), pos.max(axis=0)
        c = (lo + hi) / 2
        rad = float(np.sqrt(((pos - c) ** 2).sum(axis=1).max()))
        out += struct.pack("<iiff", n.material, n.layer, n.lod_in, n.lod_out)
        out += struct.pack("<4f", *c, rad) + struct.pack("<B", int(n.renderable))
    for ch in n.children:
        _write_node(out, ch)


def mesh_node(name, positions, normals, uvs, indices, material, **kw) -> Node:
    """Build a mesh node. Inputs are in AC space (Y up); tangents derived from UVs."""
    pos = np.asarray(positions, np.float32)
    nrm = np.asarray(normals, np.float32)
    uv = np.asarray(uvs, np.float32)
    idx = np.asarray(indices, np.int64).reshape(-1, 3)
    assert len(pos) <= 65535, "kn5 meshes use 16-bit indices"
    tan = _tangents(pos, nrm, uv, idx)
    v = np.zeros(len(pos), VERTEX)
    v["pos"], v["nrm"], v["uv"], v["tan"] = pos, nrm, uv, tan
    return Node(name, 2, verts=v, indices=idx.ravel().astype(np.uint16), material=material, **kw)


def _tangents(pos, nrm, uv, idx):
    t = np.zeros_like(pos)
    if len(idx):
        p0, p1, p2 = pos[idx[:, 0]], pos[idx[:, 1]], pos[idx[:, 2]]
        w0, w1, w2 = uv[idx[:, 0]], uv[idx[:, 1]], uv[idx[:, 2]]
        e1, e2 = p1 - p0, p2 - p0
        d1, d2 = w1 - w0, w2 - w0
        r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        r = np.where(np.abs(r) < 1e-12, 1.0, r)
        ft = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
        for k in range(3):
            np.add.at(t, idx[:, k], ft)
    t -= nrm * (t * nrm).sum(axis=1, keepdims=True)
    ln = np.linalg.norm(t, axis=1, keepdims=True)
    fallback = np.cross(nrm, [0, 0, 1.0]).astype(np.float32)
    t = np.where(ln > 1e-8, t / np.maximum(ln, 1e-8), fallback)
    return t.astype(np.float32)
