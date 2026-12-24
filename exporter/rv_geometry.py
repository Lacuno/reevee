# SPDX-License-Identifier: GPL-3.0-or-later
"""Meshes for Reevee: every array goes to geom.bin once, equal meshes and equal arrays are shared."""
import hashlib

import numpy as np

F4, I4 = np.float32, np.int32
READ = {"FLOAT": ("value", 1, F4), "INT": ("value", 1, I4), "INT8": ("value", 1, I4), "BOOLEAN": ("value", 1, bool), "FLOAT_VECTOR": ("vector", 3, F4),
        "FLOAT2": ("vector", 2, F4), "INT32_2D": ("value", 2, I4), "FLOAT_COLOR": ("color", 4, F4), "BYTE_COLOR": ("color", 4, F4), "QUATERNION": ("value", 4, F4)}


def get(coll, prop, n, typ=F4):
    a = np.empty(n, typ)
    coll.foreach_get(prop, a)
    return a


def attribute(me, name, lv):
    """An attribute's value at every corner -> [corners, 1 to 4] or None."""
    at = me.attributes.get(name)
    if at is None and name == "@color":
        i = me.color_attributes.render_color_index
        at = me.color_attributes[i] if 0 <= i < len(me.color_attributes) else None
    if at is None or at.data_type not in READ or not len(at.data):
        return None
    prop, k, typ = READ[at.data_type]
    a = get(at.data, prop, len(at.data) * k, typ).astype(F4).reshape(-1, k)
    if at.domain == "POINT":
        return a[lv]
    if at.domain == "CORNER":
        return a
    if at.domain == "FACE":
        return np.repeat(a, get(me.polygons, "loop_total", len(me.polygons), I4), 0)
    return None


def uv_map(me, name):
    u = me.uv_layers.get(name) if name else next((u for u in me.uv_layers if u.active_render), None) or me.uv_layers.active
    return get(u.data, "uv", len(me.loops) * 2).reshape(-1, 2) if u is not None else None


def tangents(me, name, lv, cn):
    """The UV map's tangent and the bitangent's sign at every corner, as Blender's normal maps use them -> [corners, 4]"""
    u, nl = uv_map(me, name), len(me.loops)
    if u is None:
        return np.zeros((nl, 4), F4)                          # no UV map: the surface stays smooth
    if get(me.polygons, "loop_total", len(me.polygons), I4).max() <= 4:
        try:
            layer = me.uv_layers.get(name) if name else next((x for x in me.uv_layers if x.active_render), None) or me.uv_layers.active
            me.calc_tangents(uvmap=layer.name)
            return np.concatenate([get(me.loops, "tangent", nl * 3).reshape(-1, 3), get(me.loops, "bitangent_sign", nl)[:, None]], 1)
        except RuntimeError:
            pass
    # Blender has none for faces with more than four corners: the mean over the triangles that share place, normal, UV and direction
    t = get(me.loop_triangles, "loops", len(me.loop_triangles) * 3, I4).reshape(-1, 3)
    p = get(me.vertices, "co", len(me.vertices) * 3).reshape(-1, 3)[lv[t]]
    e1, e2, d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], u[t[:, 1]] - u[t[:, 0]], u[t[:, 2]] - u[t[:, 0]]
    r = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    sign = np.where(r < 0, -1.0, 1.0)
    tan = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * sign[:, None]
    c, s3 = t.ravel(), np.repeat(sign, 3)
    key = np.concatenate([lv[c, None], np.round(cn[c] * 1e4), np.round(u[c] * 1e6), s3[:, None]], 1)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    acc = np.zeros((inv.max() + 1, 3))
    np.add.at(acc, inv.ravel(), np.repeat(tan, 3, 0))
    v = acc[inv.ravel()]
    v -= cn[c] * (v * cn[c]).sum(1, keepdims=True)
    out = np.zeros((nl, 4), F4)
    out[c, :3], out[c, 3] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-20), s3
    return out


class Geometry:
    def __init__(self, path):
        self.fh, self.off, self.spans = open(path, "wb"), 0, {}
        self.meshes, self.by_hash, self.by_sig = [], {}, {}

    def put(self, a):
        b = np.ascontiguousarray(a).tobytes()
        key = (hashlib.blake2b(b, digest_size=16).digest(), a.dtype.str)
        if key not in self.spans:
            self.spans[key] = self.off
            self.fh.write(b + b"\0" * (-len(b) % 4))
            self.off += len(b) + (-len(b) % 4)
        return dict(offset=self.spans[key], count=int(len(a)))

    @staticmethod
    def signature(me):
        """Of everything a mesh can hand over: tells whether it changed since the last frame."""
        h = hashlib.blake2b(digest_size=16)
        for at in me.attributes:                              # positions, corners, material numbers, UVs, colours ...
            if at.data_type in READ and len(at.data):
                prop, k, typ = READ[at.data_type]
                h.update(at.name.encode() + at.domain.encode())
                h.update(get(at.data, prop, len(at.data) * k, typ).tobytes())
        h.update(get(me.polygons, "loop_start", len(me.polygons), I4).tobytes())
        h.update(get(me.corner_normals, "vector", len(me.loops) * 3).tobytes())
        return h.digest()

    def add(self, me, name, attrs):
        """A mesh -> its number, or None without triangles. attrs: names the graphs read."""
        me.calc_loop_triangles()
        nt, nl = len(me.loop_triangles), len(me.loops)
        if nt == 0:
            return None
        lv = get(me.loops, "vertex_index", nl, I4)
        tl, tm = get(me.loop_triangles, "loops", nt * 3, I4), get(me.loop_triangles, "material_index", nt, I4)
        co = get(me.vertices, "co", len(me.vertices) * 3).reshape(-1, 3)
        cn = get(me.corner_normals, "vector", nl * 3).reshape(-1, 3)
        uv = uv_map(me, "")
        if uv is None:
            uv = np.zeros((nl, 2), F4)
        cols, names = [], []
        for a in attrs:
            v = tangents(me, a[4:], lv, cn) if a.startswith("tan:") else uv_map(me, a[3:]) if a.startswith("uv:") else attribute(me, a, lv)
            if v is None:                                     # Blender reads 0 where a mesh does not have it
                v = np.zeros((nl, 2 if a.startswith("uv:") else 4), F4)
                v[:, 3:] = 1.0
            cols.append(v)
            names.append((a, v.shape[1]))
        key = np.nan_to_num(np.concatenate([lv.astype(F4)[:, None] if len(co) < 2 ** 24 else lv.view(F4)[:, None], cn, uv] + cols, 1)).astype(F4)
        kv = np.ascontiguousarray(key).view(np.dtype((np.void, key.shape[1] * 4))).ravel()
        _, first, inv = np.unique(kv, return_index=True, return_inverse=True)
        order = np.argsort(first, kind="stable")              # vertices in the order of the corners: a moving mesh keeps its indices
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        first, inv = first[order], rank[inv.ravel()]
        rec = dict(name=name, positions=self.put(np.nan_to_num(co[lv[first]])), normals=self.put(key[first, 1:4]), uv0=self.put(key[first, 4:6]), uv0_name="",
                   indices=self.put(inv[tl].astype(np.uint32)), tri_material=self.put(np.clip(tm, 0, 65535).astype(np.uint16)), attributes={})
        at = 6
        for a, k in names:
            rec["attributes"][a] = dict(self.put(key[first, at:at + k]), components=k)
            at += k
        sig = repr([rec[k] for k in ("positions", "normals", "uv0", "indices", "tri_material", "attributes")])
        if sig not in self.by_hash:
            self.by_hash[sig] = len(self.meshes)
            self.meshes.append(rec)
        return self.by_hash[sig]

    def close(self):
        if not self.off:
            self.fh.write(b"\0" * 4)
        self.fh.close()
