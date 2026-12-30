#!/usr/bin/env python3
"""Parser for MotorStorm: Arctic Edge (PS2, SCES-55573) asset files.

    python arctic_edge.py PATH [PATH...] --out parsed [--registry Reg0.PS2_INI_MAIN]

PATH is a file or a folder. Each supported file becomes <name>.json; textures
become PNG and meshes become OBJ. Needs numpy and Pillow.
All values are little-endian unless noted. See the format notes for how each
field was established; names ending in _guess are unconfirmed.
"""
import argparse, json, os, re, struct, sys
import numpy as np
from PIL import Image

def u32(d, o): return struct.unpack_from('<I', d, o)[0]
def f32(d, o): return struct.unpack_from('<f', d, o)[0]
def floats(d, o, n): return [round(float(x), 6) for x in np.frombuffer(d, '<f4', n, o)]
def mat4(d, o): return np.frombuffer(d, '<f4', 16, o).reshape(4, 4).astype(float)
def rgba(d, o): return list(d[o:o + 4])

def table(d, o, base=0):
    """Pointer table {0, count, offset_of_pointer_list, 1} -> absolute offsets."""
    if not o or base + o + 16 > len(d): return []
    n, lst = u32(d, base + o + 4), u32(d, base + o + 8)
    if n > 100000 or base + lst + 4 * n > len(d): return []
    return [base + u32(d, base + lst + 4 * i) for i in range(n)]

# ------------------------------------------------------------------ textures
BT = [[0,2,8,10],[1,3,9,11],[4,6,12,14],[5,7,13,15],[16,18,24,26],[17,19,25,27],[20,22,28,30],[21,23,29,31]]
BT32 = [[0,1,4,5,16,17,20,21],[2,3,6,7,18,19,22,23],[8,9,12,13,24,25,28,29],[10,11,14,15,26,27,30,31]]
C32 = [[0,1,4,5,8,9,12,13],[2,3,6,7,10,11,14,15]]
C16 = [[0,2,8,10,16,18,24,26,1,3,9,11,17,19,25,27],[4,6,12,14,20,22,28,30,5,7,13,15,21,23,29,31]]

def _gs_tables():
    """Nibble address of each pixel inside one 8 KB GS page, per pixel format."""
    a = [0,8,32,40,64,72,96,104]; b = [65,73,97,105,1,9,33,41]
    r0 = [v + k for k in (0,2,4,6) for v in a]; r2 = [v + k for k in (0,2,4,6) for v in b]
    c4 = [r0, [v + 16 for v in r0], r2, [v + 16 for v in r2]]
    a8 = [0,4,16,20,32,36,48,52]; b8 = [33,37,49,53,1,5,17,21]
    q0 = [v + k for k in (0,2) for v in a8]; q2 = [v + k for k in (0,2) for v in b8]
    c8 = [q0, [v + 8 for v in q0], q2, [v + 8 for v in q2]]
    def t4(y, x):
        col = (y % 16) // 4; v = c4[y % 4][x % 32]
        if col & 1: v ^= 64
        return BT[y // 16][x // 32] * 512 + col * 128 + v
    def t8(y, x):
        col = (y % 16) // 4; v = c8[y % 4][x % 16]
        if col & 1: v ^= 32
        return (BT32[y // 16][x // 16] * 256 + col * 64 + v) * 2
    T32 = np.array([[BT32[y//8][x//8]*512 + ((y%8)//2*16 + C32[y%2][x%8])*8 for x in range(64)] for y in range(32)])
    T16 = np.array([[BT[y//8][x//16]*512 + ((y%8)//2*32 + C16[y%2][x%16])*4 for x in range(64)] for y in range(64)])
    T8 = np.array([[t8(y, x) for x in range(128)] for y in range(64)])
    T4 = np.array([[t4(y, x) for x in range(128)] for y in range(128)])
    return {0: (T32, 8), 2: (T16, 4), 0x13: (T8, 2), 0x14: (T4, 1)}   # format: (page map, nibbles per pixel)

GS = _gs_tables()

def _addr(fmt, w, h):
    page = GS[fmt][0]; ph, pw = page.shape; wide = max(1, (w + pw - 1) // pw)
    y, x = np.mgrid[0:h, 0:w]
    return ((y // ph) * wide + x // pw) * 16384 + page[y % ph, x % pw]

def decode_texture(d, base, rec):
    """Texture record at `rec`; its upload chain offset is relative to `base`.
    +0x48 chain, +0x4C palette (from chain start), +0x54 u16 w,h, +0x5C format.
    Returns an RGBA image with PS2 alpha rescaled (128 -> 255)."""
    chain = base + u32(d, rec + 0x48); clut = chain + u32(d, rec + 0x4C)
    w, h = struct.unpack_from('<HH', d, rec + 0x54); psm = d[rec + 0x5C]
    if psm not in (0x13, 0x14): raise ValueError('unsupported format 0x%x' % psm)
    o = chain; uploads = []
    while u32(d, o) == 0x10000006:          # one 0x80-byte header per GS upload
        fmt = (struct.unpack_from('<Q', d, o + 0x20)[0] >> 56) & 63
        uploads.append((fmt, u32(d, o + 0x40), u32(d, o + 0x44), (u32(d, o + 0x70) & 0xffff) * 16)); o += 0x80
    pos = o; mems = []; pal_at = None
    for fmt, uw, uh, size in uploads:       # replay each upload into simulated GS memory
        nib = GS[fmt][1]; dst = _addr(fmt, uw, uh).ravel()
        raw = np.frombuffer(d, 'u1', size, pos); nb = np.stack([raw & 15, raw >> 4], 1).ravel()
        cnt = min(len(dst), len(nb) // nib)
        mem = np.zeros(max(int(dst.max()) + nib, 65536), 'u1')
        for k in range(nib): mem[dst[:cnt] + k] = nb[k:cnt * nib:nib]
        mems.append(mem)
        if pos <= clut < pos + size: pal_at = (len(mems) - 1, int(dst[(clut - pos) * 2 // nib]) // 512 * 512)
        pos += size
    if pal_at is None: raise ValueError('palette not found in uploads')
    a = _addr(psm, w, h)
    idx = mems[0][a] if psm == 0x14 else mems[0][a] | (mems[0][a + 1] << 4)
    mem, start = mems[pal_at[0]], pal_at[1]
    def word(n): return [int(mem[n + 2*i]) | int(mem[n + 2*i + 1]) << 4 for i in range(4)]
    if psm == 0x14:
        pal = [word(start + C32[i // 8][i % 8] * 8) for i in range(16)]
    else:
        pal = []
        for i in range(256):
            j = (i & 0xE7) | ((i & 8) << 1) | ((i & 16) >> 1); y, x = j // 16, j % 16
            pal.append(word(start + (y//8*2 + x//8)*512 + ((y%8)//2*16 + C32[y%2][x%8])*8))
    img = np.array(pal, 'u1')[idx]
    img[:, :, 3] = np.minimum(np.round(img[:, :, 3].astype(float) * 255 / 128), 255)
    return Image.fromarray(img, 'RGBA')

# ------------------------------------------------------------------ geometry
def vif_batches(d, start, end):
    """PS2 VIF UNPACK stream -> batches {pos, flag, uv, col}.
    Code = u16 address|flags, u8 count, u8 command. Positions unpack to address 2:
    0x6C float4 (x,y,z,flag) or 0x6D int16x4 (x,y,z = value/256). UV 0x65 int16x2/4096.
    Colour 0x6E u8x4. UV and colour counts may be positions+1 (padding)."""
    o = start; cur = None; end = min(end, len(d) - 4)
    while o < end:
        adr, fl, num, cmd = d[o], d[o + 1], d[o + 2], d[o + 3] & 0xEF
        if fl in (0x80, 0xC0) and num:
            if cmd == 0x6C:
                if adr == 2 and num > 2 and o + 4 + 16 * num <= len(d):
                    if cur: yield cur
                    v = np.frombuffer(d, '<f4', num * 4, o + 4).reshape(-1, 4)
                    cur = {'pos': v[:, :3].copy(), 'flag': np.frombuffer(d, '<u4', num * 4, o + 4)[3::4].copy()}
                o += 4 + 16 * num; continue
            if cmd == 0x6D and adr == 2 and o + 4 + 8 * num <= len(d):
                if cur: yield cur
                r = np.frombuffer(d, '<i2', num * 4, o + 4).reshape(-1, 4)
                cur = {'pos': (r[:, :3] / 256.0).astype('f4'), 'flag': r[:, 3].astype('u4') & 0x8000}
                o += 4 + 8 * num; continue
            if cmd == 0x65:
                if cur and num - len(cur['pos']) in (0, 1):
                    cur['uv'] = np.frombuffer(d, '<i2', num * 2, o + 4).reshape(-1, 2)[:len(cur['pos'])] / 4096.0
                o += 4 + 4 * num; continue
            if cmd == 0x6E:
                if cur and num - len(cur['pos']) in (0, 1):
                    cur['col'] = np.frombuffer(d, 'u1', num * 4, o + 4).reshape(-1, 4)[:len(cur['pos'])]
                o += 4 + 4 * num; continue
        o += 4
    if cur: yield cur

def strip_triangles(flag):
    """Triangle strip; vertex flag bit 0x8000 means 'do not draw'."""
    return [(i - 2, i - 1, i) for i in range(2, len(flag)) if not flag[i] & 0x8000]

def parse_material(d, o):
    f = u32(d, o + 0x28); ref = u32(d, o + 0x40)
    mode = 'additive' if f & 0x2000100 == 0x2000100 else 'opaque_alpha_is_shine' if f & 0xC0 else \
           'cutout' if f == 0x500 else 'blend' if f & 0x1000000 else 'opaque'
    return {'offset': o, 'word_14': u32(d, o + 0x14), 'flags_28': f, 'alpha_mode_inferred': mode,
            'scroll_u': round(f32(d, o + 0x38), 4), 'scroll_v': round(f32(d, o + 0x3C), 4), 'texture_ref': ref}

def parse_node(d, o):
    """Placement node / bone: +0x20 local matrix, +0x60 world matrix (row vectors),
    +0xA0 parent, +0xA4 sibling, +0xA8 first child, group pointers from +0xE0."""
    return {'offset': o, 'local': mat4(d, o + 0x20).tolist(), 'world': mat4(d, o + 0x60).tolist(),
            'parent': u32(d, o + 0xA0), 'sibling': u32(d, o + 0xA4), 'child': u32(d, o + 0xA8)}

def all_nodes(d, listed):
    seen = list(listed); i = 0
    while i < len(seen):
        for off in (0xA0, 0xA4, 0xA8):
            c = u32(d, seen[i] + off)
            if c and c < len(d) - 0x100 and c not in seen: seen.append(c)
        i += 1
    return seen

def parse_section(d, base, hdr, label, out, textures, resident):
    """One landscape sector (base = sector start) or one model file (base = 0).
    `hdr` gives the header offsets of each table."""
    tex_recs = table(d, hdr['textures'], base) if hdr['textures'] else []
    for i, r in enumerate(tex_recs):
        name = '%s_tex%03d' % (label, i)
        try: textures[name] = decode_texture(d, base, r)
        except Exception as e: out['errors'].append('%s: %s' % (name, e))
    by_offset = {r - base: '%s_tex%03d' % (label, i) for i, r in enumerate(tex_recs)}
    by_id = {u32(d, r + 0x1C) & 0xFFFFFF: '%s_tex%03d' % (label, i) for i, r in enumerate(tex_recs)}
    if resident is not None and not resident: resident.update(by_id)
    mats = table(d, u32(d, base + hdr['materials']), base)
    groups = table(d, u32(d, base + hdr['groups']), base)
    listed = table(d, u32(d, base + hdr['nodes']), base)
    root = u32(d, base + hdr['root'])
    if root: listed = listed + [base + root]
    materials = {}
    for m in mats:
        info = parse_material(d, m); ref = info['texture_ref']
        # top bit: ID of a texture in the first landscape sector; else record offset; 0: none
        info['texture'] = (resident or by_id).get(ref & 0xFFFFFF) if ref >> 31 else by_offset.get(ref)
        materials[m] = info
    nodes = sorted(set(listed)); group_nodes = {}
    for i, n in enumerate(nodes):
        stop = nodes[i + 1] if i + 1 < len(nodes) else n + 0x400
        for o in range(n + 0xE0, min(stop, len(d) - 3), 4):
            if base + u32(d, o) in groups: group_nodes.setdefault(base + u32(d, o), []).append(n)
    meshes = []; glist = []
    for g in groups:
        count = u32(d, g + 0x1C); ml, ol = base + u32(d, g + 0x14), base + u32(d, g + 0x18)
        glist.append({'offset': g, 'flags': u32(d, g + 0x20), 'count': count, 'nodes': group_nodes.get(g, [])})
        for i in range(count):
            mat = base + u32(d, ml + 4 * i); obj = base + u32(d, ol + 4 * i)
            size, addr = u32(d, obj + 0xF0), base + u32(d, obj + 0xF4)
            if mat not in materials: materials[mat] = parse_material(d, mat); materials[mat]['texture'] = None
            for n in group_nodes.get(g, [None]):
                M = mat4(d, n + 0x60) if n else np.eye(4)
                for b in vif_batches(d, addr, addr + size):
                    meshes.append((b['pos'] @ M[:3, :3] + M[3, :3], b.get('uv'), b.get('col'),
                                   strip_triangles(b['flag']), materials[mat]['texture']))
    out['sections'].append({'label': label, 'base': base, 'materials': list(materials.values()), 'groups': glist,
                            'nodes': [parse_node(d, n) for n in nodes]})
    return meshes, mats

LAND_HDR = {'textures': 0x4C0, 'materials': 0x30, 'objects': 0x34, 'groups': 0x38, 'nodes': 0x3C, 'root': 0x54}
MODEL_HDR = {'textures': 0x4B0, 'materials': 0x20, 'objects': 0x24, 'groups': 0x28, 'nodes': 0x2C, 'root': 0x44}

def parse_landscape(d):
    """Sectors start 16-byte aligned with u32 0x10, 0x4C0 at +0x2C and a texture table at +0x4C0."""
    out = {'sections': [], 'errors': []}; textures = {}; meshes = []; resident = {}
    sectors = [s for s in range(0, len(d) - 0x600, 16) if u32(d, s) == 0x10 and u32(d, s + 0x2C) == 0x4C0 and u32(d, s + 0x4C4) < 500]
    for i, s in enumerate(sectors):
        meshes += parse_section(d, s, LAND_HDR, 's%02d' % i, out, textures, resident)[0]
    out['sector_offsets'] = sectors
    return out, textures, meshes

def skinned_meshes(d, mats):
    """Header +0x38 -> meshes. Material comes from records {1, material list, mesh list, count}.
    Mesh +0x80 vertex count, +0x90 descriptor {+0 positions, +8 UVs, +20 colours}. Positions are
    64-byte blocks for two vertices: float4, float4 (w & 0x8000 = no triangle), 4 weights
    (A1,A2,B1,B2), 2 u16 joint pairs (low byte/4, high byte/4)."""
    meshes = table(d, u32(d, 0x38)); link = {}
    ms = set(meshes)
    for o in range(0, len(d) - 16, 4):
        if ms and u32(d, o) == 1 and 0 < u32(d, o + 12) <= len(ms):
            n, ml, el = u32(d, o + 12), u32(d, o + 4), u32(d, o + 8)
            if ml + 4*n <= len(d) and el + 4*n <= len(d) and all(u32(d, el+4*q) in ms and u32(d, ml+4*q) in mats for q in range(n)):
                for q in range(n): link[u32(d, el + 4*q)] = u32(d, ml + 4*q)
    result = []
    for m in meshes:
        cnt = u32(d, m + 0x80); desc = u32(d, m + 0x90)
        vo, uo, co = u32(d, desc), u32(d, desc + 8), u32(d, desc + 20)
        pos, flag, weights, joints = [], [], [], []
        for v in range(cnt):
            g = vo + (v // 2) * 64; side = v % 2
            pos.append(np.frombuffer(d, '<f4', 3, g + side * 16)); flag.append(u32(d, g + side * 16 + 12))
            weights.append(floats(d, g + 32 + 8 * side, 2))
            j = struct.unpack_from('<H', d, g + 48 + 2 * side)[0]; joints.append([(j & 255) // 4, (j >> 8) // 4])
        result.append({'offset': m, 'material': link.get(m), 'positions': np.array(pos),
                       'uv': np.frombuffer(d, '<i2', cnt * 2, uo).reshape(-1, 2) / 4096.0,
                       'colours': np.frombuffer(d, 'u1', cnt * 4, co).reshape(-1, 4),
                       'weights': weights, 'joints': joints, 'triangles': strip_triangles(flag)})
    return result

def parse_model(d):
    out = {'sections': [], 'errors': []}; textures = {}
    meshes, mats = parse_section(d, 0, MODEL_HDR, 'model', out, textures, None)
    by_mat = {m['offset']: m['texture'] for m in out['sections'][0]['materials']}
    out['node_order'] = all_nodes(d, table(d, u32(d, 0x2C)))
    out['skinned'] = []
    for s in skinned_meshes(d, set(mats)):
        meshes.append((s['positions'], s['uv'], s['colours'], s['triangles'], by_mat.get(s['material'])))
        out['skinned'].append({'offset': s['offset'], 'material': s['material'], 'vertices': len(s['positions']),
                               'weights': s['weights'], 'joints': s['joints']})
    return out, textures, meshes

# ------------------------------------------------------------------ small files
def parse_ptx(d):
    """Standalone texture: one record at offset 0."""
    img = decode_texture(d, 0, 0)
    return {'width': img.width, 'height': img.height, 'format': d[0x5C]}, {'image': img}, []

def parse_race(d):
    """Header: section offsets. Records are 4x4 matrices. Section 0 = start grid, 3 = route."""
    off = list(struct.unpack_from('<10I', d, 0)); out = {'section_offsets': off, 'sections': {}}
    starts = sorted(o for o in set(off) if 0 < o < len(d)) + [len(d)]
    for a, b in zip(starts, starts[1:]):
        found = []
        for o in range(a, b - 63, 16):
            M = np.frombuffer(d, '<f4', 16, o).reshape(4, 4)
            if np.isfinite(M).all() and M[3, 3] == 1 and (M[:3, 3] == 0).all() and np.allclose(np.linalg.norm(M[:3, :3], axis=1), 1, atol=.05):
                found.append({'offset': o, 'matrix': M.tolist()})
        out['sections'][str(off.index(a))] = found
    return out, {}, []

def parse_trackinfo(d):
    """0x30 bit 4/1 = fog enable; 0x34 fog RGBA; 0x38 near; 0x3C far (read by the game at 0x1AC278)."""
    return {'header_u32': [u32(d, i) for i in range(0, 0x30, 4)], 'fog_enabled': u32(d, 0x30), 'fog_rgba': rgba(d, 0x34),
            'fog_near': f32(d, 0x38), 'fog_far': f32(d, 0x3C), 'floats_44_54_guess': floats(d, 0x44, 5),
            'offset_68': u32(d, 0x68), 'position_80_guess': floats(d, 0x80, 3),
            'entries_guess': [dict(zip(('type', 'start', 'count_a', 'count_b', 'flag'), struct.unpack_from('<5i', d, o)),
                                   rgb=rgba(d, o + 20)[:3]) for o in range(0x98, 0x98 + 15 * 24, 24)],
            'vector_278': floats(d, 0x278, 4), 'colours_288': [rgba(d, o) for o in (0x288, 0x28C, 0x290)]}, {}, []

def parse_lightsetup(d):
    """Three RGBA colours at 0x1C/0x30/0x44, three directional lights from 0x50 {float4 dir, RGBA,
    type, 0, range}, then point lights from 0xB0 {float4 pos, RGBA, type, 0, radius}."""
    light = lambda o: {'vector': floats(d, o, 4), 'rgba': rgba(d, o + 16), 'type': u32(d, o + 20), 'range': f32(d, o + 28)}
    return {'ambient_candidates': [rgba(d, o) for o in (0x1C, 0x30, 0x44)],
            'directional': [light(0x50 + 32 * i) for i in range(3)],
            'point': [light(o) for o in range(0xB0, len(d) - 31, 32) if u32(d, o + 20) == 2]}, {}, []

def parse_objectset(d):
    """u32 count at +4; 0x50-byte records from 0x20: 4x4 placement matrix, u32 type ID."""
    n = u32(d, 4)
    return {'count': n, 'objects': [{'matrix': mat4(d, 0x20 + i*0x50).tolist(), 'type_id': u32(d, 0x20 + i*0x50 + 64)}
                                    for i in range(n)]}, {}, []

def parse_registry(d):
    """Null-terminated strings; an entry is ..., type, path, 'ID', number."""
    s = [m.group().decode() for m in re.finditer(rb'[ -~]+(?=\x00)', d)]
    return {int(s[i + 1]): {'type': s[i - 2], 'path': s[i - 1]} for i in range(2, len(s) - 1) if s[i] == 'ID' and s[i + 1].isdigit()}

def parse_obj(d):
    """128-byte files: +0x48 own ID, +0x70 model ID. Larger: u32 at the offset stored at +0x4C is the model ID."""
    if len(d) == 128: return {'id': u32(d, 0x48), 'model_id': u32(d, 0x70)}, {}, []
    p = u32(d, 0x4C)
    return {'model_id': u32(d, p) if p + 4 <= len(d) else None, 'size': len(d)}, {}, []

def parse_gaglist(d):
    """Partial: records begin with 0xAA0000xx (xx = class). Values are listed, meanings unknown."""
    marks = [o for o in range(0, len(d) - 3, 4) if u32(d, o) >> 8 == 0xAA0000]
    recs = []
    for a, b in zip(marks, marks[1:] + [len(d)]):
        vals = {}
        for o in range(a + 4, b - 3, 4):
            v = u32(d, o)
            if v and v != 0xBCBCBCBC:
                f = f32(d, o); vals['+0x%x' % (o - a)] = round(f, 5) if 1e-4 < abs(f) < 1e7 else v
        recs.append({'offset': a, 'class': u32(d, a) & 255, 'values': vals})
    return {'records': recs}, {}, []

def parse_anim(d, wrapped):
    """Compressed animation. .PS2_ANIMBLOCK_MAIN offsets are given; .PS2_ANIM_MAIN is 0x20 earlier.
    0x34 frames, 0x38 seconds, 0x3C frames/segment, 0x40 segments, 0x44 channels (7 per bone),
    0x58 rotation unit, 0x5C position unit, 0x68 segment offsets, 0x6C type bytes, 0x74 bit widths,
    0x78 data. Segment (big-endian bit stream), per channel: signed start of type[bone]+1 bytes,
    then if width>0, (frames/segment - 1) signed residuals, padded to a byte."""
    h = -0x20 if wrapped else 0
    g = lambda o: u32(d, o + h); gf = lambda o: f32(d, o + h)
    frames, dur, per, ns, nd = g(0x34), gf(0x38), g(0x3C), g(0x40), g(0x44)
    qs, ts, nb = gf(0x58), gf(0x5C), nd // 7
    offs = [u32(d, g(0x68) + 4*i) for i in range(ns + 1)]; types = list(d[g(0x6C):g(0x70)]); wid, data = g(0x74), g(0x78)
    segs = []; mismatched = 0
    for s in range(ns):
        seg = d[data + offs[s]:data + offs[s + 1]]; pos = 0
        big = int.from_bytes(seg, 'big'); total = len(seg) * 8
        def take(n):
            nonlocal pos
            v = (big >> (total - pos - n)) & ((1 << n) - 1); pos += n
            return v - (1 << n) if v >> (n - 1) else v
        start = np.zeros(nd); res = np.zeros((per, nd))
        for c in range(nd):
            w = d[wid + nd*s + c]; start[c] = take(8 * (types[c // 7] + 1))
            if w:
                for i in range(1, per): res[i, c] = take(w)
                pos = (pos + 7) // 8 * 8
        mismatched += pos // 8 != len(seg)
        segs.append((start, res))
    curve = []
    for fr in range(frames):
        s = min(fr // per, ns - 1); i = fr - s * per; start, res = segs[s]
        end = segs[s + 1][0] if s + 1 < ns else segs[0][0]          # last-segment end rule: least certain
        v = (start + (end - start) * i / per + res[i]).reshape(-1, 7)
        v[:, :4] *= qs; v[:, 4:] *= ts
        v[:, :4] /= np.linalg.norm(v[:, :4], axis=1)[:, None] + 1e-12
        curve.append(np.round(v, 6).tolist())
    return {'frames': frames, 'seconds': dur, 'fps': 30, 'frames_per_segment': per, 'segments': ns, 'bones': nb,
            'segment_size_mismatches': mismatched, 'channel_order': ['qx', 'qy', 'qz', 'qw', 'tx', 'ty', 'tz'],
            'samples': curve}, {}, []

PARSERS = {
    'PS2_LANDSCAPE_MAIN': parse_landscape, 'PS2_MODEL_MAIN': parse_model, 'PS2_PTX_MAIN': parse_ptx,
    'PS2_RACE_MAIN': parse_race, 'PS2_TRACKINFO_MAIN': parse_trackinfo, 'PS2_LIGHTSETUP_MAIN': parse_lightsetup,
    'PS2_EOB_MAIN': parse_objectset, 'PS2_OBJ_MAIN': parse_obj, 'PS2_GAGLIST_MAIN': parse_gaglist,
    'PS2_ANIMBLOCK_MAIN': lambda d: parse_anim(d, False), 'PS2_ANIM_MAIN': lambda d: parse_anim(d, True),
    'PS2_INI_MAIN': lambda d: (parse_registry(d), {}, []),
}

# ------------------------------------------------------------------ output
def write_obj(path, meshes):
    with open(path, 'w') as f, open(path[:-4] + '.mtl', 'w') as mtl:
        f.write('mtllib %s\n' % os.path.basename(path[:-4] + '.mtl')); base = 1; used = set()
        for pos, uv, col, tris, texname in meshes:
            if not tris: continue
            if uv is None: uv = np.zeros((len(pos), 2))
            f.write('usemtl %s\n' % (texname or 'none'))
            if (texname or 'none') not in used:
                used.add(texname or 'none'); mtl.write('newmtl %s\n' % (texname or 'none'))
                if texname: mtl.write('map_Kd textures/%s.png\n' % texname)
            for i, p in enumerate(pos):
                c = col[i][:3] / 128.0 if col is not None else (1, 1, 1)
                f.write('v %f %f %f %f %f %f\n' % (*p, *c))         # raw game axes; negate X to view
            for t in uv: f.write('vt %f %f\n' % (t[0], 1 - t[1]))
            for a, b, c in tris: f.write('f %d/%d %d/%d %d/%d\n' % (a+base, a+base, b+base, b+base, c+base, c+base))
            base += len(pos)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+'); ap.add_argument('--out', default='parsed'); ap.add_argument('--registry')
    a = ap.parse_args()
    files = []
    for p in a.paths:
        files += [os.path.join(r, n) for r, _, ns in os.walk(p) for n in ns] if os.path.isdir(p) else [p]
    registry = parse_registry(open(a.registry, 'rb').read()) if a.registry else {}
    ok, failed, skipped = 0, [], {}
    for path in sorted(files):
        name = os.path.basename(path); ext = name.split('.', 1)[-1]
        fn = PARSERS.get(ext)
        if not fn: skipped[ext] = skipped.get(ext, 0) + 1; continue
        dest = os.path.join(a.out, os.path.basename(os.path.dirname(os.path.abspath(path))))
        os.makedirs(dest, exist_ok=True)
        try:
            info, textures, meshes = fn(open(path, 'rb').read())
            if ext == 'PS2_EOB_MAIN':
                for o in info['objects']: o['path'] = registry.get(o['type_id'], {}).get('path')
            stem = os.path.join(dest, name.replace('.PS2_', '_').replace('_MAIN', ''))
            json.dump(info, open(stem + '.json', 'w'), default=float)
            if textures:
                os.makedirs(os.path.join(dest, 'textures'), exist_ok=True)
                prefix = '' if ext != 'PS2_PTX_MAIN' else name.split('.')[0] + '_'
                if ext == 'PS2_MODEL_MAIN':                          # keep names unique between models
                    tag = name.split('.')[0] + '_'
                    textures = {tag + k: v for k, v in textures.items()}
                    meshes = [(p, u, c, t, tag + n if n else None) for p, u, c, t, n in meshes]
                for k, im in textures.items(): im.save(os.path.join(dest, 'textures', prefix + k + '.png'))
            if meshes: write_obj(stem + '.obj', meshes)
            errs = info.get('errors') if isinstance(info, dict) else None
            if errs: failed.append((path, '; '.join(errs[:3])))
            ok += 1
        except Exception as e:
            failed.append((path, '%s: %s' % (type(e).__name__, e)))
    print('parsed %d files' % ok)
    for p, e in failed: print('PROBLEM', p, e)
    if skipped: print('no parser for:', ', '.join('%s (%d)' % kv for kv in sorted(skipped.items())))

if __name__ == '__main__':
    main()
