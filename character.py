#!/usr/bin/env python3
"""Convert MotorStorm (PS2) character models to textured, rigged, animated GLB files.

  pip install numpy pillow
  python motorstorm_character.py CHARACTER.zip TEXTURE_FOLDER Female_Idle.zip -o out
  python motorstorm_character.py model.PS2_MODEL_MAIN --body b.PS2_PTX_MAIN --head h.PS2_PTX_MAIN

Inputs can be any mix of zips, folders and files. The format was reverse
engineered from one character (FemaleMotorcross LOD01), so treat other
models as experimental.
"""
import argparse, io, json, struct, sys, tempfile, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

# Joint names by bone ID, judged from joint positions on the female rider.
NAMES = dict(enumerate(
    "pelvis thigh_R shin_R spine chest clavicle_R upperarm_R forearm_R hand_R head "
    "clavicle_L upperarm_L forearm_L hand_L thigh_L shin_L".split()))


def decode_texture(path):
    """8-bit paletted, swizzled PS2 texture -> RGBA image."""
    d = Path(path).read_bytes()
    w, h = struct.unpack_from("<HH", d, 0x18)
    if len(d) != 0x200 + w * h + 1024:
        raise ValueError(f"unsupported texture layout ({w}x{h}, {len(d)} bytes)")
    pix = np.frombuffer(d, "u1", w * h, 0x200)
    pal = np.frombuffer(d, "u1", 1024, 0x200 + w * h).reshape(256, 4).copy()
    pal[:, 3] = np.minimum(pal[:, 3].astype(int) * 2, 255)
    pal = pal[[(i & 0xE7) | ((i & 8) << 1) | ((i & 16) >> 1) for i in range(256)]]
    y, x = np.mgrid[0:h, 0:w]
    block = (y & ~15) * w + (x & ~15) * 2
    shift = (((y + 2) >> 2) & 1) * 4
    column = ((((y & ~3) >> 1) + (y & 1)) & 7) * w * 2 + ((x + shift) & 7) * 4
    byte = ((y >> 1) & 1) + ((x >> 2) & 2)
    return Image.fromarray(pal[pix[block + column + byte]], "RGBA")


def decode_animation(path):
    """PS2_ANIM_MAIN -> (values[frames, tracks, qx qy qz qw tx ty tz], bone hashes, seconds).

    Layout taken from the game's decompressor. A channel is a line from one
    block's start value to the next block's, plus a signed delta per frame.
    """
    d = Path(path).read_bytes()
    u = lambda o: struct.unpack_from("<I", d, o)[0]
    frames, seconds = u(0x14), struct.unpack_from("<f", d, 0x18)[0]
    size_of_block, blocks, tracks = u(0x1C), u(0x20), u(0x2C)
    if d[u(0x50):u(0x54)].strip(b"\x01") or any(u(u(0x40) + 4 * j) != 7 for j in range(tracks)):
        raise ValueError("animation uses an encoding that has not been seen")
    start_bytes = [b + 1 for b in d[u(0x4C):u(0x4C) + tracks]]
    widths = np.frombuffer(d, "u1", blocks * tracks * 7, u(0x54)).reshape(blocks, tracks, 7)
    base = u(0x58)

    def signed(o, n):
        return int.from_bytes(d[o:o + n], "big", signed=True)

    starts, deltas = [], []
    for b in range(blocks):
        o = base + u(u(0x48) + 4 * b)
        start, delta = np.zeros((tracks, 7)), np.zeros((size_of_block, tracks, 7))
        for j in range(tracks):
            for c in range(7):
                w, n = int(widths[b, j, c]), start_bytes[j]
                length = (w * (size_of_block - 1) + 8 * n + 7) // 8
                start[j, c] = signed(o, n)
                bits, total = int.from_bytes(d[o + n:o + length], "big"), 8 * (length - n)
                for f in range(1, size_of_block if w else 1):
                    v = (bits >> (total - w * f)) & ((1 << w) - 1)
                    delta[f, j, c] = v - (1 << w) if v >> (w - 1) else v
                o += length
        starts.append(start)
        deltas.append(delta)
    o, last = base + u(u(0x48) + 4 * blocks), []
    for j in range(tracks):
        for c in range(7):
            last.append(signed(o, start_bytes[j]))
            o += start_bytes[j]
    last = np.array(last, float).reshape(tracks, 7)
    starts.append(last)
    out = np.zeros((frames, tracks, 7))
    span = size_of_block + 1   # the game really does divide by 41, not 40
    for f in range(frames):
        b = min(f // size_of_block, blocks - 1)
        k = f - b * size_of_block
        out[f] = (starts[b] * (span - k) + starts[b + 1] * k) / span + deltas[b][k]
    out[-1] = last
    out[..., :4] *= struct.unpack_from("<f", d, 0x38)[0]
    out[..., 4:] *= struct.unpack_from("<f", d, 0x3C)[0]
    out[..., :4] /= np.linalg.norm(out[..., :4], axis=2, keepdims=True)
    for f in range(1, frames):  # keep neighbouring quaternions on the same side
        out[f, (out[f, :, :4] * out[f - 1, :, :4]).sum(1) < 0, :4] *= -1
    return out, [u(u(0x44) + 4 * j) for j in range(tracks)], seconds


def quaternion(m):
    """Row-vector rotation matrix (as stored by the game) -> x y z w."""
    r = m[:3, :3].T
    r = r / np.linalg.norm(r, axis=0)
    k = np.array([
        [r[0, 0] - r[1, 1] - r[2, 2], 0, 0, 0],
        [r[0, 1] + r[1, 0], r[1, 1] - r[0, 0] - r[2, 2], 0, 0],
        [r[0, 2] + r[2, 0], r[1, 2] + r[2, 1], r[2, 2] - r[0, 0] - r[1, 1], 0],
        [r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1], r.trace()]])
    q = np.linalg.eigh(k)[1][:, -1]
    return (q if q[3] >= 0 else -q).tolist()


class Model:
    def __init__(self, path):
        d = self.d = Path(path).read_bytes()
        u = self.u = lambda o: struct.unpack_from("<I", d, o)[0]
        # bone records
        table = u(0x2C)
        records = [u(u(table + 8) + 4 * i) for i in range(u(table + 4))]
        # skinned joints, in the order the vertex bone indices use
        skin = u(0x40)
        self.joints = [u(u(skin + 0x20) + 4 * i) for i in range(u(skin + 0x18))]
        if not self.joints or any(j not in records for j in self.joints):
            raise ValueError("skeleton layout not recognised")
        self.parent = [self.joints.index(u(j + 0xA0)) if u(j + 0xA0) in self.joints else None
                       for j in self.joints]
        self.ids = [u(j + 0xBC) - 0x64 for j in self.joints]
        self.hashes = [u(j + 0xB8) for j in self.joints]
        self.world = []
        for j in self.joints:
            m = np.frombuffer(d, "<f4", 16, j + 0x60).reshape(4, 4).astype(float)
            m[:, 3] = [0, 0, 0, 1]
            self.world.append(m)
        meshes = u(0x38)
        self.parts = []
        for i in range(u(meshes + 4)):
            m = u(u(meshes + 8) + 4 * i)
            # only single-submesh meshes have been seen; the 0x20 step is a guess
            for s in range(struct.unpack_from("<H", d, m + 0x7E)[0]):
                e = m + 0x80 + 0x20 * s
                self.parts.append(self.part(u(e), u(e + 4), u(e + 0x10)))

    def part(self, count, material, streams):
        d, u = self.d, self.u
        vpos, uvpos, stride = u(streams), u(streams + 8), u(streams + 0x18)
        if stride not in (32, 48):
            raise ValueError(f"unknown vertex stride {stride}")
        P, F, N, J, W = [], [], [], np.zeros((count, 4), "u1"), np.zeros((count, 4), "f4")
        for k in range(count):
            if stride == 32:        # one vertex, up to 4 bones
                o = vpos + 32 * k
                pos, weights = o, struct.unpack_from("<4h", d, o + 8)
                bones, normal = d[o + 16:o + 20], o + 24
            else:                   # two vertices per record, 2 bones each
                o, h = vpos + 48 * (k // 2), k % 2
                pos, weights = o + 8 * h, struct.unpack_from("<2h", d, o + 16 + 4 * h)
                bones, normal = d[o + 24 + 2 * h:o + 26 + 2 * h], o + 32 + 8 * h
            x, y, z, flag = struct.unpack_from("<3hH", d, pos)
            P.append((x, y, z))
            F.append(flag)
            N.append(struct.unpack_from("<3h", d, normal))
            for s, (b, w) in enumerate(zip(bones, weights)):
                if w:
                    if b // 4 >= len(self.joints):
                        raise ValueError("bone index out of range")
                    J[k, s], W[k, s] = b // 4, w
        P, N = np.array(P, "f4") / 4096, np.array(N, "f4") / 4096
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
        W /= np.maximum(W.sum(1, keepdims=True), 1e-9)
        tris = []
        for k in range(2, count):   # triangle strips; bit 15 = "don't draw"
            if F[k] & 0x8000:
                continue
            a, b, c = k - 2, k - 1, k
            face = np.cross(P[b] - P[a], P[c] - P[a])
            if np.linalg.norm(face) < 1e-9:
                continue
            if face @ (N[a] + N[b] + N[c]) < 0:
                b, c = c, b
            tris.append((a, b, c))
        uv = np.frombuffer(d, "<i2", count * 2, uvpos).reshape(-1, 2).astype("f4") / 4096
        head = sum(W[J == n].sum() for n, i in enumerate(self.ids) if i == 9)
        return dict(P=P, N=N, UV=uv, J=J, W=W, T=np.array(tris, "u2"),
                    material=material, is_head=head > count / 2)


def write_glb(path, model, parts, textures, animations=()):
    buf, views, accessors = bytearray(), [], []

    def view(data, target=None):
        buf.extend(b"\0" * (-len(buf) % 4))
        views.append(dict(buffer=0, byteOffset=len(buf), byteLength=len(data),
                          **({"target": target} if target else {})))
        buf.extend(data)
        return len(views) - 1

    def add(a, kind, ctype, target=None, bounds=False):
        acc = dict(bufferView=view(a.tobytes(), target), componentType=ctype, count=len(a), type=kind)
        if bounds:
            acc.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        accessors.append(acc)
        return len(accessors) - 1

    nodes = []
    for n, (world, parent) in enumerate(zip(model.world, model.parent)):
        local = world if parent is None else world @ np.linalg.inv(model.world[parent])
        local[:, 3] = [0, 0, 0, 1]
        node = dict(name=NAMES.get(model.ids[n], f"bone_{model.ids[n]}"), translation=local[3, :3].tolist(), rotation=quaternion(local))
        children = [c for c, p in enumerate(model.parent) if p == n]
        if children:
            node["children"] = children
        nodes.append(node)
    inverse = np.array([np.linalg.inv(m).ravel() for m in model.world], "f4")
    inverse[:, [3, 7, 11]], inverse[:, 15] = 0, 1
    bind = add(inverse, "MAT4", 5126)
    roots = [n for n, p in enumerate(model.parent) if p is None]

    images, image_index, materials, meshes = [], {}, [], []
    for name, p in parts:
        mat = dict(name=name, doubleSided=True, pbrMetallicRoughness=dict(
            metallicFactor=0, roughnessFactor=0.9, baseColorFactor=[0.7, 0.7, 0.72, 1]))
        slot = "head" if p["is_head"] else "body"
        # material 2+ are alternate heads that use textures we can't identify
        if slot in textures and p["material"] < 2:
            if slot not in image_index:
                png = io.BytesIO()
                textures[slot].save(png, "PNG")
                image_index[slot] = len(images)
                images.append(dict(bufferView=view(png.getvalue()), mimeType="image/png", name=slot))
            mat["pbrMetallicRoughness"].update(
                baseColorFactor=[1, 1, 1, 1], baseColorTexture=dict(index=image_index[slot]))
            if slot == "head":
                mat.update(alphaMode="MASK", alphaCutoff=0.3)
        attrs = dict(
            POSITION=add(p["P"], "VEC3", 5126, 34962, True), NORMAL=add(p["N"], "VEC3", 5126, 34962),
            TEXCOORD_0=add(p["UV"], "VEC2", 5126, 34962), JOINTS_0=add(p["J"], "VEC4", 5121, 34962),
            WEIGHTS_0=add(p["W"], "VEC4", 5126, 34962))
        meshes.append(dict(name=name, primitives=[dict(
            attributes=attrs, material=len(materials),
            indices=add(p["T"].ravel(), "SCALAR", 5123, 34963))]))
        materials.append(mat)
        roots.append(len(nodes))
        nodes.append(dict(name=name, mesh=len(meshes) - 1, skin=0))

    gltf = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=roots)], nodes=nodes,
                meshes=meshes, materials=materials, accessors=accessors, bufferViews=views,
                skins=[dict(joints=list(range(len(model.joints))), inverseBindMatrices=bind)],
                buffers=[dict(byteLength=len(buf) + (-len(buf) % 4))])
    if images:
        gltf.update(images=images, textures=[dict(source=i) for i in range(len(images))])
    clips = []
    for name, (values, hashes, seconds) in animations:
        if any(h not in model.hashes for h in hashes):
            print(f"  {name}: skeleton does not match, skipped")
            continue
        times = np.linspace(0, seconds, len(values), dtype="f4")
        clock = add(times, "SCALAR", 5126)
        accessors[clock].update(min=[0.0], max=[float(times[-1])])
        samplers, channels = [], []
        for track, h in enumerate(hashes):
            for target, kind, data in (("rotation", "VEC4", values[:, track, :4]),
                                       ("translation", "VEC3", values[:, track, 4:])):
                channels.append(dict(sampler=len(samplers), target=dict(node=model.hashes.index(h), path=target)))
                samplers.append(dict(input=clock, output=add(data.astype("f4"), kind, 5126)))
        clips.append(dict(name=name, samplers=samplers, channels=channels))
    if clips:
        gltf["animations"] = clips
        gltf["buffers"] = [dict(byteLength=len(buf) + (-len(buf) % 4))]
    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    buf.extend(b"\0" * (-len(buf) % 4))
    Path(path).write_bytes(
        struct.pack("<III", 0x46546C67, 2, 28 + len(js) + len(buf))
        + struct.pack("<II", len(js), 0x4E4F534A) + js
        + struct.pack("<II", len(buf), 0x004E4942) + bytes(buf))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("-o", "--out", default="converted")
    ap.add_argument("--body", help="body texture (overrides auto-detection)")
    ap.add_argument("--head", help="head texture (overrides auto-detection)")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        files = []
        queue, n = [Path(i) for i in args.inputs], 0
        while queue:  # zips inside folders are unpacked too
            item = queue.pop(0)
            if item.is_dir():
                queue += sorted(item.iterdir())
            elif item.suffix.lower() == ".zip":
                n += 1
                dest = Path(tmp) / str(n)
                zipfile.ZipFile(item).extractall(dest)
                queue.append(dest)
            else:
                files.append(item)
        models = [f for f in files if f.name.upper().endswith(".PS2_MODEL_MAIN")]
        if not models:
            sys.exit("No .PS2_MODEL_MAIN file found.")
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        failed = 0
        animations = []
        for f in files:
            if f.name.upper().endswith(".PS2_ANIM_MAIN"):
                try:
                    animations.append((f.name.split(".")[0], decode_animation(f)))
                except (ValueError, struct.error, IndexError) as err:
                    failed += 1
                    print(f"{f.name}: FAILED ({err})")
        for path in models:
            try:
                model = Model(path)
                stem = path.name.split(".")[0]
                lod = stem.lower()[-5:] if "lod" in stem.lower()[-5:] else ""
                textures = {}
                for slot in ("body", "head"):
                    chosen = getattr(args, slot)
                    if not chosen:
                        found = [f for f in files if f.name.upper().endswith(".PS2_PTX_MAIN")
                                 and slot in f.name.lower() and lod in f.name.lower()]
                        if len(found) > 1:
                            print(f"  several {slot} textures, using {found[0].name} (override with --{slot})")
                        chosen = found[0] if found else None
                    if chosen:
                        textures[slot] = decode_texture(chosen)
                        textures[slot].save(out / f"{stem}_{slot}.png")
                    else:
                        print(f"  no {slot} texture found, leaving it grey")
                named = [(f"part{i}_{'head' if p['is_head'] else 'body'}", p)
                         for i, p in enumerate(model.parts) if len(p["T"])]
                write_glb(out / f"{stem}.glb", model, [x for x in named if x[1]["material"] == 0], textures, animations)
                write_glb(out / f"{stem}_all_parts.glb", model, named, textures, animations)
                print(f"{path.name}: OK, {len(named)} parts, {len(model.joints)} joints, {len(animations)} animations read")
            except (ValueError, struct.error, IndexError, OSError) as err:
                failed += 1
                print(f"{path.name}: FAILED ({err})")
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
