#!/usr/bin/env python3
"""
Extract and pack "PAK " archives (Motorstorm Arctic Edge, PSP/PS2 layout).

  python pak_tool.py list    MAIN.PAK
  python pak_tool.py extract MAIN.PAK folder
  python pak_tool.py pack    folder NEW.PAK

Format (little endian):
  header   "PAK ", version, file count ^ 0xA3DA79B6, string table size,
           directory name length (with null)
  dirname  XOR 0xC5
  entries  name offset, data offset, size, size again (one per file)
  strings  null-terminated names, XOR 0xB5
  data     starts on a 0x800 boundary

Extraction writes _pak.json into the folder. It records the file order, names
and BBZL headers, so packing does not need the original archive.
"""
import argparse
import hashlib
import json
import struct
import sys
import zlib
from pathlib import Path

MAGIC = b"PAK "
HEADER = struct.Struct("<4sIIII")
ENTRY = struct.Struct("<IIII")
COUNT_KEY, DIR_KEY, STR_KEY = 0xA3DA79B6, 0xC5, 0xB5
SECTOR = 0x800
MANIFEST = "_pak.json"


def xor(data, key):
    return bytes(b ^ key for b in data)


def align(value, boundary):
    return (value + boundary - 1) // boundary * boundary


def digest(data):
    return hashlib.sha1(data).hexdigest()


# ---------------------------------------------------------------- reading

def read_pak(f):
    head = f.read(HEADER.size)
    if len(head) < HEADER.size or head[:4] != MAGIC:
        raise ValueError("not a PAK file")
    _, version, count, strings_size, dir_size = HEADER.unpack(head)
    count ^= COUNT_KEY
    dirname = xor(f.read(dir_size), DIR_KEY).split(b"\0")[0].decode("latin-1")
    table = f.read(count * ENTRY.size)
    strings = xor(f.read(strings_size), STR_KEY)
    if len(table) != count * ENTRY.size or len(strings) != strings_size:
        raise ValueError("archive is truncated")
    files = []
    for name_at, offset, size, _ in ENTRY.iter_unpack(table):
        name = strings[name_at:].split(b"\0")[0].decode("latin-1")
        files.append((name, offset, size))
    return version, dirname, files


# ---------------------------------------------------------------- BBZL

def unpack_bbzl(blob):
    """Return (data, recipe) if the blob can be rebuilt later, else None.

    The BBZL header is undocumented. This handles one zlib or deflate stream
    and updates any header field that holds one of the sizes.
    """
    if blob[:4] != b"BBZL":
        return None
    for wbits in (15, -15):
        for start in range(4, 33):
            stream = zlib.decompressobj(wbits)
            try:
                data = stream.decompress(blob[start:])
            except zlib.error:
                continue
            tail = stream.unused_data
            if not stream.eof or not data or tail.strip(b"\0"):
                continue
            packed = len(blob) - start - len(tail)
            sizes = {len(data): "data", packed: "packed", packed + start: "total"}
            fields = []
            for pos in range(4, start - 3, 4):
                value = struct.unpack_from("<I", blob, pos)[0]
                if value in sizes:
                    fields.append([pos, sizes[value]])
            if start > 4 and not fields:
                return None
            return data, {"header": blob[:start].hex(), "fields": fields,
                          "wbits": wbits, "tail": len(tail)}
    return None


def pack_bbzl(data, recipe):
    comp = zlib.compressobj(9, zlib.DEFLATED, recipe["wbits"])
    stream = comp.compress(data) + comp.flush()
    header = bytearray.fromhex(recipe["header"])
    sizes = {"data": len(data), "packed": len(stream),
             "total": len(stream) + len(header)}
    for pos, kind in recipe["fields"]:
        struct.pack_into("<I", header, pos, sizes[kind])
    return bytes(header) + stream + bytes(recipe["tail"])


# ---------------------------------------------------------------- extract

def disk_path(name, used):
    """Turn an archive name into a safe, unique relative path."""
    parts = [p.replace(":", "_") for p in name.replace("\\", "/").split("/")
             if p not in ("", ".", "..")]
    path = Path(*(parts or ["unnamed"]))
    candidate, n = path, 2
    while candidate.as_posix().lower() in used:
        candidate = path.with_name(f"{path.stem}__{n}{path.suffix}")
        n += 1
    used.add(candidate.as_posix().lower())
    return candidate.as_posix()


def extract(pak, folder):
    folder = Path(folder)
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("extract into a new or empty folder")
    with open(pak, "rb") as f:
        version, dirname, files = read_pak(f)
        used, records, kept_raw = {MANIFEST}, [], 0
        for name, offset, size in files:
            f.seek(offset)
            data = f.read(size)
            if len(data) != size:
                raise ValueError(f"{name}: data outside archive")
            record = {"path": disk_path(name, used), "name": name}
            if data[:4] == b"BBZL":
                result = unpack_bbzl(data)
                if result:
                    data, record["bbzl"] = result
                else:
                    kept_raw += 1
            record["sha1"] = digest(data)
            target = folder / record["path"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            records.append(record)
    manifest = {
        "version": version,
        "dirname": dirname,
        "separator": "\\" if any("\\" in n for n, _, _ in files) else "/",
        "alignment": next(a for a in (SECTOR >> i for i in range(12))
                          if all(o % a == 0 for _, o, _ in files)),
        "files": records,
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=1), "utf-8")
    print(f"extracted {len(records)} files")
    if kept_raw:
        print(f"{kept_raw} BBZL files have an unsupported layout, kept compressed")


# ---------------------------------------------------------------- pack

def pack(folder, out):
    folder, out = Path(folder), Path(out)
    if not folder.is_dir():
        raise ValueError("folder not found")
    if folder.resolve() in out.resolve().parents:
        raise ValueError("write the PAK outside the folder being packed")

    manifest_path = folder / MANIFEST
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text("utf-8"))
    else:
        print(f"note: no {MANIFEST}, using defaults (nothing compressed)")
        manifest = {"version": 1, "dirname": folder.name, "separator": "/",
                    "alignment": SECTOR, "files": []}

    present = {p.relative_to(folder).as_posix(): p
               for p in folder.rglob("*") if p.is_file() and p != manifest_path}

    by_path = {r["path"]: r for r in manifest["files"]}
    by_hash = {r["sha1"]: r for r in manifest["files"] if "bbzl" in r}
    # original order first, then new or moved files alphabetically
    order = [p for p in by_path if p in present]
    order += sorted(set(present) - set(by_path))

    names, blobs = [], []
    for path in order:
        data = present[path].read_bytes()
        record = by_path.get(path)
        if record:
            name = record["name"]
        else:
            name = path.replace("/", manifest["separator"])
            record = by_hash.get(digest(data))  # moved or renamed, unedited
            print(f"new path: {path}" + ("" if record else " (stored uncompressed)"))
        if record and "bbzl" in record and data[:4] != b"BBZL":
            data = pack_bbzl(data, record["bbzl"])
        names.append(name.encode("latin-1") + b"\0")
        blobs.append(data)

    dirname = manifest["dirname"].encode("latin-1") + b"\0"
    strings = b"".join(names)
    table_end = HEADER.size + len(dirname) + ENTRY.size * len(blobs) + len(strings)

    table, offsets = bytearray(), []
    name_at, offset = 0, align(table_end, SECTOR)
    for name, data in zip(names, blobs):
        offset = align(offset, manifest["alignment"])
        table += ENTRY.pack(name_at, offset, len(data), len(data))
        offsets.append(offset)
        name_at += len(name)
        offset += len(data)

    with open(out, "wb") as f:
        f.write(HEADER.pack(MAGIC, manifest["version"], len(blobs) ^ COUNT_KEY,
                            len(strings), len(dirname)))
        f.write(xor(dirname, DIR_KEY) + table + xor(strings, STR_KEY))
        for offset, data in zip(offsets, blobs):
            f.write(bytes(offset - f.tell()) + data)
        f.write(bytes(align(f.tell(), SECTOR) - f.tell()))

    removed = len(set(by_path) - set(present))
    print(f"packed {len(blobs)} files ({removed} old paths gone) -> {out}")


# ---------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description="Extract and pack PAK archives")
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("list").add_argument("pak")
    p = sub.add_parser("extract")
    p.add_argument("pak")
    p.add_argument("folder")
    p = sub.add_parser("pack")
    p.add_argument("folder")
    p.add_argument("pak")
    args = ap.parse_args()

    try:
        if args.command == "extract":
            extract(args.pak, args.folder)
        elif args.command == "pack":
            pack(args.folder, args.pak)
        else:
            with open(args.pak, "rb") as f:
                for name, offset, size in read_pak(f)[2]:
                    print(f"{offset:08X} {size:10d}  {name}")
    except (ValueError, OSError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
