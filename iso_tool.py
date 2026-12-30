#!/usr/bin/env python3
"""
Build an ISO 9660 image from a folder, for PSP and PS2 game files.

  python iso_tool.py game_folder NEW.iso
  python iso_tool.py game_folder NEW.iso --boot ORIGINAL.iso

With --boot the original disc's ISO 9660 and UDF tables are kept and file
contents come from the folder, which must hold the same set of files. A file
that no longer fits moves to the end. Without --boot a plain ISO 9660 image
is generated (no UDF).
"""
import argparse
import binascii
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

SECTOR = 2048
FIRST_FILES = ["SYSTEM.CNF", "UMD_DATA.BIN"]  # placed first on the disc


class Node:
    def __init__(self, path, name, parent=None):
        self.path, self.name = path, name
        self.parent = parent or self
        self.is_dir = path.is_dir()
        self.children = []
        self.lba = 0
        self.size = 0 if self.is_dir else path.stat().st_size


def both16(n):
    return struct.pack("<H", n) + struct.pack(">H", n)


def both32(n):
    return struct.pack("<I", n) + struct.pack(">I", n)


def sectors(size):
    return (size + SECTOR - 1) // SECTOR


def records(f, lba, size, path="", seen=None):
    """Yield (PATH, record position, sector, size) for each ISO 9660 file."""
    seen = set() if seen is None else seen
    if lba in seen:
        return
    seen.add(lba)
    f.seek(lba * SECTOR)
    data = f.read(size)
    pos = 0
    while pos < len(data):
        length = data[pos]
        if not length:  # padding up to the next sector
            pos = (pos // SECTOR + 1) * SECTOR
            continue
        rec = data[pos:pos + length]
        at, pos = lba * SECTOR + pos, pos + length
        raw = rec[33:33 + rec[32]]
        if raw in (b"\0", b"\1"):
            continue
        name = raw.decode("latin-1").split(";")[0].rstrip(".")
        child = struct.unpack_from("<I", rec, 2)[0]
        child_size = struct.unpack_from("<I", rec, 10)[0]
        if rec[25] & 2:
            yield from records(f, child, child_size, f"{path}{name}/", seen)
        elif rec[25] & 0x80:
            raise ValueError("multi-extent ISO files are not supported")
        else:
            yield (path + name).upper(), at, child, child_size


def read_sector(f, n):
    f.seek(n * SECTOR)
    return bytearray(f.read(SECTOR))


def is_tag(block, ident):
    return (len(block) == SECTOR
            and struct.unpack_from("<H", block)[0] == ident
            and block[4] == (sum(block[:4]) + sum(block[5:16])) % 256)


def seal(f, sector, block, crc_length=None):
    """Refresh a UDF descriptor's CRC and checksum, then write it."""
    if crc_length is None:
        crc_length = struct.unpack_from("<H", block, 10)[0]
    crc = binascii.crc_hqx(bytes(block[16:16 + crc_length]), 0)
    struct.pack_into("<HH", block, 8, crc, crc_length)
    block[4] = (sum(block[:4]) + sum(block[5:16])) % 256
    f.seek(sector * SECTOR)
    f.write(block)


def udf_partitions(f):
    """Return [(descriptor sector, start)] or [] if the disc has no UDF."""
    anchor = read_sector(f, 256)
    if not is_tag(anchor, 2):
        return []
    found = []
    for at in (16, 24):  # main and reserve descriptor sequences
        length, first = struct.unpack_from("<II", anchor, at)
        for n in range(first, first + length // SECTOR):
            block = read_sector(f, n)
            if is_tag(block, 5):
                found.append((n, struct.unpack_from("<I", block, 188)[0]))
    return found


def udf_entries(f, start, data_sectors):
    """Map first data sector -> file entry sector."""
    entries, n = {}, start
    end = f.seek(0, 2) // SECTOR
    while n < end:
        if n in data_sectors:
            n = data_sectors[n]  # skip over file contents
            continue
        block = read_sector(f, n)
        for ident, base in ((261, 176), (266, 216)):
            if (is_tag(block, ident) and block[27] == 5
                    and struct.unpack_from("<I", block, 12)[0] == n - start):
                ea, ads = struct.unpack_from("<II", block, base - 8)
                if ads:
                    first = struct.unpack_from("<I", block, base + ea + 4)[0]
                    entries[start + first] = n
        n += 1
    return entries


def udf_update(f, sector, start, lba, size):
    block = read_sector(f, sector)
    base = 176 if struct.unpack_from("<H", block)[0] == 261 else 216
    ea = struct.unpack_from("<I", block, base - 8)[0]
    kind = block[34] & 7
    if kind > 1:
        raise ValueError("unsupported UDF allocation type")
    ads, left, position = bytearray(), size, lba - start
    while left:
        piece = min(left, 0x3FFFF800)
        ads += struct.pack("<II", piece, position)
        if kind == 1:  # long_ad: partition number and unused bytes
            ads += block[base + ea + 8:base + ea + 16]
        position += sectors(piece)
        left -= piece
    at = base + ea
    if at + len(ads) > SECTOR:
        raise ValueError("UDF file entry is full")
    block[at:] = ads.ljust(SECTOR - at, b"\0")
    struct.pack_into("<Q", block, 56, size)
    if base == 216:
        struct.pack_into("<Q", block, 64, size)
    struct.pack_into("<Q", block, base - 112 if base == 176 else 72,
                     sectors(size))
    struct.pack_into("<I", block, base - 4, len(ads))
    seal(f, sector, block, at + len(ads) - 16)


def same(f, lba, size, path):
    if path.stat().st_size != size:
        return False
    f.seek(lba * SECTOR)
    with open(path, "rb") as src:
        while chunk := src.read(1 << 20):
            if f.read(len(chunk)) != chunk:
                return False
    return True


def rebuild(folder, out, original):
    """Build from the folder on the original disc's ISO 9660 / UDF tables."""
    files = {p.relative_to(folder).as_posix().upper(): p
             for p in folder.rglob("*") if p.is_file()}
    with open(original, "rb") as f:
        pvd = read_sector(f, 16)
        if pvd[:6] != b"\1CD001":
            raise ValueError("--boot file is not a plain .iso image")
        root = [struct.unpack_from("<I", pvd, at)[0] for at in (158, 166)]
        entries = list(records(f, *root))
    names = {e[0] for e in entries}
    for label, diff in (("missing from folder", names - set(files)),
                        ("not on the original disc", set(files) - names)):
        if diff:
            raise ValueError(f"{label}: {', '.join(sorted(diff)[:10])}")

    with tempfile.TemporaryDirectory(dir=out.resolve().parent) as tmp:
        work = Path(tmp) / "work.iso"
        shutil.copyfile(original, work)
        with open(work, "r+b") as f:
            length = f.seek(0, 2)
            end = old_end = sectors(length)
            volume = struct.unpack_from("<I", pvd, 80)[0]
            changed = [e for e in entries
                       if not same(f, e[2], e[3], files[e[0]])]
            partitions = udf_partitions(f)
            udf = {}
            if partitions and changed:
                data = {e[2]: e[2] + sectors(e[3]) for e in entries if e[3]}
                udf = udf_entries(f, partitions[0][1], data)
            starts = sorted({e[2] for e in entries})
            for name, at, lba, size in changed:
                source = files[name]
                new_size = source.stat().st_size
                if new_size >= 2**32:
                    raise ValueError(f"{name}: file is 4 GB or larger")
                if partitions and lba not in udf:
                    raise ValueError(f"{name}: no matching UDF file entry")
                if sum(e[2] == lba for e in entries) > 1:
                    raise ValueError(f"{name}: shares sectors with another file")
                entry, target = udf.get(lba), lba
                room = next((n for n in starts if n > lba), lba + sectors(size))
                if sectors(new_size) > max(sectors(size), room - lba):
                    if length - volume * SECTOR > 1 << 20:
                        raise ValueError("cannot grow a dual-layer disc")
                    target, end = end, end + sectors(new_size)
                    print(f"moved to end: {name}")
                else:
                    print(f"replaced: {name}")
                f.seek(target * SECTOR)
                with open(source, "rb") as src:
                    shutil.copyfileobj(src, f, 1 << 20)
                f.write(bytes(-new_size % SECTOR))
                for offset, value in ((2, target), (10, new_size)):
                    f.seek(at + offset)
                    f.write(struct.pack("<I", value) + struct.pack(">I", value))
                if partitions:
                    udf_update(f, entry, partitions[0][1], target, new_size)

            if end > old_end:
                # UDF wants an anchor in the last sector
                total = end + 1 if partitions else end
                f.seek(16 * SECTOR + 80)
                f.write(struct.pack("<I", total) + struct.pack(">I", total))
                for sector, start in partitions:
                    block = read_sector(f, sector)
                    struct.pack_into("<I", block, 192, end - start)
                    seal(f, sector, block)
                if partitions:
                    anchor = read_sector(f, 256)
                    struct.pack_into("<I", anchor, 12, end)
                    seal(f, end, anchor)
        work.replace(out)
    print(f"{len(changed)} files changed, UDF "
          f"{'kept' if partitions else 'not present'} -> {out}")


def scan(node, version):
    seen = set()
    for path in node.path.iterdir():
        name = path.name
        if not name.isascii() or len(name) > 30 or ";" in name:
            raise ValueError(f"unsupported name (ASCII, max 30 chars): {path}")
        if name.upper() in seen:
            raise ValueError(f"two names differ only by case: {path}")
        seen.add(name.upper())
        if not path.is_dir():
            if path.stat().st_size >= 2**32:
                raise ValueError(f"file is 4 GB or larger: {path}")
            name += version
        child = Node(path, name.encode("ascii"), node)
        node.children.append(child)
        if child.is_dir:
            scan(child, version)
    node.children.sort(key=lambda c: c.name.split(b";")[0])


def record(node, name, stamp):
    pad = b"\0" if len(name) % 2 == 0 else b""
    body = (both32(node.lba) + both32(node.size) + stamp
            + bytes([2 if node.is_dir else 0, 0, 0]) + both16(1)
            + bytes([len(name)]) + name + pad)
    return bytes([len(body) + 2, 0]) + body


def directory(node, stamp):
    """Directory contents. A record never crosses a sector boundary."""
    out = bytearray()
    entries = [(node, b"\0"), (node.parent, b"\1")]
    entries += [(c, c.name) for c in node.children]
    for child, name in entries:
        rec = record(child, name, stamp)
        room = SECTOR - len(out) % SECTOR
        if len(rec) > room:
            out += bytes(room)
        out += rec
    out += bytes(sectors(len(out)) * SECTOR - len(out))
    return bytes(out)


def path_table(dirs, order):
    number = {d: i for i, d in enumerate(dirs, 1)}
    out = bytearray()
    for d in dirs:
        name = d.name or b"\0"
        out += struct.pack(order + "BBIH", len(name), 0, d.lba, number[d.parent])
        out += name + bytes(len(name) % 2)
    return bytes(out)


def build(folder, out, boot=None):
    folder, out = Path(folder), Path(out)
    if not folder.is_dir():
        raise ValueError("folder not found")
    if folder.resolve() in out.resolve().parents:
        raise ValueError("write the ISO outside the source folder")
    if boot:
        if out.exists() and out.samefile(boot):
            raise ValueError("output must not overwrite the original ISO")
        return rebuild(folder, out, boot)

    top = {p.name.upper() for p in folder.iterdir()}
    psp = "PSP_GAME" in top
    if not psp and "SYSTEM.CNF" not in top:
        raise ValueError("no SYSTEM.CNF or PSP_GAME directly inside the folder")
    ps2 = "SYSTEM.CNF" in top
    system_id = "PSP GAME" if psp else "PLAYSTATION" if ps2 else ""
    volume_id = folder.resolve().name.upper()
    system_area = bytes(16 * SECTOR)
    root = Node(folder, b"")
    scan(root, ";1" if ps2 else "")

    dirs = [root]  # breadth first, the order path tables require
    for d in dirs:
        dirs += [c for c in d.children if c.is_dir]
    files = [c for d in dirs for c in d.children if not c.is_dir]

    def priority(node):
        name = node.path.name.upper()
        top_level = node.parent is root and name in FIRST_FILES
        return FIRST_FILES.index(name) if top_level else len(FIRST_FILES)
    files.sort(key=priority)

    stamp_time = time.gmtime()
    stamp = bytes([stamp_time.tm_year - 1900, *stamp_time[1:6], 0])

    # layout: system area, descriptors, path tables, directories, files
    for d in dirs:
        d.size = len(directory(d, stamp))  # size does not depend on LBAs
    table_size = len(path_table(dirs, "<"))
    l_table = 18
    m_table = l_table + sectors(table_size)
    lba = m_table + sectors(table_size)
    for node in dirs + files:
        node.lba = lba
        lba += sectors(node.size)
    total = lba

    pvd = bytearray(SECTOR)

    def put(at, data):
        pvd[at:at + len(data)] = data

    def text(at, value, length):
        put(at, value.encode("ascii", "replace")[:length].ljust(length))

    put(0, b"\1CD001\1")
    text(8, system_id, 32)
    text(40, volume_id, 32)
    text(190, "", 623)  # set, publisher and other identifiers
    put(80, both32(total))
    put(120, both16(1))
    put(124, both16(1))
    put(128, both16(SECTOR))
    put(132, both32(table_size))
    put(140, struct.pack("<I", l_table))
    put(148, struct.pack(">I", m_table))
    put(156, record(root, b"\0", stamp))
    now = time.strftime("%Y%m%d%H%M%S00", stamp_time).encode() + b"\0"
    unset = b"0" * 16 + b"\0"
    put(813, now + now + unset + unset)
    put(881, b"\1")

    with open(out, "wb") as f:
        def write_at(sector, data):
            f.seek(sector * SECTOR)
            f.write(data)

        write_at(0, system_area)
        write_at(16, pvd)
        write_at(17, b"\xffCD001\1")
        write_at(l_table, path_table(dirs, "<"))
        write_at(m_table, path_table(dirs, ">"))
        for d in dirs:
            write_at(d.lba, directory(d, stamp))
        for node in files:
            f.seek(node.lba * SECTOR)
            with open(node.path, "rb") as src:
                shutil.copyfileobj(src, f, 1024 * 1024)
        f.truncate(total * SECTOR)

    print(f"{len(files)} files, {total * SECTOR / 1e6:.1f} MB -> {out}")


def main():
    ap = argparse.ArgumentParser(description="Folder to ISO (PSP / PS2)")
    ap.add_argument("folder")
    ap.add_argument("iso")
    ap.add_argument("--boot", metavar="ORIGINAL.iso")
    args = ap.parse_args()
    try:
        build(args.folder, args.iso, args.boot)
    except (ValueError, OSError) as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
