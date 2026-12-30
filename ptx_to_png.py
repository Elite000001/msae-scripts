#!/usr/bin/env python3
"""
ptx_to_png.py

Python port of MotorStormAEPS2Recomp's texture_dumper.cpp (decodePtxToRawRgba),
for standalone *.ps2_ptx_main files sitting loose in a folder (not inside a .PAK).

Faithfully reproduces:
  - GS local-VRAM swizzle addressing for PSMCT32 / PSMCT16(S) / PSMT8 / PSMT4
    (block/column tables copied verbatim from ps2_gs_psmct32.h, ps2_gs_psmct16.h,
    ps2_gs_psmt8.h, ps2_gs_psmt4.h)
  - the PTX header / transfer-packet parsing from texture_dumper.cpp
  - CLUT (palette) resolution for T4/T8
  - the PS2->PNG alpha remap and FNV-1a texture hash / naming scheme from
    gs_tex_replace.h

Usage:
    python ptx_to_png.py <input_dir> <output_dir> [--ext .ps2_ptx_main] [--recursive]
                         [--no-hash-name] [--all]

By default it looks for files ending in ".ps2_ptx_main" (case-insensitive).
Use --all to attempt to decode every file in the folder regardless of extension,
or --ext to specify a different/extra extension.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# --------------------------------------------------------------------------
# GSPsm constants (gs_types.h)
# --------------------------------------------------------------------------
GS_PSM_CT32 = 0
GS_PSM_CT24 = 1
GS_PSM_CT16 = 2
GS_PSM_CT16S = 10
GS_PSM_T8 = 19
GS_PSM_T4 = 20

# --------------------------------------------------------------------------
# Swizzle block / column tables (verbatim from the C++ headers)
# --------------------------------------------------------------------------
blockTable32 = np.array([
    [0, 1, 4, 5, 16, 17, 20, 21],
    [2, 3, 6, 7, 18, 19, 22, 23],
    [8, 9, 12, 13, 24, 25, 28, 29],
    [10, 11, 14, 15, 26, 27, 30, 31],
], dtype=np.uint32)

columnTable32 = np.array([
    [0, 1, 4, 5, 8, 9, 12, 13],
    [2, 3, 6, 7, 10, 11, 14, 15],
    [16, 17, 20, 21, 24, 25, 28, 29],
    [18, 19, 22, 23, 26, 27, 30, 31],
    [32, 33, 36, 37, 40, 41, 44, 45],
    [34, 35, 38, 39, 42, 43, 46, 47],
    [48, 49, 52, 53, 56, 57, 60, 61],
    [50, 51, 54, 55, 58, 59, 62, 63],
], dtype=np.uint32)

blockTable16 = np.array([
    [0, 2, 8, 10],
    [1, 3, 9, 11],
    [4, 6, 12, 14],
    [5, 7, 13, 15],
    [16, 18, 24, 26],
    [17, 19, 25, 27],
    [20, 22, 28, 30],
    [21, 23, 29, 31],
], dtype=np.uint32)

blockTable16S = np.array([
    [0, 2, 16, 18],
    [1, 3, 17, 19],
    [8, 10, 24, 26],
    [9, 11, 25, 27],
    [4, 6, 20, 22],
    [5, 7, 21, 23],
    [12, 14, 28, 30],
    [13, 15, 29, 31],
], dtype=np.uint32)

columnTable16 = np.array([
    [0, 2, 8, 10, 16, 18, 24, 26, 1, 3, 9, 11, 17, 19, 25, 27],
    [4, 6, 12, 14, 20, 22, 28, 30, 5, 7, 13, 15, 21, 23, 29, 31],
], dtype=np.uint32)

blockTable8 = np.array([
    [0, 1, 4, 5, 16, 17, 20, 21],
    [2, 3, 6, 7, 18, 19, 22, 23],
    [8, 9, 12, 13, 24, 25, 28, 29],
    [10, 11, 14, 15, 26, 27, 30, 31],
], dtype=np.uint32)

columnTable8 = np.array([
    [0, 4, 16, 20, 32, 36, 48, 52, 2, 6, 18, 22, 34, 38, 50, 54],
    [8, 12, 24, 28, 40, 44, 56, 60, 10, 14, 26, 30, 42, 46, 58, 62],
    [33, 37, 49, 53, 1, 5, 17, 21, 35, 39, 51, 55, 3, 7, 19, 23],
    [41, 45, 57, 61, 9, 13, 25, 29, 43, 47, 59, 63, 11, 15, 27, 31],
    [96, 100, 112, 116, 64, 68, 80, 84, 98, 102, 114, 118, 66, 70, 82, 86],
    [104, 108, 120, 124, 72, 76, 88, 92, 106, 110, 122, 126, 74, 78, 90, 94],
    [65, 69, 81, 85, 97, 101, 113, 117, 67, 71, 83, 87, 99, 103, 115, 119],
    [73, 77, 89, 93, 105, 109, 121, 125, 75, 79, 91, 95, 107, 111, 123, 127],
    [128, 132, 144, 148, 160, 164, 176, 180, 130, 134, 146, 150, 162, 166, 178, 182],
    [136, 140, 152, 156, 168, 172, 184, 188, 138, 142, 154, 158, 170, 174, 186, 190],
    [161, 165, 177, 181, 129, 133, 145, 149, 163, 167, 179, 183, 131, 135, 147, 151],
    [169, 173, 185, 189, 137, 141, 153, 157, 171, 175, 187, 191, 139, 143, 155, 159],
    [224, 228, 240, 244, 192, 196, 208, 212, 226, 230, 242, 246, 194, 198, 210, 214],
    [232, 236, 248, 252, 200, 204, 216, 220, 234, 238, 250, 254, 202, 206, 218, 222],
    [193, 197, 209, 213, 225, 229, 241, 245, 195, 199, 211, 215, 227, 231, 243, 247],
    [201, 205, 217, 221, 233, 237, 249, 253, 203, 207, 219, 223, 235, 239, 251, 255],
], dtype=np.uint32)

blockTable4 = np.array([
    [0, 2, 8, 10],
    [1, 3, 9, 11],
    [4, 6, 12, 14],
    [5, 7, 13, 15],
    [16, 18, 24, 26],
    [17, 19, 25, 27],
    [20, 22, 28, 30],
    [21, 23, 29, 31],
], dtype=np.uint32)

columnTable4 = np.array([
    [0, 8, 32, 40, 64, 72, 96, 104, 2, 10, 34, 42, 66, 74, 98, 106, 4, 12, 36, 44, 68, 76, 100, 108, 6, 14, 38, 46, 70, 78, 102, 110],
    [16, 24, 48, 56, 80, 88, 112, 120, 18, 26, 50, 58, 82, 90, 114, 122, 20, 28, 52, 60, 84, 92, 116, 124, 22, 30, 54, 62, 86, 94, 118, 126],
    [65, 73, 97, 105, 1, 9, 33, 41, 67, 75, 99, 107, 3, 11, 35, 43, 69, 77, 101, 109, 5, 13, 37, 45, 71, 79, 103, 111, 7, 15, 39, 47],
    [81, 89, 113, 121, 17, 25, 49, 57, 83, 91, 115, 123, 19, 27, 51, 59, 85, 93, 117, 125, 21, 29, 53, 61, 87, 95, 119, 127, 23, 31, 55, 63],
    [192, 200, 224, 232, 128, 136, 160, 168, 194, 202, 226, 234, 130, 138, 162, 170, 196, 204, 228, 236, 132, 140, 164, 172, 198, 206, 230, 238, 134, 142, 166, 174],
    [208, 216, 240, 248, 144, 152, 176, 184, 210, 218, 242, 250, 146, 154, 178, 186, 212, 220, 244, 252, 148, 156, 180, 188, 214, 222, 246, 254, 150, 158, 182, 190],
    [129, 137, 161, 169, 193, 201, 225, 233, 131, 139, 163, 171, 195, 203, 227, 235, 133, 141, 165, 173, 197, 205, 229, 237, 135, 143, 167, 175, 199, 207, 231, 239],
    [145, 153, 177, 185, 209, 217, 241, 249, 147, 155, 179, 187, 211, 219, 243, 251, 149, 157, 181, 189, 213, 221, 245, 253, 151, 159, 183, 191, 215, 223, 247, 255],
    [256, 264, 288, 296, 320, 328, 352, 360, 258, 266, 290, 298, 322, 330, 354, 362, 260, 268, 292, 300, 324, 332, 356, 364, 262, 270, 294, 302, 326, 334, 358, 366],
    [272, 280, 304, 312, 336, 344, 368, 376, 274, 282, 306, 314, 338, 346, 370, 378, 276, 284, 308, 316, 340, 348, 372, 380, 278, 286, 310, 318, 342, 350, 374, 382],
    [321, 329, 353, 361, 257, 265, 289, 297, 323, 331, 355, 363, 259, 267, 291, 299, 325, 333, 357, 365, 261, 269, 293, 301, 327, 335, 359, 367, 263, 271, 295, 303],
    [337, 345, 369, 377, 273, 281, 305, 313, 339, 347, 371, 379, 275, 283, 307, 315, 341, 349, 373, 381, 277, 285, 309, 317, 343, 351, 375, 383, 279, 287, 311, 319],
    [448, 456, 480, 488, 384, 392, 416, 424, 450, 458, 482, 490, 386, 394, 418, 426, 452, 460, 484, 492, 388, 396, 420, 428, 454, 462, 486, 494, 390, 398, 422, 430],
    [464, 472, 496, 504, 400, 408, 432, 440, 466, 474, 498, 506, 402, 410, 434, 442, 468, 476, 500, 508, 404, 412, 436, 444, 470, 478, 502, 510, 406, 414, 438, 446],
    [385, 393, 417, 425, 449, 457, 481, 489, 387, 395, 419, 427, 451, 459, 483, 491, 389, 397, 421, 429, 453, 461, 485, 493, 391, 399, 423, 431, 455, 463, 487, 495],
    [401, 409, 433, 441, 465, 473, 497, 505, 403, 411, 435, 443, 467, 475, 499, 507, 405, 413, 437, 445, 469, 477, 501, 509, 407, 415, 439, 447, 471, 479, 503, 511],
], dtype=np.uint32)

# --------------------------------------------------------------------------
# Local VRAM sizing (ps2_gs_memory.h convention used by texture_dumper.cpp)
# --------------------------------------------------------------------------
LOCAL_VRAM_BYTES = 512 * 1024
MASK32 = LOCAL_VRAM_BYTES - 4
MASK16 = LOCAL_VRAM_BYTES - 2
MASK8 = LOCAL_VRAM_BYTES - 1


# --------------------------------------------------------------------------
# Vectorized swizzle address functions (x, y may be numpy arrays of any shape)
# --------------------------------------------------------------------------
def addr_ct32(bp, bw, x, y):
    eff_bw = bw if bw != 0 else 1
    page = (bp >> 5) + (y >> 5) * eff_bw + (x >> 6)
    block_id = (bp & 0x1F) + blockTable32[(y >> 3) & 3, (x >> 3) & 7]
    addr = (page << 13) + ((block_id >> 5) << 13) + (block_id & 0x1F) * 256 + columnTable32[y & 7, x & 7] * 4
    return addr & MASK32


def addr_ct16(bp, bw, x, y, c16s):
    eff_bw = bw if bw != 0 else 1
    table = blockTable16S if c16s else blockTable16
    page = (bp >> 5) + (y >> 6) * eff_bw + (x >> 6)
    block_id = (bp & 0x1F) + table[(y >> 3) & 7, (x >> 4) & 3]
    col_off = ((y >> 1) & 3) * 64
    addr = (page << 13) + ((block_id >> 5) << 13) + (block_id & 0x1F) * 256 + col_off + columnTable16[y & 1, x & 0xF] * 2
    return addr & MASK16


def addr_t8(bp, bw, x, y):
    pages_per_row = (bw >> 1) if (bw >> 1) != 0 else 1
    page = (bp >> 5) + (y >> 6) * pages_per_row + (x >> 7)
    block_id = (bp & 0x1F) + blockTable8[(y >> 4) & 3, (x >> 4) & 7]
    addr = (page << 13) + ((block_id >> 5) << 13) + (block_id & 0x1F) * 256 + columnTable8[y & 0xF, x & 0xF]
    return addr & MASK8


def nibble_addr_t4(bp, bw, x, y):
    pages_per_row = (bw >> 1) if (bw >> 1) != 0 else 1
    page = (bp >> 5) + (y >> 7) * pages_per_row + (x >> 7)
    block_id = (bp & 0x1F) + blockTable4[(y >> 4) & 7, (x >> 5) & 3]
    addr = (page << 14) + ((block_id >> 5) << 14) + (block_id & 0x1F) * 512 + columnTable4[y & 0xF, x & 0x1F]
    return addr  # no mask here, matches C++ (masking applied by caller for T4)


def rgba5551_to_8888(raw):
    raw = raw.astype(np.uint32)
    r = (raw & 0x1F) << 3
    g = ((raw >> 5) & 0x1F) << 3
    b = ((raw >> 10) & 0x1F) << 3
    a = np.where((raw & 0x8000) != 0, 0x80, 0x00).astype(np.uint32)
    return r | (g << 8) | (b << 16) | (a << 24)


# --------------------------------------------------------------------------
# gs_tex_replace.h
# --------------------------------------------------------------------------
def hash_ps2_rgba_pixels(w: int, h: int, rgba_u32: np.ndarray) -> int:
    h64 = 0xcbf29ce484222325
    mask = (1 << 64) - 1

    def mix(hv, b):
        hv ^= b
        hv = (hv * 0x100000001b3) & mask
        return hv

    for i in range(4):
        h64 = mix(h64, (w >> (i * 8)) & 0xFF)
    for i in range(4):
        h64 = mix(h64, (h >> (i * 8)) & 0xFF)

    if rgba_u32 is None or w == 0 or h == 0:
        return h64

    byte_view = rgba_u32.astype("<u4").tobytes()
    for b in byte_view:
        h64 = mix(h64, b)
    return h64


def ps2_alpha_to_png_alpha(a: np.ndarray) -> np.ndarray:
    a = a.astype(np.uint32)
    return np.where(a >= 128, 255, ((a * 255 + 64) // 128)).astype(np.uint8)


def format_tex_hash_hex(h: int) -> str:
    return f"{h & 0xFFFFFFFFFFFFFFFF:016x}"


def sanitize_stem(name: str) -> str:
    base = name.replace("\\", "/").split("/")[-1]
    dot = base.find(".")
    if dot != -1:
        base = base[:dot]
    out = []
    for ch in base:
        if len(out) >= 48:
            break
        if ch.isalnum() or ch in ("_", "-"):
            out.append(ch)
        else:
            out.append("_")
    s = "".join(out)
    return s if s else "tex"


# --------------------------------------------------------------------------
# Little-endian readers
# --------------------------------------------------------------------------
def u16(d: bytes, off: int) -> int:
    return struct.unpack_from("<H", d, off)[0]


def u32(d: bytes, off: int) -> int:
    return struct.unpack_from("<I", d, off)[0]


def u64(d: bytes, off: int) -> int:
    return struct.unpack_from("<Q", d, off)[0]


class PtxDecodeError(Exception):
    pass


def decode_ptx_to_rgba(d: bytes):
    """Port of decodePtxToRawRgba. Returns (w, h, rgba_u32_array) or raises PtxDecodeError."""
    if len(d) < 0x80:
        raise PtxDecodeError("file too small")

    hdr = u32(d, 0x14)
    w = u16(d, 0x18)
    h = u16(d, 0x1A)
    psm = d[0x26]
    if w == 0 or h == 0 or w > 2048 or h > 2048:
        raise PtxDecodeError(f"bad dimensions {w}x{h}")
    if hdr + 0x50 > len(d):
        raise PtxDecodeError("header out of range")

    tbw = d[hdr + 0x36]
    tbp_off = u16(d, hdr + 0x46)
    clut_page_off = d[hdr + 0x2D]
    clut_block_off = d[hdr + 0x2E]
    pkt_base = u32(d, hdr + 0x14)
    end_off = u16(d, hdr + 0x42)
    clut_off = u16(d, hdr + 0x44)

    if pkt_base + end_off > len(d) or end_off < 128 or (end_off % 128) != 0:
        raise PtxDecodeError("bad packet table bounds")

    local_vram = np.zeros(LOCAL_VRAM_BYTES, dtype=np.uint8)
    local_vram_u16 = local_vram.view(np.uint16)
    local_vram_u32 = local_vram.view(np.uint32)

    num_pkts = end_off // 128
    pixel_data_base = pkt_base + end_off
    data_off = pixel_data_base
    has_clut_packet = False

    for m in range(num_pkts):
        p = pkt_base + m * 128
        bitblt = u64(d, p + 32)
        trxpos = u64(d, p + 48)
        trxreg = u64(d, p + 64)
        dmaref = u64(d, p + 112)

        dbw = (bitblt >> 48) & 0x3F
        dpsm = (bitblt >> 56) & 0x3F
        dsax = (trxpos >> 32) & 0x7FF
        dsay = (trxpos >> 48) & 0x7FF
        rrw = trxreg & 0xFFF
        rrh = (trxreg >> 32) & 0xFFF
        qwc = dmaref & 0xFFFF
        ref_addr = (dmaref >> 32) & 0xFFFFFFFF

        if clut_off != end_off and m * 128 == clut_off:
            dbp = clut_page_off << 5
            has_clut_packet = True
        else:
            dbp = d[hdr + 0x2F + m] << 5

        src_bytes = qwc * 16
        pkt_src_off = (pixel_data_base + ref_addr) if ref_addr != 0 else data_off
        if pkt_src_off + src_bytes > len(d):
            raise PtxDecodeError("packet source out of range")

        src = d[pkt_src_off:pkt_src_off + src_bytes]
        data_off += src_bytes

        if rrw == 0 or rrh == 0:
            continue

        if dpsm == GS_PSM_CT32 or dpsm == GS_PSM_CT24:
            n_pix = min(rrw * rrh, src_bytes // 4)
            if n_pix > 0:
                idx = np.arange(n_pix, dtype=np.uint32)
                yy = idx // rrw
                xx = idx % rrw
                vals = np.frombuffer(src, dtype="<u4", count=n_pix)
                addr = addr_ct32(dbp, dbw, dsax + xx, dsay + yy)
                local_vram_u32[addr >> 2] = vals

        elif dpsm == GS_PSM_CT16 or dpsm == GS_PSM_CT16S:
            c16s = (dpsm == GS_PSM_CT16S)
            n_pix = min(rrw * rrh, src_bytes // 2)
            if n_pix > 0:
                idx = np.arange(n_pix, dtype=np.uint32)
                yy = idx // rrw
                xx = idx % rrw
                vals = np.frombuffer(src, dtype="<u2", count=n_pix)
                addr = addr_ct16(dbp, dbw, dsax + xx, dsay + yy, c16s)
                local_vram_u16[addr >> 1] = vals

        elif dpsm == GS_PSM_T8:
            n_pix = min(rrw * rrh, src_bytes)
            if n_pix > 0:
                idx = np.arange(n_pix, dtype=np.uint32)
                yy = idx // rrw
                xx = idx % rrw
                vals = np.frombuffer(src, dtype=np.uint8, count=n_pix)
                addr = addr_t8(dbp, dbw, dsax + xx, dsay + yy)
                local_vram[addr] = vals

        elif dpsm == GS_PSM_T4:
            n_pix = min(rrw * rrh, src_bytes * 2)
            if n_pix > 0:
                idx = np.arange(n_pix, dtype=np.uint32)
                yy = idx // rrw
                xx = idx % rrw
                s_off = idx >> 1
                src_u8 = np.frombuffer(src, dtype=np.uint8)
                shift_src = (idx & 1) * 4
                nib = (src_u8[s_off] >> shift_src) & 0x0F

                n_addr = nibble_addr_t4(dbp, dbw, dsax + xx, dsay + yy)
                b_addr = (n_addr >> 1) & MASK8
                shift = (n_addr & 1) * 4

                for sh in (0, 4):
                    m_sel = shift == sh
                    if not np.any(m_sel):
                        continue
                    ba = b_addr[m_sel]
                    nb = nib[m_sel]
                    if sh == 0:
                        local_vram[ba] = (local_vram[ba] & 0xF0) | nb
                    else:
                        local_vram[ba] = (local_vram[ba] & 0x0F) | (nb << 4)
        # unknown dpsm: ignore, matching the C++ (which simply does nothing)

    # --- Build final image ---
    yy, xx = np.meshgrid(np.arange(h, dtype=np.uint32), np.arange(w, dtype=np.uint32), indexing="ij")

    if psm == GS_PSM_T8 or psm == GS_PSM_T4:
        if not has_clut_packet:
            raise PtxDecodeError("indexed texture with no CLUT packet")

        four_bit = (psm == GS_PSM_T4)
        count = 16 if four_bit else 256
        cbp = clut_block_off + (clut_page_off << 5)
        decoded = np.zeros(256, dtype=np.uint32)

        for i in range(count):
            if four_bit:
                cx, cy = i & 7, i >> 3
            else:
                si = i
                if (i & 0x18) == 0x08:
                    si = i + 8
                elif (i & 0x18) == 0x10:
                    si = i - 8
                cx, cy = si & 0x0F, si >> 4
            c_addr = int(addr_ct32(cbp, 1, np.uint32(cx), np.uint32(cy)))
            decoded[i] = u32(local_vram.tobytes(), c_addr)

        if psm == GS_PSM_T8:
            idx_addr = addr_t8(tbp_off, tbw, xx, yy)
            idx = local_vram[idx_addr]
        else:
            n_addr = nibble_addr_t4(tbp_off, tbw, xx, yy)
            packed = local_vram[(n_addr >> 1) & MASK8]
            idx = (packed >> ((n_addr & 1) * 4)) & 0x0F

        out_rgba = decoded[idx.astype(np.uint32)]

    elif psm == GS_PSM_CT32 or psm == GS_PSM_CT24:
        addr = addr_ct32(tbp_off, tbw, xx, yy)
        px = local_vram_u32[addr >> 2].copy()
        if psm == GS_PSM_CT24:
            px = (px & 0x00FFFFFF) | 0x80000000
        out_rgba = px

    elif psm == GS_PSM_CT16 or psm == GS_PSM_CT16S:
        c16s = (psm == GS_PSM_CT16S)
        addr = addr_ct16(tbp_off, tbw, xx, yy, c16s)
        raw16 = local_vram_u16[addr >> 1]
        out_rgba = rgba5551_to_8888(raw16)

    else:
        raise PtxDecodeError(f"unsupported psm {psm}")

    return w, h, out_rgba.astype(np.uint32)


def rgba_u32_to_png_array(w: int, h: int, rgba_u32: np.ndarray) -> np.ndarray:
    """Matches the dumper's final memcpy + ps2AlphaToPngAlpha remap."""
    flat = rgba_u32.reshape(h, w)
    r = (flat & 0xFF).astype(np.uint8)
    g = ((flat >> 8) & 0xFF).astype(np.uint8)
    b = ((flat >> 16) & 0xFF).astype(np.uint8)
    a_raw = ((flat >> 24) & 0xFF).astype(np.uint8)
    a = ps2_alpha_to_png_alpha(a_raw)
    return np.dstack([r, g, b, a])


def convert_file(path: Path, out_dir: Path, hash_name: bool, dest_subdir: Path | None = None) -> tuple[bool, str]:
    try:
        data = path.read_bytes()
        w, h, rgba_u32 = decode_ptx_to_rgba(data)
    except PtxDecodeError as e:
        return False, f"skip ({e})"
    except Exception as e:  # noqa: BLE001
        return False, f"skip (error: {e})"

    try:
        img_arr = rgba_u32_to_png_array(w, h, rgba_u32)
    except Exception as e:  # noqa: BLE001
        return False, f"skip (image build error: {e})"

    stem = sanitize_stem(path.name)
    if hash_name:
        tex_hash = hash_ps2_rgba_pixels(w, h, rgba_u32)
        out_name = f"{format_tex_hash_hex(tex_hash)}_{stem}.png"
    else:
        out_name = f"{stem}.png"

    target_dir = out_dir / dest_subdir if dest_subdir else out_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / out_name
    Image.fromarray(img_arr, mode="RGBA").save(out_path)
    rel = (dest_subdir / out_name) if dest_subdir else Path(out_name)
    return True, f"{w}x{h} -> {rel.as_posix()}"


def find_input_files(in_dir: Path, ext: str, recursive: bool, all_files: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    files = [p for p in in_dir.glob(pattern) if p.is_file()]
    if all_files:
        return sorted(files)
    ext_lower = ext.lower()
    return sorted(p for p in files if p.name.lower().endswith(ext_lower))


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert PS2 .ps2_ptx_main texture files to PNG.")
    ap.add_argument("input_dir", type=Path, help="Folder containing .ps2_ptx_main files")
    ap.add_argument("output_dir", type=Path, help="Folder to write PNGs into")
    ap.add_argument("--ext", default=".ps2_ptx_main", help="File extension/suffix to match (default: .ps2_ptx_main)")
    ap.add_argument("--recursive", action="store_true", help="Search subfolders too")
    ap.add_argument("--all", action="store_true", help="Try to decode every file in the folder, ignoring extension")
    ap.add_argument("--no-hash-name", action="store_true", help="Name output files <stem>.png instead of <hash>_<stem>.png")
    ap.add_argument("--flat", action="store_true", help="With --recursive, dump all PNGs directly into output_dir instead of mirroring the input folder structure")
    args = ap.parse_args()

    if not args.input_dir.is_dir():
        print(f"ERROR: input dir does not exist: {args.input_dir}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    files = find_input_files(args.input_dir, args.ext, args.recursive, args.all)
    if not files:
        print(f"No matching files found in {args.input_dir} (ext={args.ext!r}, recursive={args.recursive})")
        return 1

    print(f"Found {len(files)} file(s) to process.")
    ok = 0
    fail = 0
    for i, f in enumerate(files, 1):
        if args.recursive and not args.flat:
            dest_subdir = f.parent.relative_to(args.input_dir)
            if dest_subdir == Path("."):
                dest_subdir = None
        else:
            dest_subdir = None
        success, msg = convert_file(f, args.output_dir, hash_name=not args.no_hash_name, dest_subdir=dest_subdir)
        status = "OK " if success else "FAIL"
        rel_in = f.relative_to(args.input_dir)
        print(f"[{i}/{len(files)}] {status} {rel_in}: {msg}")
        if success:
            ok += 1
        else:
            fail += 1

    print(f"Done. dumped={ok} skipped={fail} total={len(files)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
