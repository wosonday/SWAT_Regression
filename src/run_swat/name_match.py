"""
name_match.py
=============
Khớp tên và dò đường dẫn cho pipeline LOO.

Hai nhóm hàm:
  1) station_code / same_station  — khớp file theo mã trạm 'Q_XX' (dùng khi cần ghép obs).
  2) discover_basins / find_txtinout — dò thư mục TxtInOut của từng lưu vực trong _per.

Cấu trúc _per điển hình:  <PER_DIR>/<vùng>/<basin>/Scenarios/Default/TxtInOut
(một số lưu vực có thể là  <basin>/Default/TxtInOut  — vẫn nhận được).
"""

import re
from pathlib import Path

_STATION_RE = re.compile(r"Q[ _-]*([A-Za-z]{2,})", re.IGNORECASE)


# ─────────────────────────── khớp theo mã trạm ───────────────────────────
def station_code(name):
    """'Q_HT_0006.csv' -> 'HT'."""
    stem = Path(str(name)).stem
    m = _STATION_RE.search(stem)
    return m.group(1).upper() if m else None


def same_station(name_a, name_b):
    a, b = station_code(name_a), station_code(name_b)
    return a is not None and a == b


# ─────────────────────── dò TxtInOut theo lưu vực ────────────────────────
def discover_basins(per_dir, marker="file.cio"):
    """
    Dò mọi thư mục TxtInOut trong per_dir, trả về dict {basin_name: Path(TxtInOut)}.

    - basin_name lấy từ thư mục cấp 2 dưới per_dir:  <vùng>/<basin>/.../TxtInOut.
    - marker: chỉ nhận TxtInOut "thật" (có chứa file này, mặc định 'file.cio').
              Đặt marker=None để nhận mọi thư mục tên TxtInOut.
    - Nếu một lưu vực có nhiều TxtInOut, ưu tiên bản nằm trong '...\\Default\\...'.
    """
    per_dir = Path(per_dir)
    found = {}
    if not per_dir.exists():
        return found
    for tio in per_dir.rglob("TxtInOut"):
        if not tio.is_dir():
            continue
        if marker and not (tio / marker).exists():
            continue
        rel = tio.relative_to(per_dir).parts
        basin = rel[1] if len(rel) >= 2 else rel[0]
        prefer_new = "Default" in tio.parts
        if basin not in found or (prefer_new and "Default" not in found[basin].parts):
            found[basin] = tio
    return dict(sorted(found.items()))


def find_txtinout(basin, per_dir, marker="file.cio"):
    """Trả về Path(TxtInOut) của một lưu vực cụ thể trong per_dir, hoặc None."""
    return discover_basins(per_dir, marker=marker).get(basin)
