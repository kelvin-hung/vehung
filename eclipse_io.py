"""
eclipse_io.py
-------------
Lightweight Eclipse deck/GRDECL reader for Streamlit uploads.

Design goals:
- Works with *uploaded* files (no filesystem paths required).
- Handles INCLUDE blocks where the include filename is on the next line.
- Robust to non-numeric tokens in SPECGRID (e.g., "F") by ignoring them.
- Supports Eclipse repeat notation: "10*0.25".

Outputs:
- phi2d, k2d, meta dict

Notes:
- This is NOT a full Eclipse parser. It extracts PORO and PERMX (or user-chosen key)
  and basic dimensions (nx,ny,nz) from GRDECL/DATA (+ includes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import re
import numpy as np


# -----------------------------
# Utilities
# -----------------------------
def strip_comments(line: str) -> str:
    # Eclipse uses '--' for comments. Some decks use '#'.
    line = line.split('--', 1)[0]
    line = line.split('#', 1)[0]
    return line.strip()


_num_re = re.compile(r'^[+-]?(\d+(\.\d*)?|\.\d+)([eEdD][+-]?\d+)?$')
_rep_re = re.compile(r'^(\d+)\*(.+)$')


def _is_number_token(tok: str) -> bool:
    return bool(_num_re.match(tok))


def _parse_float_token(tok: str) -> Optional[float]:
    """
    Convert token to float if possible.
    Accepts Fortran D exponent (e.g., 1.0D-3).
    Returns None if not numeric.
    """
    tok = tok.strip()
    if not tok:
        return None
    # Handle Fortran "D" exponent
    tok2 = tok.replace('D', 'E').replace('d', 'e')
    if not _is_number_token(tok2):
        return None
    try:
        return float(tok2)
    except Exception:
        return None


def parse_repeat_token(tok: str) -> List[float]:
    """
    Eclipse repeat notation: "10*0.25" or "10*1.0E-3"
    If tok isn't numeric, return [] (ignore).
    """
    tok = tok.strip()
    if not tok:
        return []
    m = _rep_re.match(tok)
    if m:
        n = int(m.group(1))
        v = _parse_float_token(m.group(2))
        return [] if v is None else [v] * n
    v = _parse_float_token(tok)
    return [] if v is None else [v]


def parse_numeric_block(lines: List[str], start_idx: int) -> Tuple[np.ndarray, int]:
    """
    Parse numbers from lines starting at start_idx until encountering a '/'.
    Ignores non-numeric tokens (e.g., 'F').

    Returns (values, end_idx_inclusive)
    """
    vals: List[float] = []
    i = start_idx
    while i < len(lines):
        s = strip_comments(lines[i])
        if not s:
            i += 1
            continue

        if '/' in s:
            head = s.split('/', 1)[0].strip()
            if head:
                for tok in head.replace(',', ' ').split():
                    vals.extend(parse_repeat_token(tok))
            return np.asarray(vals, dtype=np.float32), i

        for tok in s.replace(',', ' ').split():
            vals.extend(parse_repeat_token(tok))
        i += 1

    raise RuntimeError("Numeric block did not terminate with '/'.")


def _read_include_path_from_line(line: str) -> Optional[str]:
    # Example:
    #   'PERM_SPE10MODEL1.INC' /
    # or:
    #   PERM_SPE10MODEL1.INC /
    s = strip_comments(line)
    if not s:
        return None
    m = re.search(r"'([^']+)'", s)
    if m:
        return m.group(1).strip()
    # take first token (until '/')
    head = s.split('/', 1)[0].strip()
    toks = head.split()
    if not toks:
        return None
    return toks[0].strip()


def flatten_deck_with_includes(
    entry_name: str,
    files: Dict[str, bytes],
    max_depth: int = 30
) -> List[str]:
    """
    Flatten an Eclipse DATA/GRDECL file with INCLUDE expansion.

    Parameters
    ----------
    entry_name : str
        Key in `files` for the main deck (e.g., "SPE10_MODEL1.DATA").
    files : Dict[str, bytes]
        Mapping from uploaded filename -> raw bytes.
    max_depth : int
        Safety for nested INCLUDE.

    Returns
    -------
    List[str] : flattened lines
    """
    visited = set()

    def _get_text(name: str) -> str:
        if name not in files:
            raise FileNotFoundError(
                f"Missing include file '{name}'. Upload it in Streamlit."
            )
        return files[name].decode('utf-8', errors='ignore')

    def _flatten(name: str, depth: int) -> List[str]:
        if depth > max_depth:
            raise RuntimeError("Too deep INCLUDE nesting (possible loop).")

        key = name.lower()
        if key in visited:
            # avoid loops
            return []
        visited.add(key)

        lines = _get_text(name).splitlines()
        out: List[str] = []
        i = 0
        while i < len(lines):
            s0 = strip_comments(lines[i])
            if not s0:
                i += 1
                continue

            if s0.upper() == "INCLUDE":
                # INCLUDE on its own line; filename likely on next line
                j = i + 1
                while j < len(lines) and not strip_comments(lines[j]):
                    j += 1
                if j >= len(lines):
                    raise RuntimeError(f"INCLUDE without filename near end of {name}")

                inc_name = _read_include_path_from_line(lines[j])
                if not inc_name:
                    raise RuntimeError(f"INCLUDE without path near line {j+1} in {name}")

                # Expand include
                out.extend(_flatten(inc_name, depth + 1))

                # Skip forward until we pass the line that contains '/'
                k = j
                while k < len(lines) and '/' not in lines[k]:
                    k += 1
                i = k + 1
                continue

            # INCLUDE with filename on same line:
            # INCLUDE 'X.INC' /
            if s0.upper().startswith("INCLUDE"):
                rest = s0[len("INCLUDE"):].strip()
                inc_name = _read_include_path_from_line(rest)
                if inc_name:
                    out.extend(_flatten(inc_name, depth + 1))
                    # advance until '/' found (could be same line)
                    k = i
                    while k < len(lines) and '/' not in lines[k]:
                        k += 1
                    i = k + 1
                    continue
                # If it looks like INCLUDE but no parsable filename, fall through and keep line.

            out.append(lines[i])
            i += 1

        return out

    if entry_name not in files:
        raise FileNotFoundError(f"Main deck '{entry_name}' not found in uploaded files.")
    return _flatten(entry_name, 0)


def find_keyword(lines: List[str], keyword: str) -> Optional[int]:
    kw = keyword.upper()
    for i, raw in enumerate(lines):
        if strip_comments(raw).upper() == kw:
            return i
    return None


def read_keyword_array(lines: List[str], keyword: str) -> Optional[np.ndarray]:
    idx = find_keyword(lines, keyword)
    if idx is None:
        return None
    arr, _ = parse_numeric_block(lines, idx + 1)
    return arr


def read_specgrid(lines: List[str]) -> Tuple[int, int, int]:
    """
    Read (nx, ny, nz) from SPECGRID or DIMENS.
    Robust: ignores non-numeric tokens in the block.
    """
    idx = find_keyword(lines, "SPECGRID")
    if idx is None:
        idx = find_keyword(lines, "DIMENS")
    if idx is None:
        raise RuntimeError("Could not find SPECGRID or DIMENS to get (nx, ny, nz).")

    block, _ = parse_numeric_block(lines, idx + 1)
    if block.size < 3:
        raise RuntimeError("SPECGRID/DIMENS block has <3 numeric values.")
    nx, ny, nz = int(block[0]), int(block[1]), int(block[2])
    return nx, ny, nz


def _to_ijk_order(arr_flat: np.ndarray, nx: int, ny: int, nz: int) -> np.ndarray:
    """
    Eclipse ordering in property blocks is typically (K, J, I) in the flat list.
    We convert to (I, J, K).
    """
    a = arr_flat.reshape((nz, ny, nx))     # (K, J, I)
    a = np.transpose(a, (2, 1, 0))         # (I, J, K)
    return a


def to_2d(arr_flat: np.ndarray, nx: int, ny: int, nz: int, mode: str = "layer", layer: int = 0) -> np.ndarray:
    a = _to_ijk_order(arr_flat, nx, ny, nz)
    if mode == "layer":
        k = int(np.clip(layer, 0, nz - 1))
        return a[:, :, k]
    if mode == "mean":
        return np.nanmean(a, axis=2)
    raise ValueError("mode must be 'layer' or 'mean'.")


@dataclass
class EclipsePhiK:
    phi: np.ndarray
    k: np.ndarray
    meta: Dict[str, object]


def load_eclipse_phi_k_from_upload(
    uploaded_files: Dict[str, bytes],
    main_deck_name: str,
    k_keyword: str = "PERMX",
    mode: str = "layer",
    layer: int = 0,
) -> EclipsePhiK:
    """
    Main entry for Streamlit: load phi/k from uploaded Eclipse files.

    Parameters
    ----------
    uploaded_files : Dict[str, bytes]
        All uploaded files: filename -> bytes.
    main_deck_name : str
        The deck to start from. Can be .DATA or .GRDECL.
    k_keyword : str
        Usually PERMX.
    mode : str
        'layer' or 'mean'
    layer : int
        Which layer for mode='layer'

    Returns
    -------
    EclipsePhiK
    """
    lines = flatten_deck_with_includes(main_deck_name, uploaded_files)

    nx, ny, nz = read_specgrid(lines)
    n = nx * ny * nz

    phi = read_keyword_array(lines, "PORO")
    kx = read_keyword_array(lines, k_keyword)
    act = read_keyword_array(lines, "ACTNUM")

    if phi is None:
        raise RuntimeError("PORO not found in deck (after INCLUDE expansion).")
    if kx is None:
        raise RuntimeError(f"{k_keyword} not found in deck (after INCLUDE expansion).")

    if phi.size != n:
        raise RuntimeError(f"PORO has {phi.size} values, expected {n} (nx*ny*nz).")
    if kx.size != n:
        raise RuntimeError(f"{k_keyword} has {kx.size} values, expected {n} (nx*ny*nz).")

    # apply ACTNUM mask if present
    if act is not None and act.size == n:
        mask = (act.reshape((n,)) > 0)
        phi = np.where(mask, phi, np.nan).astype(np.float32)
        kx = np.where(mask, kx, np.nan).astype(np.float32)

    phi2 = to_2d(phi, nx, ny, nz, mode=mode, layer=layer).astype(np.float32)
    k2 = to_2d(kx, nx, ny, nz, mode=mode, layer=layer).astype(np.float32)

    meta = {
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "mode": mode,
        "layer": layer,
        "k_keyword": k_keyword,
    }
    return EclipsePhiK(phi=phi2, k=k2, meta=meta)
