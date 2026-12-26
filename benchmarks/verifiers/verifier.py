"""Independent source-level PGLib/MATPOWER AC-OPF parser and float64 KKT verifier.

Zero imports from ``native_opf`` or ``lab_grid_opf``. Pure Python + NumPy (CPU,
single-threaded, offline). Parses raw MATPOWER v2 ``.m`` source files directly,
reconstructs exact complex two-port pi-model admittances and real-trigonometric
Lagrangian derivatives from first principles, and verifies primal feasibility,
objective value, dual feasibility, complementarity, and first-order KKT
residuals using the multiplier conventions of ``native_opf/audit.py``.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Sequence

import numpy as np

BusOrder = Literal["file", "sorted_id"]


def git_blob_sha1(data: bytes) -> str:
    """Compute Git blob SHA-1 digest matching PGLib ``inputs.json`` entries."""
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode("ascii"))
    h.update(data)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def nearest_rank_percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (PROTOCOL.md requires nearest-rank p95)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.isfinite(arr).all():
        raise ValueError("Expected non-empty finite 1-D sequence")
    if not (0.0 < q <= 100.0):
        raise ValueError("q must be in (0, 100]")
    s = np.sort(arr)
    idx = max(0, min(arr.size - 1, math.ceil((q / 100.0) * arr.size) - 1))
    return float(s[idx])


def compare_costs(
    cost_a: float,
    cost_b: float,
    *,
    rel_tol: float = 1e-4,
) -> dict[str, Any]:
    """Compare two accepted costs per PROTOCOL.md: 0.01% of smaller |cost|."""
    a, b = float(cost_a), float(cost_b)
    if not (math.isfinite(a) and math.isfinite(b)):
        return dict(ok=False, error="nonfinite", abs_diff=math.nan, rel_diff=math.nan)
    abs_diff = abs(a - b)
    denom = min(abs(a), abs(b))
    if denom == 0.0:
        rel_diff = 0.0 if abs_diff == 0.0 else math.inf
    else:
        rel_diff = abs_diff / denom
    return dict(
        ok=bool(rel_diff <= rel_tol),
        abs_diff=abs_diff,
        rel_diff=rel_diff,
        rel_diff_pct=100.0 * rel_diff,
        denom_min_abs=denom,
        rel_tol=rel_tol,
    )


def _strip_matlab_comments(text: str) -> str:
    # PGLib .m files use % line comments; no multiline %{ %} blocks are expected.
    out_lines = []
    for ln in text.splitlines():
        out_lines.append(ln.split("%", 1)[0])
    return "\n".join(out_lines)


def _parse_numeric_matrix(body: str, field_name: str) -> list[list[float]]:
    rows: list[list[float]] = []
    for raw_row in re.split(r"[;\n]+", body):
        s = raw_row.strip()
        if not s:
            continue
        toks = [t for t in re.split(r"[\s,]+", s) if t]
        if not toks:
            continue
        try:
            vals = [float(t) for t in toks]
        except ValueError as exc:
            raise ValueError(f"Non-numeric entry in mpc.{field_name}: {s!r}") from exc
        rows.append(vals)
    return rows


def _connected_component_count(nb: int, f_idx: np.ndarray, t_idx: np.ndarray) -> int:
    if nb == 0:
        return 0
    adj: list[list[int]] = [[] for _ in range(nb)]
    for u, v in zip(f_idx.tolist(), t_idx.tolist()):
        adj[u].append(v)
        adj[v].append(u)
    seen = [False] * nb
    comps = 0
    for start in range(nb):
        if seen[start]:
            continue
        comps += 1
        seen[start] = True
        q = deque([start])
        while q:
            cur = q.popleft()
            for nxt in adj[cur]:
                if not seen[nxt]:
                    seen[nxt] = True
                    q.append(nxt)
    return comps


@dataclass(frozen=True)
class SourceCase:
    """Canonical in-service AC-OPF representation parsed directly from a .m file."""

    name: str
    path: str
    size_bytes: int
    sha256: str
    git_blob_sha1: str
    version: str
    base_mva: float
    bus_order: BusOrder

    nb: int
    ng: int
    ne: int
    n_raw_bus: int
    n_raw_gen: int
    n_raw_branch: int

    # Canonical source identity maps (length nb, ng, ne)
    bus_ids: np.ndarray  # int64 MATPOWER bus IDs in canonical order
    bus_source_rows: np.ndarray  # int64 0-based rows in raw mpc.bus
    gen_source_rows: np.ndarray  # int64 0-based rows in raw mpc.gen (in-service)
    branch_source_rows: np.ndarray  # int64 0-based rows in raw mpc.branch (in-service)

    slack_idx: int
    slack_bus_id: int

    # Bus arrays (per-unit on base_mva)
    pd_pu: np.ndarray
    qd_pu: np.ndarray
    gs_pu: np.ndarray
    bs_pu: np.ndarray
    vm_min: np.ndarray
    vm_max: np.ndarray

    # Generator arrays (per-unit on base_mva; costs in $/pu^2, $/pu, $)
    gen_bus_idx: np.ndarray  # int64 in [0, nb)
    pg_min: np.ndarray
    pg_max: np.ndarray
    qg_min: np.ndarray
    qg_max: np.ndarray
    c2_pu: np.ndarray
    c1_pu: np.ndarray
    c0_pu: np.ndarray
    cost_scale: float

    # Branch arrays (per-unit on base_mva; shift & angle bounds in radians)
    f_idx: np.ndarray  # int64 in [0, nb)
    t_idx: np.ndarray  # int64 in [0, nb)
    r_pu: np.ndarray
    x_pu: np.ndarray
    b_pu: np.ndarray
    tap_ratio: np.ndarray  # effective tap magnitude (ratio==0 -> 1.0)
    raw_tap_ratio: np.ndarray  # raw MATPOWER ratio column
    shift_rad: np.ndarray
    rate_a_pu: np.ndarray  # raw positive rateA/baseMVA, 0.0 if rateA==0
    has_rate_mask: np.ndarray  # bool mask enforced under parsed policy
    angmin_rad: np.ndarray
    angmax_rad: np.ndarray

    # Two-port pi-model admittance components (independent float64 build)
    Gff: np.ndarray
    Bff: np.ndarray
    Gft: np.ndarray
    Bft: np.ndarray
    Gtf: np.ndarray
    Btf: np.ndarray
    Gtt: np.ndarray
    Btt: np.ndarray

    # Source diagnostics (never used as warm starts)
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class MappingSpec:
    """Explicit mapping from a solver's array order/conventions to SourceCase.

    If omitted, vectors are assumed to be in canonical ``SourceCase`` order:
    - buses in MATPOWER in-service file row order (or ``sorted_id`` if parsed so)
    - generators in MATPOWER in-service ``mpc.gen`` row order
    - branches in MATPOWER in-service ``mpc.branch`` row order
    - duals scaled by ``case.cost_scale`` (in-service ``max(|c1_pu|, |c2_pu|, 1)``)
    - thermal duals for all branches with ``case.has_rate_mask``
    """

    bus_ids: np.ndarray | None = None
    gen_source_rows: np.ndarray | None = None
    branch_source_rows: np.ndarray | None = None
    cost_scale: float | None = None
    has_rate_mask: np.ndarray | None = None
    va_box_pi: bool = True


def parse_pglib_m(
    path: str | Path,
    *,
    rate_cutoff_pu: float | None = None,
    bus_order: BusOrder = "file",
    expected_git_sha: str | None = None,
) -> SourceCase:
    """Independently parse a raw MATPOWER v2 / PGLib ``.m`` file.

    Parameters
    ----------
    path:
        Path to the raw ``.m`` file.
    rate_cutoff_pu:
        Optional upper cutoff on ``rate_a_pu`` (e.g. ``900.0`` to emulate
        OPFData's sentinel filter). Default ``None`` enforces strict MATPOWER
        semantics: every branch with ``rateA > 0`` is thermally constrained.
    bus_order:
        ``"file"`` preserves raw ``mpc.bus`` row order (matching MATPOWER);
        ``"sorted_id"`` sorts in-service buses by ascending MATPOWER bus ID.
    expected_git_sha:
        If provided, asserts exact Git blob SHA-1 match against raw file bytes.
    """
    p = Path(path)
    raw_bytes = p.read_bytes()
    gsha = git_blob_sha1(raw_bytes)
    h256 = sha256_bytes(raw_bytes)
    if expected_git_sha is not None and gsha != expected_git_sha:
        raise ValueError(
            f"Git blob SHA-1 mismatch for {p.name}: got {gsha}, expected {expected_git_sha}"
        )

    text = raw_bytes.decode("utf-8", errors="strict")
    cleaned = _strip_matlab_comments(text)

    # Reject unknown or unsupported mpc.* fields
    assigned_fields = re.findall(r"^\s*mpc\.([A-Za-z0-9_]+)\s*=", cleaned, flags=re.M)
    allowed_fields = {"version", "baseMVA", "bus", "gen", "branch", "gencost"}
    unsupported = sorted(set(assigned_fields) - allowed_fields)
    if unsupported:
        raise ValueError(f"Unsupported MATPOWER fields in {p.name}: {unsupported}")
    if len(assigned_fields) != len(set(assigned_fields)):
        dups = [k for k, c in Counter(assigned_fields).items() if c > 1]
        raise ValueError(f"Duplicate mpc assignments in {p.name}: {dups}")

    ver_m = re.search(r"mpc\.version\s*=\s*'([^']+)'\s*;", cleaned)
    if not ver_m or ver_m.group(1) != "2":
        raise ValueError(f"Expected mpc.version = '2' in {p.name}")
    version = ver_m.group(1)

    base_m = re.search(r"mpc\.baseMVA\s*=\s*([^;\n]+);", cleaned)
    if not base_m:
        raise ValueError(f"Missing mpc.baseMVA in {p.name}")
    base_mva = float(base_m.group(1).strip())
    if not (math.isfinite(base_mva) and base_mva > 0.0):
        raise ValueError(f"Invalid baseMVA={base_mva} in {p.name}")

    matrices: dict[str, list[list[float]]] = {}
    for field in ("bus", "gen", "branch", "gencost"):
        m = re.search(rf"mpc\.{field}\s*=\s*\[(.*?)\]\s*;", cleaned, flags=re.S)
        if not m:
            raise ValueError(f"Missing mpc.{field} matrix in {p.name}")
        rows = _parse_numeric_matrix(m.group(1), field)
        if not rows:
            raise ValueError(f"Empty mpc.{field} matrix in {p.name}")
        matrices[field] = rows

    # Validate rectangular bus/gen/branch matrices
    for field, min_cols in (("bus", 13), ("gen", 10), ("branch", 13)):
        lens = {len(r) for r in matrices[field]}
        if len(lens) != 1 or next(iter(lens)) < min_cols:
            raise ValueError(f"Malformed mpc.{field} row widths {lens} in {p.name}")

    bus_raw = np.asarray(matrices["bus"], dtype=np.float64)
    gen_raw = np.asarray(matrices["gen"], dtype=np.float64)
    branch_raw = np.asarray(matrices["branch"], dtype=np.float64)
    gencost_rows = matrices["gencost"]

    if not (
        np.isfinite(bus_raw).all()
        and np.isfinite(gen_raw).all()
        and np.isfinite(branch_raw).all()
        and all(math.isfinite(v) for r in gencost_rows for v in r)
    ):
        raise ValueError(f"Non-finite numeric value in {p.name}")

    # --- Buses ---
    raw_bus_ids_f = bus_raw[:, 0]
    if not np.array_equal(raw_bus_ids_f, np.rint(raw_bus_ids_f)):
        raise ValueError(f"Non-integer bus IDs in {p.name}")
    raw_bus_ids = raw_bus_ids_f.astype(np.int64)
    if len(np.unique(raw_bus_ids)) != len(raw_bus_ids):
        raise ValueError(f"Duplicate bus IDs in {p.name}")

    bus_types_raw = np.rint(bus_raw[:, 1]).astype(np.int64)
    if not np.isin(bus_types_raw, [1, 2, 3, 4]).all():
        raise ValueError(f"Unknown bus_type in {p.name}")

    active_bus_rows = np.flatnonzero(bus_types_raw != 4)
    if bus_order == "sorted_id":
        order = np.argsort(raw_bus_ids[active_bus_rows], kind="mergesort")
        bus_source_rows = active_bus_rows[order].astype(np.int64)
    elif bus_order == "file":
        bus_source_rows = active_bus_rows.astype(np.int64)
    else:
        raise ValueError(f"Unknown bus_order={bus_order!r}")

    bus = bus_raw[bus_source_rows]
    bus_ids = raw_bus_ids[bus_source_rows]
    nb = int(bus.shape[0])
    if nb < 2:
        raise ValueError(f"Expected >= 2 active buses, got {nb} in {p.name}")

    bus_id_to_idx = {int(bid): idx for idx, bid in enumerate(bus_ids.tolist())}
    bus_types = np.rint(bus[:, 1]).astype(np.int64)
    slack_positions = np.flatnonzero(bus_types == 3)
    if slack_positions.size != 1:
        raise ValueError(
            f"Expected exactly 1 reference bus (type 3), found {slack_positions.size} in {p.name}"
        )
    slack_idx = int(slack_positions[0])
    slack_bus_id = int(bus_ids[slack_idx])

    pd_pu = bus[:, 2] / base_mva
    qd_pu = bus[:, 3] / base_mva
    gs_pu = bus[:, 4] / base_mva
    bs_pu = bus[:, 5] / base_mva
    vm_max = bus[:, 11].copy()
    vm_min = bus[:, 12].copy()
    if not ((vm_min > 0.0).all() and (vm_min <= vm_max).all()):
        raise ValueError(f"Invalid voltage bounds in {p.name}")

    # --- Generators & Gencost ---
    n_raw_gen = int(gen_raw.shape[0])
    if len(gencost_rows) != n_raw_gen:
        raise ValueError(
            f"Expected len(gencost)==len(gen) ({n_raw_gen}), got {len(gencost_rows)} in {p.name}"
        )

    gen_on_mask = gen_raw[:, 7] > 0.0
    gen_source_rows = np.flatnonzero(gen_on_mask).astype(np.int64)
    gen = gen_raw[gen_source_rows]
    ng = int(gen.shape[0])
    if ng == 0:
        raise ValueError(f"No in-service generators in {p.name}")

    gen_bus_ids = np.rint(gen[:, 0]).astype(np.int64)
    if not np.array_equal(gen[:, 0], gen_bus_ids):
        raise ValueError(f"Non-integer gen bus ID in {p.name}")
    try:
        gen_bus_idx = np.array([bus_id_to_idx[int(b)] for b in gen_bus_ids], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"In-service generator attached to isolated/unknown bus {exc} in {p.name}") from exc

    # Reject non-zero capability curves (not represented in box AC-OPF)
    cap_nonzero = 0
    if gen.shape[1] >= 16:
        cap_nonzero = int(np.any(gen[:, 10:16] != 0.0, axis=1).sum())
        if cap_nonzero > 0:
            raise ValueError(f"Unsupported non-zero generator capability curves ({cap_nonzero}) in {p.name}")

    qg_max = gen[:, 3] / base_mva
    qg_min = gen[:, 4] / base_mva
    pg_max = gen[:, 8] / base_mva
    pg_min = gen[:, 9] / base_mva
    if not ((pg_min <= pg_max).all() and (qg_min <= qg_max).all()):
        raise ValueError(f"Inverted generator P/Q bounds in {p.name}")
    if not (pg_max > pg_min).any():
        raise ValueError(f"No dispatchable active generator in {p.name}")

    # Parse gencost for in-service generators (and also compute all-gen cost_scale diagnostic)
    c2_pu = np.zeros(ng, dtype=np.float64)
    c1_pu = np.zeros(ng, dtype=np.float64)
    c0_pu = np.zeros(ng, dtype=np.float64)
    startup_shutdown_nonzero = 0

    def _extract_poly_pu(row: list[float], idx_label: int) -> tuple[float, float, float]:
        if len(row) < 4:
            raise ValueError(f"Short gencost row {idx_label} in {p.name}")
        model_t = int(round(row[0]))
        if model_t != 2 or abs(row[0] - 2.0) > 0.0:
            raise ValueError(f"Unsupported gencost model={row[0]} at row {idx_label} in {p.name}")
        ncost = int(round(row[3]))
        if ncost < 1 or abs(row[3] - ncost) > 0.0 or len(row) < 4 + ncost:
            raise ValueError(f"Malformed gencost ncost={row[3]} at row {idx_label} in {p.name}")
        coeffs = row[4 : 4 + ncost]
        if ncost > 3 and any(c != 0.0 for c in coeffs[:-3]):
            raise ValueError(f"Polynomial degree > 2 at gencost row {idx_label} in {p.name}")
        c2_mw = coeffs[-3] if ncost >= 3 else 0.0
        c1_mw = coeffs[-2] if ncost >= 2 else 0.0
        c0_mw = coeffs[-1] if ncost >= 1 else 0.0
        return c2_mw * (base_mva ** 2), c1_mw * base_mva, c0_mw

    for k, raw_idx in enumerate(gen_source_rows.tolist()):
        row = gencost_rows[raw_idx]
        if row[1] != 0.0 or row[2] != 0.0:
            startup_shutdown_nonzero += 1
        c2_pu[k], c1_pu[k], c0_pu[k] = _extract_poly_pu(row, raw_idx)

    # Diagnostic: check if all-generator cost_scale differs from in-service cost_scale
    all_c2_max = 0.0
    all_c1_max = 0.0
    offline_c0_sum = 0.0
    for raw_idx, row in enumerate(gencost_rows):
        if int(round(row[0])) == 2:
            a2, a1, a0 = _extract_poly_pu(row, raw_idx)
            all_c2_max = max(all_c2_max, abs(a2))
            all_c1_max = max(all_c1_max, abs(a1))
            if not gen_on_mask[raw_idx]:
                offline_c0_sum += a0

    cost_scale = float(max(np.max(np.abs(c1_pu)), np.max(np.abs(c2_pu)), 1.0))
    cost_scale_all_gens = float(max(all_c1_max, all_c2_max, 1.0))

    # --- Branches ---
    n_raw_branch = int(branch_raw.shape[0])
    br_on_mask = branch_raw[:, 10] > 0.0
    branch_source_rows = np.flatnonzero(br_on_mask).astype(np.int64)
    br = branch_raw[branch_source_rows]
    ne = int(br.shape[0])
    if ne == 0:
        raise ValueError(f"No in-service branches in {p.name}")

    f_bus_ids = np.rint(br[:, 0]).astype(np.int64)
    t_bus_ids = np.rint(br[:, 1]).astype(np.int64)
    if not (np.array_equal(br[:, 0], f_bus_ids) and np.array_equal(br[:, 1], t_bus_ids)):
        raise ValueError(f"Non-integer branch endpoint bus ID in {p.name}")
    try:
        f_idx = np.array([bus_id_to_idx[int(b)] for b in f_bus_ids], dtype=np.int64)
        t_idx = np.array([bus_id_to_idx[int(b)] for b in t_bus_ids], dtype=np.int64)
    except KeyError as exc:
        raise ValueError(f"In-service branch connected to isolated/unknown bus {exc} in {p.name}") from exc

    if (f_idx == t_idx).any():
        raise ValueError(f"Self-loop branch present in {p.name}")

    n_comp = _connected_component_count(nb, f_idx, t_idx)
    if n_comp != 1:
        raise ValueError(f"In-service network is disconnected ({n_comp} components) in {p.name}")

    r_pu = br[:, 2].copy()
    x_pu = br[:, 3].copy()
    b_pu = br[:, 4].copy()
    z_sq = r_pu * r_pu + x_pu * x_pu
    if not (z_sq > 0.0).all():
        raise ValueError(f"Zero-impedance branch (r=0, x=0) present in {p.name}")

    raw_rate_a = br[:, 5].copy()
    if (raw_rate_a < 0.0).any():
        raise ValueError(f"Negative rateA in {p.name}")
    rate_a_pu = raw_rate_a / base_mva
    if rate_cutoff_pu is None:
        has_rate_mask = rate_a_pu > 0.0
    else:
        has_rate_mask = (rate_a_pu > 0.0) & (rate_a_pu < float(rate_cutoff_pu))

    raw_tap_ratio = br[:, 8].copy()
    if (raw_tap_ratio < 0.0).any():
        raise ValueError(f"Negative transformer tap ratio in {p.name}")
    tap_ratio = np.where(raw_tap_ratio == 0.0, 1.0, raw_tap_ratio)
    shift_rad = np.deg2rad(br[:, 9])

    angmin_deg = br[:, 11].copy()
    angmax_deg = br[:, 12].copy()
    unconstrained_ang = (angmin_deg == 0.0) & (angmax_deg == 0.0)
    angmin_deg = np.where(unconstrained_ang, -360.0, angmin_deg)
    angmax_deg = np.where(unconstrained_ang, 360.0, angmax_deg)
    angmin_rad = np.deg2rad(angmin_deg)
    angmax_rad = np.deg2rad(angmax_deg)
    if not (angmin_rad < angmax_rad).all():
        raise ValueError(f"Invalid angle bounds (angmin >= angmax) in {p.name}")

    # Two-port pi-model admittances per MATPOWER makeYbus.m:
    # Ys = 1/(r + j x) = g_s + j b_s
    # Yff = (Ys + j b/2) / tau^2
    # Ytt = Ys + j b/2
    # Yft = -Ys / conj(tau * exp(j shift)) = -Ys * exp(j shift) / tau
    # Ytf = -Ys / (tau * exp(j shift))     = -Ys * exp(-j shift) / tau
    g_s = r_pu / z_sq
    b_s = -x_pu / z_sq
    tau_sq = tap_ratio * tap_ratio
    cos_sh = np.cos(shift_rad)
    sin_sh = np.sin(shift_rad)

    Gff = g_s / tau_sq
    Bff = (b_s + 0.5 * b_pu) / tau_sq
    Gft = -(g_s * cos_sh - b_s * sin_sh) / tap_ratio
    Bft = -(g_s * sin_sh + b_s * cos_sh) / tap_ratio
    Gtf = -(g_s * cos_sh + b_s * sin_sh) / tap_ratio
    Btf = -(-g_s * sin_sh + b_s * cos_sh) / tap_ratio
    Gtt = g_s.copy()
    Btt = b_s + 0.5 * b_pu

    # Parallel / reversed branch stats
    undirected = Counter(
        (int(min(u, v)), int(max(u, v))) for u, v in zip(f_idx.tolist(), t_idx.tolist())
    )
    directed = Counter(zip(f_idx.tolist(), t_idx.tolist()))
    reversed_pairs = sum(1 for (u, v) in directed if u < v and (v, u) in directed)

    diagnostics: dict[str, Any] = dict(
        bus_ids_contiguous=bool(np.array_equal(raw_bus_ids, np.arange(1, len(raw_bus_ids) + 1))),
        bus_ids_sorted=bool(np.all(np.diff(raw_bus_ids) > 0)),
        n_isolated_buses=int((bus_types_raw == 4).sum()),
        n_offline_gens=int((~gen_on_mask).sum()),
        n_offline_branches=int((~br_on_mask).sum()),
        n_neg_pd=int((pd_pu < 0.0).sum()),
        n_neg_qd=int((qd_pu < 0.0).sum()),
        n_nonzero_gs=int((gs_pu != 0.0).sum()),
        n_nonzero_bs=int((bs_pu != 0.0).sum()),
        n_fixed_pg=int((pg_max == pg_min).sum()),
        n_fixed_qg=int((qg_max == qg_min).sum()),
        n_fixed_vm=int((vm_max == vm_min).sum()),
        n_tiny_span_bounds=int(
            (((vm_max - vm_min) > 0) & ((vm_max - vm_min) <= 1e-6)).sum()
            + (((pg_max - pg_min) > 0) & ((pg_max - pg_min) <= 1e-6)).sum()
            + (((qg_max - qg_min) > 0) & ((qg_max - qg_min) <= 1e-6)).sum()
        ),
        n_gens_on_slack=int((gen_bus_idx == slack_idx).sum()),
        max_gens_per_bus=int(Counter(gen_bus_idx.tolist()).most_common(1)[0][1]),
        n_mbase_differs=int((gen[:, 6] != base_mva).sum()),
        n_neg_r=int((r_pu < 0.0).sum()),
        n_neg_x=int((x_pu < 0.0).sum()),
        n_zero_x=int((x_pu == 0.0).sum()),
        n_neg_b=int((b_pu < 0.0).sum()),
        min_abs_z=float(np.sqrt(z_sq).min()),
        n_transformers_with_charging=int(((tap_ratio != 1.0) & (b_pu != 0.0)).sum()),
        n_phase_shifters=int((shift_rad != 0.0).sum()),
        max_abs_shift_rad=float(np.max(np.abs(shift_rad))),
        n_rate_a_zero=int((rate_a_pu == 0.0).sum()),
        n_rate_a_ge_900_pu=int((rate_a_pu >= 900.0).sum()),
        max_rate_a_pu=float(rate_a_pu.max()),
        n_parallel_pairs=int(sum(1 for c in undirected.values() if c > 1)),
        n_reversed_parallel_pairs=int(reversed_pairs),
        n_startup_shutdown_nonzero=int(startup_shutdown_nonzero),
        n_nonzero_c2=int((c2_pu != 0.0).sum()),
        n_nonzero_c0=int((c0_pu != 0.0).sum()),
        sum_c0_online=float(c0_pu.sum()),
        sum_c0_offline=float(offline_c0_sum),
        cost_scale_online=cost_scale,
        cost_scale_all_gens=cost_scale_all_gens,
        cost_scale_differs_with_offline=bool(abs(cost_scale - cost_scale_all_gens) > 1e-12),
        n_supplied_vm_nonflat=int((np.abs(bus[:, 7] - 1.0) > 1e-9).sum()),
        n_supplied_pg_nonzero=int((np.abs(gen[:, 1]) > 1e-9).sum()),
    )

    return SourceCase(
        name=p.stem,
        path=str(p.resolve()),
        size_bytes=len(raw_bytes),
        sha256=h256,
        git_blob_sha1=gsha,
        version=version,
        base_mva=base_mva,
        bus_order=bus_order,
        nb=nb,
        ng=ng,
        ne=ne,
        n_raw_bus=int(bus_raw.shape[0]),
        n_raw_gen=n_raw_gen,
        n_raw_branch=n_raw_branch,
        bus_ids=bus_ids,
        bus_source_rows=bus_source_rows,
        gen_source_rows=gen_source_rows,
        branch_source_rows=branch_source_rows,
        slack_idx=slack_idx,
        slack_bus_id=slack_bus_id,
        pd_pu=pd_pu,
        qd_pu=qd_pu,
        gs_pu=gs_pu,
        bs_pu=bs_pu,
        vm_min=vm_min,
        vm_max=vm_max,
        gen_bus_idx=gen_bus_idx,
        pg_min=pg_min,
        pg_max=pg_max,
        qg_min=qg_min,
        qg_max=qg_max,
        c2_pu=c2_pu,
        c1_pu=c1_pu,
        c0_pu=c0_pu,
        cost_scale=cost_scale,
        f_idx=f_idx,
        t_idx=t_idx,
        r_pu=r_pu,
        x_pu=x_pu,
        b_pu=b_pu,
        tap_ratio=tap_ratio,
        raw_tap_ratio=raw_tap_ratio,
        shift_rad=shift_rad,
        rate_a_pu=rate_a_pu,
        has_rate_mask=has_rate_mask,
        angmin_rad=angmin_rad,
        angmax_rad=angmax_rad,
        Gff=Gff,
        Bff=Bff,
        Gft=Gft,
        Bft=Bft,
        Gtf=Gtf,
        Btf=Btf,
        Gtt=Gtt,
        Btt=Btt,
        diagnostics=diagnostics,
    )


def scale_demand(case: SourceCase, load_scale: float = 1.0) -> np.ndarray:
    """Return scaled per-unit bus demand vector ``[Pd_pu, Qd_pu]`` (length ``2*nb``).

    Linearly scales both active and reactive loads (including negative entries)
    by ``load_scale``, matching ``PROTOCOL.md`` and ``native_opf/bench/__main__.py``.
    """
    s = float(load_scale)
    if not math.isfinite(s):
        raise ValueError(f"Non-finite load_scale={load_scale}")
    return np.concatenate((s * case.pd_pu, s * case.qd_pu))


def _invert_mapping_perm(canonical_ids: np.ndarray, solver_ids: np.ndarray, label: str) -> np.ndarray:
    """Return index array ``perm`` such that ``canonical_ids[k] == solver_ids[perm[k]]``."""
    s_arr = np.asarray(solver_ids, dtype=np.int64)
    if s_arr.ndim != 1 or s_arr.size != canonical_ids.size:
        raise ValueError(
            f"{label} mapping length mismatch: got {s_arr.size}, expected {canonical_ids.size}"
        )
    solver_pos: dict[int, int] = {}
    for idx, val in enumerate(s_arr.tolist()):
        if val in solver_pos:
            raise ValueError(f"Duplicate entry {val} in solver {label} mapping")
        solver_pos[val] = idx
    perm = np.empty(canonical_ids.size, dtype=np.int64)
    for k, cid in enumerate(canonical_ids.tolist()):
        if cid not in solver_pos:
            raise ValueError(f"Missing canonical {label} id {cid} in solver mapping")
        perm[k] = solver_pos[cid]
    return perm


def _fb_max(u: np.ndarray, v: np.ndarray) -> float:
    if u.size == 0:
        return 0.0
    return float(np.max(np.abs(u + v - np.hypot(u, v))))


def _pos_max(a: np.ndarray) -> float:
    if a.size == 0:
        return 0.0
    return float(max(0.0, float(np.max(a))))


def verify_dispatch(
    case: SourceCase,
    *,
    x: np.ndarray,
    lam_g: np.ndarray,
    lam_x: np.ndarray,
    angle: np.ndarray | None = None,
    load_scale: float = 1.0,
    demand: np.ndarray | None = None,
    mapping: MappingSpec | None = None,
    tol: float = 1e-5,
    reported_cost: float | None = None,
    cost_rel_tol: float = 1e-4,
) -> dict[str, Any]:
    """Independently verify an accepted AC-OPF primal-dual dispatch against ``SourceCase``.

    Vector layout (in solver order before ``mapping`` remaps to canonical order):
    - ``x``: ``[vm (nb), va (nb), pg (ng), qg (ng)]`` in per-unit / radians
    - ``lam_g``: ``[lam_p (nb), lam_q (nb), mu_from (n_rated), mu_to (n_rated)]``
    - ``lam_x``: ``[z_vm (nb), z_va (nb), z_pg (ng), z_qg (ng)]`` (signed: ``z_U - z_L``)
    - ``angle``: ``[nu_ang (ne)]`` (signed: ``nu_hi - nu_lo``, optional, defaults to zeros)
    """
    m = mapping or MappingSpec()
    nb, ng, ne = case.nb, case.ng, case.ne

    x_arr = np.asarray(x, dtype=np.float64)
    lg_arr = np.asarray(lam_g, dtype=np.float64)
    lx_arr = np.asarray(lam_x, dtype=np.float64)
    ang_arr = np.zeros(ne, dtype=np.float64) if angle is None else np.asarray(angle, dtype=np.float64)

    if x_arr.shape != (2 * nb + 2 * ng,):
        return dict(ok=False, error=f"x shape {x_arr.shape} != {(2 * nb + 2 * ng,)}")
    if lx_arr.shape != (2 * nb + 2 * ng,):
        return dict(ok=False, error=f"lam_x shape {lx_arr.shape} != {(2 * nb + 2 * ng,)}")
    if ang_arr.shape != (ne,):
        return dict(ok=False, error=f"angle shape {ang_arr.shape} != {(ne,)}")

    # Build permutations mapping solver order -> canonical SourceCase order
    try:
        bus_perm = (
            np.arange(nb, dtype=np.int64)
            if m.bus_ids is None
            else _invert_mapping_perm(case.bus_ids, m.bus_ids, "bus_ids")
        )
        gen_perm = (
            np.arange(ng, dtype=np.int64)
            if m.gen_source_rows is None
            else _invert_mapping_perm(case.gen_source_rows, m.gen_source_rows, "gen_source_rows")
        )
        br_perm = (
            np.arange(ne, dtype=np.int64)
            if m.branch_source_rows is None
            else _invert_mapping_perm(
                case.branch_source_rows, m.branch_source_rows, "branch_source_rows"
            )
        )
    except ValueError as exc:
        return dict(ok=False, error=f"mapping error: {exc}")

    # Resolve rate mask in solver order, then remap to canonical order
    if m.has_rate_mask is None:
        solver_rate_mask = case.has_rate_mask[np.argsort(br_perm)]
        canon_rate_mask = case.has_rate_mask.copy()
    else:
        solver_rate_mask = np.asarray(m.has_rate_mask, dtype=bool)
        if solver_rate_mask.shape != (ne,):
            return dict(
                ok=False,
                error=f"mapping.has_rate_mask shape {solver_rate_mask.shape} != {(ne,)}",
            )
        canon_rate_mask = solver_rate_mask[br_perm]

    n_rated = int(solver_rate_mask.sum())
    expected_lg = 2 * nb + 2 * n_rated
    if lg_arr.shape != (expected_lg,):
        return dict(ok=False, error=f"lam_g shape {lg_arr.shape} != {(expected_lg,)}")

    # Check finiteness of all inputs
    cs = case.cost_scale if m.cost_scale is None else float(m.cost_scale)
    if not (math.isfinite(cs) and cs > 0.0):
        return dict(ok=False, error="invalid cost_scale")
    if not (
        np.isfinite(x_arr).all()
        and np.isfinite(lg_arr).all()
        and np.isfinite(lx_arr).all()
        and np.isfinite(ang_arr).all()
        and math.isfinite(float(load_scale))
    ):
        return dict(ok=False, error="nonfinite")

    # Reconstruct canonical demand and optionally audit caller-supplied demand
    d_canon = scale_demand(case, load_scale)
    demand_mismatch = 0.0
    if demand is not None:
        d_in = np.asarray(demand, dtype=np.float64)
        if d_in.shape != (2 * nb,) or not np.isfinite(d_in).all():
            return dict(ok=False, error="invalid or nonfinite demand")
        d_in_canon = np.concatenate((d_in[:nb][bus_perm], d_in[nb:][bus_perm]))
        demand_mismatch = float(np.max(np.abs(d_in_canon - d_canon)))
        if demand_mismatch > 1e-12:
            return dict(
                ok=False,
                error="demand mismatch vs scaled .m source",
                demand_mismatch=demand_mismatch,
            )

    # Permute primal & dual vectors into canonical SourceCase order
    vm = x_arr[:nb][bus_perm]
    va = x_arr[nb : 2 * nb][bus_perm]
    pg = x_arr[2 * nb : 2 * nb + ng][gen_perm]
    qg = x_arr[2 * nb + ng :][gen_perm]

    z_vm = lx_arr[:nb][bus_perm]
    z_va = lx_arr[nb : 2 * nb][bus_perm]
    z_pg = lx_arr[2 * nb : 2 * nb + ng][gen_perm]
    z_qg = lx_arr[2 * nb + ng :][gen_perm]

    lp = lg_arr[:nb][bus_perm]
    lq = lg_arr[nb : 2 * nb][bus_perm]

    # Expand solver thermal multipliers onto all solver branches, then permute to canonical
    mu_from_solver = np.zeros(ne, dtype=np.float64)
    mu_to_solver = np.zeros(ne, dtype=np.float64)
    if n_rated > 0:
        mu_from_solver[solver_rate_mask] = lg_arr[2 * nb : 2 * nb + n_rated]
        mu_to_solver[solver_rate_mask] = lg_arr[2 * nb + n_rated :]
    mu_from = mu_from_solver[br_perm]
    mu_to = mu_to_solver[br_perm]
    nu_ang = ang_arr[br_perm]

    if (vm <= 0.0).any():
        return dict(ok=False, error="nonpositive voltage")

    # Rate mask discrepancy audit (against strict MATPOWER rateA > 0)
    raw_pos_rate = case.rate_a_pu > 0.0
    rate_discrepancy = canon_rate_mask ^ raw_pos_rate
    rate_mask_discrepancy_count = int(rate_discrepancy.sum())
    if (canon_rate_mask & ~raw_pos_rate).any():
        return dict(ok=False, error="solver rate mask activates branch with rateA==0")

    # --- Real-trigonometric branch power flows ---
    f = case.f_idx
    t = case.t_idx
    vf = vm[f]
    vt = vm[t]
    dtheta = va[f] - va[t]
    c = np.cos(dtheta)
    s = np.sin(dtheta)

    # S_ft = P_ft + j Q_ft, S_tf = P_tf + j Q_tf
    gft_c_p_bft_s = case.Gft * c + case.Bft * s
    gft_s_m_bft_c = case.Gft * s - case.Bft * c
    gtf_c_m_btf_s = case.Gtf * c - case.Btf * s
    m_gtf_s_m_btf_c = -case.Gtf * s - case.Btf * c

    P_ft = case.Gff * (vf * vf) + vf * vt * gft_c_p_bft_s
    Q_ft = -case.Bff * (vf * vf) + vf * vt * gft_s_m_bft_c
    P_tf = case.Gtt * (vt * vt) + vf * vt * gtf_c_m_btf_s
    Q_tf = -case.Btt * (vt * vt) + vf * vt * m_gtf_s_m_btf_c

    S_ft_sq = P_ft * P_ft + Q_ft * Q_ft
    S_tf_sq = P_tf * P_tf + Q_tf * Q_tf
    S_ft_abs = np.sqrt(S_ft_sq)
    S_tf_abs = np.sqrt(S_tf_sq)

    # --- Nodal power balance ---
    pd_s = d_canon[:nb]
    qd_s = d_canon[nb:]
    p_gen_bus = np.bincount(case.gen_bus_idx, weights=pg, minlength=nb)
    q_gen_bus = np.bincount(case.gen_bus_idx, weights=qg, minlength=nb)
    p_flow_bus = np.bincount(f, weights=P_ft, minlength=nb) + np.bincount(t, weights=P_tf, minlength=nb)
    q_flow_bus = np.bincount(f, weights=Q_ft, minlength=nb) + np.bincount(t, weights=Q_tf, minlength=nb)

    p_sh = case.gs_pu * (vm * vm)
    q_sh = -case.bs_pu * (vm * vm)  # reactive power consumed by shunt

    r_P = p_gen_bus - pd_s - p_flow_bus - p_sh
    r_Q = q_gen_bus - qd_s - q_flow_bus - q_sh
    slack = case.slack_idx
    pf = float(max(np.max(np.abs(r_P)), np.max(np.abs(r_Q)), abs(va[slack])))

    # --- Exact Lagrangian gradient (real-trigonometric, independent of complex w) ---
    # L = f(pg)/cs + lp^T r_P + lq^T r_Q
    #     + sum_{rated} [ mu_from (|S_ft|^2 - rate^2) + mu_to (|S_tf|^2 - rate^2) ]
    #     + sum_e nu_ang_e (va_f - va_t) + z^T x
    a_p_ft = -lp[f] + 2.0 * mu_from * P_ft
    a_q_ft = -lq[f] + 2.0 * mu_from * Q_ft
    a_p_tf = -lp[t] + 2.0 * mu_to * P_tf
    a_q_tf = -lq[t] + 2.0 * mu_to * Q_tf

    # Partial derivatives wrt vm_f, vm_t
    dPft_dvf = 2.0 * case.Gff * vf + vt * gft_c_p_bft_s
    dPft_dvt = vf * gft_c_p_bft_s
    dQft_dvf = -2.0 * case.Bff * vf + vt * gft_s_m_bft_c
    dQft_dvt = vf * gft_s_m_bft_c

    dPtf_dvt = 2.0 * case.Gtt * vt + vf * gtf_c_m_btf_s
    dPtf_dvf = vt * gtf_c_m_btf_s
    dQtf_dvt = -2.0 * case.Btt * vt + vf * m_gtf_s_m_btf_c
    dQtf_dvf = vt * m_gtf_s_m_btf_c

    # Partial derivatives wrt dtheta = va_f - va_t (so + to va_f, - to va_t)
    dPft_dth = vf * vt * (-case.Gft * s + case.Bft * c)
    dQft_dth = vf * vt * (case.Gft * c + case.Bft * s)
    dPtf_dth = vf * vt * (-case.Gtf * s - case.Btf * c)
    dQtf_dth = vf * vt * (-case.Gtf * c + case.Btf * s)

    grad_vm = (
        np.bincount(f, weights=a_p_ft * dPft_dvf + a_q_ft * dQft_dvf + a_p_tf * dPtf_dvf + a_q_tf * dQtf_dvf, minlength=nb)
        + np.bincount(t, weights=a_p_ft * dPft_dvt + a_q_ft * dQft_dvt + a_p_tf * dPtf_dvt + a_q_tf * dQtf_dvt, minlength=nb)
        - 2.0 * (lp * case.gs_pu - lq * case.bs_pu) * vm
    )

    dL_ddth = a_p_ft * dPft_dth + a_q_ft * dQft_dth + a_p_tf * dPtf_dth + a_q_tf * dQtf_dth + nu_ang
    grad_va = np.bincount(f, weights=dL_ddth, minlength=nb) - np.bincount(t, weights=dL_ddth, minlength=nb)

    grad_pg = (2.0 * case.c2_pu * pg + case.c1_pu) / cs + lp[case.gen_bus_idx]
    grad_qg = lq[case.gen_bus_idx]

    grad = np.concatenate((grad_vm, grad_va, grad_pg, grad_qg))
    x_canon = np.concatenate((vm, va, pg, qg))
    z_canon = np.concatenate((z_vm, z_va, z_pg, z_qg))

    # --- Variable boxes & stationarity ---
    non_slack = np.ones(nb, dtype=bool)
    non_slack[slack] = False
    va_lim = np.pi if m.va_box_pi else np.inf
    va_lo = np.where(non_slack, -va_lim, 0.0)
    va_hi = np.where(non_slack, va_lim, 0.0)

    lo = np.concatenate((case.vm_min, va_lo, case.pg_min, case.qg_min))
    hi = np.concatenate((case.vm_max, va_hi, case.pg_max, case.qg_max))

    free = (hi - lo) > 1e-9
    stat_vec = np.abs(grad + z_canon)
    stat = float(np.max(stat_vec[free])) if free.any() else 0.0
    stat_fixed = float(np.max(stat_vec[~free])) if (~free).any() else 0.0
    fixed_gen_mask = ~free.copy()
    fixed_gen_mask[: 2 * nb] = False
    stat_fixed_gens = float(np.max(stat_vec[fixed_gen_mask])) if fixed_gen_mask.any() else 0.0

    low = x_canon - lo
    gap = hi - x_canon

    # Box complementarity (finite bounds on free variables; unconstrained vars must have z==0)
    free_hi = free & np.isfinite(hi)
    free_lo = free & np.isfinite(lo)
    free_unbounded_hi = free & ~np.isfinite(hi)
    free_unbounded_lo = free & ~np.isfinite(lo)
    fb_box = max(
        _fb_max(gap[free_hi], np.maximum(0.0, z_canon[free_hi])),
        _fb_max(low[free_lo], np.maximum(0.0, -z_canon[free_lo])),
        _pos_max(z_canon[free_unbounded_hi]),
        _pos_max(-z_canon[free_unbounded_lo]),
    )

    # --- Thermal limits & complementarity ---
    rates_enforced = case.rate_a_pu[canon_rate_mask]
    mu_enforced = np.concatenate((mu_from[canon_rate_mask], mu_to[canon_rate_mask]))
    S_sq_enforced = np.concatenate((S_ft_sq[canon_rate_mask], S_tf_sq[canon_rate_mask]))
    S_abs_enforced = np.concatenate((S_ft_abs[canon_rate_mask], S_tf_abs[canon_rate_mask]))
    rates_two = np.concatenate((rates_enforced, rates_enforced))

    fb_line = _fb_max(rates_two * rates_two - S_sq_enforced, mu_enforced)
    dual_negative = _pos_max(-mu_enforced)
    max_flow_overrun_from = _pos_max(S_ft_abs[canon_rate_mask] - rates_enforced)
    max_flow_overrun_to = _pos_max(S_tf_abs[canon_rate_mask] - rates_enforced)
    max_flow_overrun = max(max_flow_overrun_from, max_flow_overrun_to)
    max_flow_ratio = (
        float(np.max(S_abs_enforced / rates_two)) if rates_two.size > 0 else 0.0
    )

    # Also check any raw positive-rateA branches omitted by solver's rate mask!
    omitted_pos = raw_pos_rate & ~canon_rate_mask
    unrated_positive_rate_overrun = 0.0
    if omitted_pos.any():
        r_om = case.rate_a_pu[omitted_pos]
        unrated_positive_rate_overrun = max(
            _pos_max(S_ft_abs[omitted_pos] - r_om),
            _pos_max(S_tf_abs[omitted_pos] - r_om),
        )

    # --- Angle difference limits & complementarity ---
    margin_lo = dtheta - case.angmin_rad
    margin_hi = case.angmax_rad - dtheta
    angle_violation = max(_pos_max(-margin_lo), _pos_max(-margin_hi))
    fb_angle = max(
        _fb_max(margin_lo, np.maximum(-nu_ang, 0.0)),
        _fb_max(margin_hi, np.maximum(nu_ang, 0.0)),
    )

    # --- Aggregate residuals matching native_opf/audit.py ---
    fixed_err = _pos_max(np.abs(low[~free]))
    kkt = float(max(stat, pf, fb_box, fb_line, fb_angle, fixed_err, dual_negative))
    violation = float(
        max(angle_violation, _pos_max(-low), _pos_max(-gap), max_flow_overrun)
    )
    ineq = float(
        max(
            angle_violation,
            _pos_max(np.delete(-low, nb + slack)),
            _pos_max(np.delete(-gap, nb + slack)),
            _pos_max(np.abs(va) - np.pi) if m.va_box_pi else 0.0,
            max_flow_overrun,
        )
    )

    # --- Objective & optional claimed-cost check ---
    cost = float(np.sum(case.c2_pu * (pg * pg) + case.c1_pu * pg + case.c0_pu))
    priced_box_overrun = float(
        cs * float(np.abs(z_canon) @ np.maximum(0.0, np.maximum(-low, -gap)))
    )

    cost_mismatch_abs = 0.0
    cost_mismatch_rel = 0.0
    cost_claim_ok = True
    if reported_cost is not None:
        cmp = compare_costs(cost, reported_cost, rel_tol=cost_rel_tol)
        cost_claim_ok = bool(cmp["ok"])
        cost_mismatch_abs = float(cmp["abs_diff"])
        cost_mismatch_rel = float(cmp["rel_diff"])

    all_finite = bool(
        np.isfinite([stat, pf, fb_box, fb_line, fb_angle, kkt, violation, cost]).all()
    )
    ok = bool(
        all_finite
        and angle_violation == 0.0
        and max(kkt, violation) < tol
        and cost_claim_ok
        and unrated_positive_rate_overrun < tol
    )

    return dict(
        ok=ok,
        # Core metrics matching native_opf/audit.py
        pf=pf,
        ineq=ineq,
        violation=violation,
        kkt=kkt,
        stationarity=stat,
        fb_box=fb_box,
        fb_line=fb_line,
        fb_angle=fb_angle,
        angle_violation=angle_violation,
        angle_price=float(np.max(np.abs(nu_ang))) if ne > 0 else 0.0,
        priced=int((np.abs(nu_ang) > 1e-5).sum()),
        max_angle=float(np.max(np.abs(dtheta))) if ne > 0 else 0.0,
        slack=float(max(abs(r_P[slack]), abs(r_Q[slack]))),
        dual_negative=dual_negative,
        cost=cost,
        priced_box_overrun=priced_box_overrun,
        # Independent source-level diagnostics
        unscaled_stationarity=float(stat * cs),
        stationarity_fixed=stat_fixed,
        stationarity_fixed_gens=stat_fixed_gens,
        fixed_primal_err=fixed_err,
        max_vm_overrun=max(_pos_max(case.vm_min - vm), _pos_max(vm - case.vm_max)),
        max_pg_overrun=max(_pos_max(case.pg_min - pg), _pos_max(pg - case.pg_max)),
        max_qg_overrun=max(_pos_max(case.qg_min - qg), _pos_max(qg - case.qg_max)),
        va_exceeds_pi=_pos_max(np.abs(va) - np.pi),
        max_flow_overrun_from=max_flow_overrun_from,
        max_flow_overrun_to=max_flow_overrun_to,
        max_flow_ratio=max_flow_ratio,
        rate_mask_discrepancy_count=rate_mask_discrepancy_count,
        unrated_positive_rate_overrun=unrated_positive_rate_overrun,
        demand_mismatch=demand_mismatch,
        cost_mismatch_abs=cost_mismatch_abs,
        cost_mismatch_rel=cost_mismatch_rel,
        cost_scale_used=cs,
        cost_scale_canonical=case.cost_scale,
        load_scale=float(load_scale),
        case_name=case.name,
        case_sha256=case.sha256,
        case_git_blob_sha1=case.git_blob_sha1,
    )


def verify_point(
    case: SourceCase,
    point: Any,
    *,
    load_scale: float = 1.0,
    demand: np.ndarray | None = None,
    mapping: MappingSpec | None = None,
    tol: float = 1e-5,
    reported_cost: float | None = None,
    cost_rel_tol: float = 1e-4,
) -> dict[str, Any]:
    """Duck-typed convenience wrapper accepting a ``Point``-like object (``.x, .lam_g, .lam_x, .angle``)."""
    return verify_dispatch(
        case,
        x=point.x,
        lam_g=point.lam_g,
        lam_x=point.lam_x,
        angle=getattr(point, "angle", None),
        load_scale=load_scale,
        demand=demand,
        mapping=mapping,
        tol=tol,
        reported_cost=reported_cost,
        cost_rel_tol=cost_rel_tol,
    )


def verify_from_file(
    m_path: str | Path,
    *,
    x: np.ndarray,
    lam_g: np.ndarray,
    lam_x: np.ndarray,
    angle: np.ndarray | None = None,
    load_scale: float = 1.0,
    demand: np.ndarray | None = None,
    mapping: MappingSpec | None = None,
    expected_git_sha: str | None = None,
    tol: float = 1e-5,
    reported_cost: float | None = None,
) -> dict[str, Any]:
    """One-shot entry point: parse ``.m`` source and verify a dispatch vector."""
    case = parse_pglib_m(m_path, expected_git_sha=expected_git_sha)
    return verify_dispatch(
        case,
        x=x,
        lam_g=lam_g,
        lam_x=lam_x,
        angle=angle,
        load_scale=load_scale,
        demand=demand,
        mapping=mapping,
        tol=tol,
        reported_cost=reported_cost,
    )


def run_negative_controls(
    case: SourceCase,
    *,
    x: np.ndarray,
    lam_g: np.ndarray,
    lam_x: np.ndarray,
    angle: np.ndarray | None = None,
    load_scale: float = 1.0,
    mapping: MappingSpec | None = None,
    tol: float = 1e-5,
) -> dict[str, dict[str, Any]]:
    """Apply adversarial primal, dual, demand, scaling, and ordering corruptions.

    Every applicable corruption MUST be rejected (``ok == False``). Raises
    ``AssertionError`` if any corruption slips through.
    """
    base = verify_dispatch(
        case,
        x=x,
        lam_g=lam_g,
        lam_x=lam_x,
        angle=angle,
        load_scale=load_scale,
        mapping=mapping,
        tol=tol,
    )
    if not base["ok"]:
        raise ValueError(f"Base point must pass before running negative controls: {base}")

    nb, ng, ne = case.nb, case.ng, case.ne
    m = mapping or MappingSpec()
    ang0 = np.zeros(ne, dtype=np.float64) if angle is None else np.asarray(angle, dtype=np.float64).copy()
    d0 = scale_demand(case, load_scale)
    # Put d0 into solver order if bus_ids mapping is set
    if m.bus_ids is not None:
        bus_perm = _invert_mapping_perm(case.bus_ids, m.bus_ids, "bus_ids")
        inv_bus = np.argsort(bus_perm)
        d0_solver = np.concatenate((d0[:nb][inv_bus], d0[nb:][inv_bus]))
        slack_solver = int(bus_perm[case.slack_idx])
    else:
        d0_solver = d0.copy()
        slack_solver = case.slack_idx

    results: dict[str, dict[str, Any]] = {}

    def _expect_reject(name: str, **kw):
        rep = verify_dispatch(case, tol=tol, **kw)
        if rep["ok"]:
            raise AssertionError(f"Negative control {name!r} was NOT rejected: {rep}")
        results[name] = rep

    # 1. Slack bus active power balance corruption
    d_bad = d0_solver.copy()
    d_bad[slack_solver] += 0.01
    _expect_reject("slack_demand", x=x, lam_g=lam_g, lam_x=lam_x, angle=ang0, load_scale=load_scale, demand=d_bad, mapping=m)

    # 2. Load scale mismatch (if total load nonzero)
    if np.max(np.abs(d0)) > 1e-4:
        _expect_reject("load_scale_mismatch", x=x, lam_g=lam_g, lam_x=lam_x, angle=ang0, load_scale=load_scale + 0.015, mapping=m)

    # 3. Non-positive voltage
    x_bad = np.array(x, dtype=np.float64, copy=True)
    x_bad[0] = 0.0
    _expect_reject("vm_nonpositive", x=x_bad, lam_g=lam_g, lam_x=lam_x, angle=ang0, load_scale=load_scale, mapping=m)

    # 4. Voltage box overrun
    x_bad = np.array(x, dtype=np.float64, copy=True)
    x_bad[0] = float(np.max(case.vm_max)) + 0.01
    _expect_reject("vm_box_overrun", x=x_bad, lam_g=lam_g, lam_x=lam_x, angle=ang0, load_scale=load_scale, mapping=m)

    # 5. Reference angle shift
    x_bad = np.array(x, dtype=np.float64, copy=True)
    x_bad[nb : 2 * nb] += 0.1
    _expect_reject("ref_angle_shift", x=x_bad, lam_g=lam_g, lam_x=lam_x, angle=ang0, load_scale=load_scale, mapping=m)

    # 6. Generator active box overrun
    x_bad = np.array(x, dtype=np.float64, copy=True)
    x_bad[2 * nb] = float(np.max(case.pg_max)) + 0.01
    _expect_reject("pg_box_overrun", x=x_bad, lam_g=lam_g, lam_x=lam_x, angle=ang0, load_scale=load_scale, mapping=m)

    # 7. Generator reactive box overrun
    x_bad = np.array(x, dtype=np.float64, copy=True)
    x_bad[2 * nb + ng] = float(np.min(case.qg_min)) - 0.01
    _expect_reject("qg_box_overrun", x=x_bad, lam_g=lam_g, lam_x=lam_x, angle=ang0, load_scale=load_scale, mapping=m)

    # 8. Negative thermal dual (to-end)
    if len(lam_g) > 2 * nb:
        lg_bad = np.array(lam_g, dtype=np.float64, copy=True)
        lg_bad[-1] = -0.01
        _expect_reject("thermal_dual_negative", x=x, lam_g=lg_bad, lam_x=lam_x, angle=ang0, load_scale=load_scale, mapping=m)

    # 9. Stationarity corruption via lam_p
    lg_bad = np.array(lam_g, dtype=np.float64, copy=True)
    lg_bad[0] += 0.01
    _expect_reject("stationarity_lam_p", x=x, lam_g=lg_bad, lam_x=lam_x, angle=ang0, load_scale=load_scale, mapping=m)

    # 10. Box complementarity / stationarity corruption on non-slack va
    lx_bad = np.array(lam_x, dtype=np.float64, copy=True)
    non_slack_idx = 0 if slack_solver != 0 else 1
    lx_bad[nb + non_slack_idx] += 1.0
    _expect_reject("box_dual_va", x=x, lam_g=lam_g, lam_x=lx_bad, angle=ang0, load_scale=load_scale, mapping=m)

    # 11. NaN injection
    lx_bad = np.array(lam_x, dtype=np.float64, copy=True)
    lx_bad[0] = np.nan
    _expect_reject("nonfinite_nan", x=x, lam_g=lam_g, lam_x=lx_bad, angle=ang0, load_scale=load_scale, mapping=m)

    # 12. Inactive angle multiplier
    ang_bad = ang0.copy()
    ang_bad[int(np.argmin(np.abs(ang_bad)))] += 0.1
    _expect_reject("angle_dual_inactive", x=x, lam_g=lam_g, lam_x=lam_x, angle=ang_bad, load_scale=load_scale, mapping=m)

    # 13 & 14. Active angle multiplier missing / sign-reversed (when active)
    if np.max(np.abs(ang0)) >= 1e-4:
        _expect_reject("angle_dual_missing", x=x, lam_g=lam_g, lam_x=lam_x, angle=np.zeros_like(ang0), load_scale=load_scale, mapping=m)
        _expect_reject("angle_dual_reversed", x=x, lam_g=lam_g, lam_x=lam_x, angle=-ang0, load_scale=load_scale, mapping=m)

    # 15. Cost scale corruption (2x wrong cost_scale)
    if np.max(np.abs(case.c1_pu)) > 0 or np.max(np.abs(case.c2_pu)) > 0:
        m_bad_cs = MappingSpec(
            bus_ids=m.bus_ids,
            gen_source_rows=m.gen_source_rows,
            branch_source_rows=m.branch_source_rows,
            cost_scale=2.0 * (m.cost_scale or case.cost_scale),
            has_rate_mask=m.has_rate_mask,
            va_box_pi=m.va_box_pi,
        )
        _expect_reject("wrong_cost_scale", x=x, lam_g=lam_g, lam_x=lam_x, angle=ang0, load_scale=load_scale, mapping=m_bad_cs)

    # 16. Reported cost mismatch (> 0.01%)
    bad_cost = base["cost"] * 1.001 + (1.0 if abs(base["cost"]) < 1e-3 else 0.0)
    _expect_reject("reported_cost_mismatch", x=x, lam_g=lam_g, lam_x=lam_x, angle=ang0, load_scale=load_scale, mapping=m, reported_cost=bad_cost)

    return results
