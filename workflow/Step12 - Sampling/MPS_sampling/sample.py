#!/usr/bin/env python3
"""
sample_min_trunc_parallel.py
────────────────────────────
Parallel version: one process per (N_orb, depth) pair, sampling only the
smallest-truncation MPS in that folder.

Output layout (unchanged):
  counts/shots_<SHOTS>/<N>o/depth_<d>/trunc_<min>_{raw|orig}.pkl
"""

import os, re, time, pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

# ───────────── USER SETTINGS ─────────────
BASE_MPS = Path(
    "/home/mabarroca/lithium_surface_reactions/SQD_files/full/mps_sampling/mps"
)
COUNTS   = Path(
    "/home/mabarroca/lithium_surface_reactions/SQD_files/full/mps_sampling/counts"
)
SHOTS          = 500_000
AER_TRUNC_THR  = 1e-9
MAX_WORKERS    = 19   # tweak here
# ─────────────────────────────────────────

def pick_min_trunc(depth_dir: Path):
    best = None
    for p in depth_dir.glob("*.pkl"):
        try:
            t = float(p.stem)
        except ValueError:
            continue
        if best is None or t < best[0]:
            best = (t, p)
    return best


def work(args):
    """Run in each process."""
    n_orb, depth, trunc, mps_path, circ_file = args

    # 1) fast skip if output exists (double-check inside worker)
    shots_dir = COUNTS / f"shots_{SHOTS}" / f"{n_orb}o" / f"depth_{depth}"
    shots_dir.mkdir(parents=True, exist_ok=True)
    raw_fn  = shots_dir / f"trunc_{trunc}_raw.pkl"
    orig_fn = shots_dir / f"trunc_{trunc}_orig.pkl"
    if raw_fn.exists() and orig_fn.exists():
        return f"{n_orb}o depth {depth}: cached, skipped"

    # 2) load items
    circ = pickle.load(open(circ_file, "rb"))
    try:
        layout_bits = circ.layout.initial_layout.get_virtual_bits()
        lmap = {q._index: pos for q, pos in layout_bits.items()}
    except AttributeError:
        lmap = {}
    n_qubits = circ.num_qubits
    if not lmap:
        lmap = {i: i for i in range(n_qubits)}
    else:
        for i in range(n_qubits):
            lmap.setdefault(i, i)

    mps = pickle.load(open(mps_path, "rb"))

    # 3) build sim + circuit
    sim = AerSimulator(method="matrix_product_state",
                       matrix_product_state_truncation_threshold=AER_TRUNC_THR)
    qc = QuantumCircuit(n_qubits, n_qubits)
    qc.set_matrix_product_state(mps)
    qc.measure_all()
    qc = transpile(qc, sim)

    # 4) run shots
    t0 = time.time()
    counts = sim.run(qc, shots=SHOTS).result().get_counts(0)
    dt = time.time() - t0

    # 5) reorder
    reordered, sep = {}, n_qubits
    for bits, reps in counts.items():
        out = ["0"] * (2 * n_qubits)
        out[sep] = " "
        for i in range(n_qubits):
            out[lmap[i]] = bits[i]
        reordered["".join(out)] = reps

    # 6) save
    pickle.dump(counts,   raw_fn.open("wb"))
    pickle.dump(reordered,orig_fn.open("wb"))

    return f"{n_orb}o depth {depth}: done ({dt:.1f}s, χ_max={max(len(v) for v in mps[1])})"


def gather_tasks():
    """Yield tuples for the worker."""
    for orb_dir in sorted(BASE_MPS.glob("*o")):
        n_orb = int(re.match(r"(\d+)o", orb_dir.name).group(1))
        for depth_dir in sorted(orb_dir.glob("depth_*")):
            depth = int(depth_dir.name.split("_")[1])
            picked = pick_min_trunc(depth_dir)
            if picked is None:
                continue
            trunc, mps_path = picked
            circ_file = orb_dir / f"circ_transpiled_depth_{depth}.pkl"
            if circ_file.exists():
                yield (n_orb, depth, trunc, mps_path, circ_file)


def main():
    tasks = list(gather_tasks())
    print(f"Submitting {len(tasks)} sampling jobs "
          f"({MAX_WORKERS} workers, {SHOTS:_} shots each)…\n")

    start = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(work, t): t for t in tasks}
        for fut in as_completed(futures):
            print(fut.result(), flush=True)

    print(f"\n✓ all jobs finished in {time.time()-start:.1f}s")


if __name__ == "__main__":
    main()