#!/usr/bin/env python3
"""
sample_min_trunc_parallel.py (Corrected)
────────────────────────────
Loads the transpiled circuit, the generated MPS, and the separate,
reliable layout dictionary to correctly remap bitstrings.
"""
import os, re, time, pickle
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from qiskit import QuantumCircuit, transpile,qpy
from qiskit_aer import AerSimulator

# ───────────── USER SETTINGS ─────────────
CIRCS_DIR = Path("/home/mabarroca/lithium_surface_reactions/SQD_files/full/mps_sampling/circs")
BASE_MPS = Path("/home/mabarroca/lithium_surface_reactions/SQD_files/full/mps_sampling/mps")
COUNTS   = Path("/home/mabarroca/lithium_surface_reactions/SQD_files/full/mps_sampling/counts")
SHOTS          = 500_000
AER_TRUNC_THR  = 1e-8
MAX_WORKERS    = 19
# ─────────────────────────────────────────

def remap_counts(counts: dict, layout_dict: dict, num_qubits: int) -> dict:
    """
    Remaps measurement counts using a provided {logical: physical} layout dictionary.
    """
    if not layout_dict:
        return counts

    remapped_counts = {}
    for physical_bitstring, count in counts.items():
        logical_list = ['0'] * num_qubits
        for logical_idx, physical_idx in layout_dict.items():
            # The bit from physical position `physical_idx` goes to logical position `logical_idx`.
            # Qiskit bitstrings are little-endian indexed from the right.
            # The string character for physical_idx is at (num_qubits - 1 - physical_idx).
            physical_bit_value = physical_bitstring[num_qubits - 1 - physical_idx]
            logical_list[logical_idx] = physical_bit_value

        logical_bitstring = "".join(reversed(logical_list))
        remapped_counts[logical_bitstring] = remapped_counts.get(logical_bitstring, 0) + count


    return remapped_counts


def pick_min_trunc(depth_dir: Path):
    mps_file = depth_dir / f"{AER_TRUNC_THR}.pkl"
    if mps_file.exists():
        return (f"{AER_TRUNC_THR}", mps_file)
    return None


def work(args):
    """Run in each process."""
    n_orb, depth, trunc, mps_path, layout_path = args

    shots_dir = COUNTS / f"shots_{SHOTS}" / f"{n_orb}o" / f"act_space_7/depth_{depth}"
    shots_dir.mkdir(parents=True, exist_ok=True)
    raw_fn  = shots_dir / f"trunc_{trunc}_raw.pkl"
    orig_fn = shots_dir / f"trunc_{trunc}_orig.pkl"
    if False: #raw_fn.exists() and orig_fn.exists():
        return f"{n_orb}o depth {depth}: cached, skipped"

    mps = pickle.load(open(mps_path, "rb"))
    layout_dict = pickle.load(open(layout_path, "rb"))
    n_qubits = int(n_orb * 2)

    sim = AerSimulator(method="matrix_product_state",
                       matrix_product_state_truncation_threshold=AER_TRUNC_THR)
    meas_qc = QuantumCircuit(n_qubits)
    meas_qc.set_matrix_product_state(state=(mps.gamma,mps.lamb))

    meas_qc = QuantumCircuit.from_instructions(meas_qc)
    meas_qc = transpile(meas_qc,sim,approximation_degree=1,seed_transpiler=53)
    meas_qc.measure_all()

    t0 = time.time()
    counts = sim.run(meas_qc, shots=SHOTS).result().get_counts(0)
    dt = time.time() - t0

    logical_counts = remap_counts(counts, layout_dict, n_qubits)

    pickle.dump(counts,         raw_fn.open("wb"))
    pickle.dump(logical_counts, orig_fn.open("wb"))

    return f"{n_orb}o depth {depth}: done ({dt:.1f}s)"

def gather_tasks():
    """Yield tuples for the worker."""
    for orb_dir in sorted(BASE_MPS.glob("*o")):
        n_orb = int(re.match(r"(\d+)o", orb_dir.name).group(1))
        # The layout file is saved in the main CIRCS_DIR by the first script
        layout_path = CIRCS_DIR / f"full_7_{n_orb}o_layout.pkl"
        if not layout_path.exists():
            continue

        for depth_dir in sorted(orb_dir.glob("act_space_7/depth_*")):
            depth = int(depth_dir.name.split("_")[1])
            picked = pick_min_trunc(depth_dir)
            if picked is None:
                continue
            trunc, mps_path = picked
            yield (n_orb, depth, trunc, mps_path, layout_path)


# === MAIN FUNCTION (RESTORED) ===
def main():
    """Gathers all tasks and executes them in a parallel process pool."""
    tasks = list(gather_tasks())
    print(f"Submitting {len(tasks)} sampling jobs "
          f"({MAX_WORKERS} workers, {SHOTS:_} shots each)…\n",
          tasks
          )

    start_time = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as pool:
        # Create a dictionary to map futures to their tasks for logging
        future_to_task = {pool.submit(work, t): t for t in tasks}
        for future in as_completed(future_to_task):
            try:
                result = future.result()
                print(result, flush=True)
            except Exception as exc:
                task_info = future_to_task[future]
                print(f"Task {task_info} generated an exception: {exc}")

    print(f"\n✓ All jobs finished in {time.time() - start_time:.1f}s")


if __name__ == "__main__":
    main()