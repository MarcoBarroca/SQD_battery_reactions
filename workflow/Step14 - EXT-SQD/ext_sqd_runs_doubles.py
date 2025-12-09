#!/usr/bin/env python3
"""
run_ext_sqd_all.py  ─  **Ext‑SQD with the Dice solver**
======================================================
*   Launches one Ray task **per orbital count**.
*   Each orbital task reserves **32 CPUs** (you asked Dice to run with
    `mpirun -n 32`).  Internally it chops those 32 CPUs into *one‑CPU
    bundles* and fires as many batches as you request (`NUM_BATCHES`).
*   **Checkpointing** happens *after* **every iteration**, not after
    each batch.  The helper `save_batch_checkpoint()` is copied verbatim
    from your last working version.  When the iteration’s batches finish
    we merge results, write a single ckpt flush, then move on.
*   A *final* HDF5 dump (with CI‑coeffs & addresses) matches the layout
    you specified.
*   Orbital jobs are queued **sequentially but overlap naturally**: up
    to ⌊TotalCPUs / 32⌋ orbitals can run concurrently, but a *new* one
    is only scheduled when resources free up.

Launch example
--------------
```bash
nohup python -u run_ext_sqd_all.py --orbs 14 12 10 8 6 > ext_sqd.log 2>&1 &
```
You’ll see at most 6 parallel Dice ranks per node (3 × 32‑core nodes ⇒
192 CPUs ⇒ 192/32 = 6 orbitals at once).
"""

# ────────────────────────── std‑lib / Ray ───────────────────────────
import argparse, os, re, pickle, time, socket, tempfile, random
from pathlib import Path
import ray
from ray.util.placement_group import placement_group
import numpy as np

# ──────────────── USER SETTINGS (please edit) ──────────────────────
BATCH_CPUS          = 32          # Dice MPI ranks per batch
NUM_BATCHES         = 1           # we run exactly one batch per orbital
ITERATIONS          = 1
SAMPLES_PER_BATCH   = 600
# --- rank–dependent importance thresholds ------------------------
# singles keep almost everything …
THR_SINGLE          = 1e-2        # |c| for 1-fold excitations
# … doubles need to be noticeably larger
THR_DOUBLE          = 1e+2       # |c| for 2-fold excitations
SHOTS_IN_COUNTS     = 500_000     # unused here but kept for symmetry

DELAY_MIN           = 5
DELAY_MAX           = 10         # seconds between orbital submissions

SCRATCH      = Path("/home/mabarroca/lithium_surface_reactions/Hams")
REAC_BASE    = Path("/media/storage/mabarroca/SQD_files/full/SQD_runs")
RESULT_BASE  = Path("/media/storage/mabarroca/SQD_files/full/EXT-SQD_runs")

TMP_DIR      = Path("/media/storage/mabarroca/tmp")
PYSCF_TMP    = TMP_DIR / "pyscf"

ENV = {
    # existing temp variables
    "TMPDIR":       str(TMP_DIR),
    "TEMP":         str(TMP_DIR),
    "TMP":          str(TMP_DIR),
    "PYSCF_TMPDIR": str(PYSCF_TMP),
    "JAX_PLATFORMS": "cpu",
}
# ────────────────────────────────────────────────────────────────────

# Ensure temp envs early
os.environ.update(ENV)
from pyscf import lib
lib.param.TMPDIR = str(PYSCF_TMP)

# ╭────────────────── helpers to discover orbitals ─────────────────╮
def discover_orbitals() -> list[int]:
    """Return all <n> for which REAC_BASE/<n>o/hw_aachen_9e-3_dice.h5 exists."""
    orbs = []
    for h5 in REAC_BASE.glob("*o/gef_hw_marrakesh_dice_7.h5"):     # <- the whole pattern here
        try:
            orbs.append(int(h5.parent.name[:-1]))   # strip trailing “o”
        except ValueError:
            pass                                    # skip odd dir names
    return sorted(orbs)



def load_final_results(final_file):
    """
    Load data from the final HDF5 file.
    
    Args:
        final_file (str): Path to the HDF5 file.
    
    Returns:
        tuple: (e_hist, s_hist, occupancy_hist, final_data)
    """
    import h5py
    
    if not os.path.exists(final_file):
        raise FileNotFoundError("Final results file not found.")

    with h5py.File(final_file, 'r') as f:
        e_hist = f['e_hist'][:]
        occupancy_hist = f['occ_hist'][:]

        final_data = {}
        if 'final_iteration_data' in f:
            grp = f['final_iteration_data']
            # Identify batches
            batches = set()
            for key in grp.keys():
                if 'batch_' in key:
                    try:
                        batch_num = int(key.split('_')[-1])
                        batches.add(batch_num)
                    except ValueError:
                        print(f"Unexpected batch key format: {key}")
            batches = sorted(batches)

            for b in batches:
                final_data[b] = {}
                ci_key = f'ci_coeffs_batch_{b}'
                alpha_key = f'addresses_alpha_batch_{b}'
                beta_key = f'addresses_beta_batch_{b}'

                final_data[b]['ci_coeffs'] = grp[ci_key][:] if ci_key in grp else None
                final_data[b]['addresses_alpha'] = grp[alpha_key][:] if alpha_key in grp else None
                final_data[b]['addresses_beta'] = grp[beta_key][:] if beta_key in grp else None

    return e_hist, occupancy_hist, final_data

def filter_configurations(ci_coeffs, threshold):
    """
    Filter configurations where |ci_coeffs| >= threshold.
    
    Args:
        ci_coeffs (np.ndarray): 2D array of CI coefficients.
        threshold (float): Threshold value.
    
    Returns:
        tuple: (filtered_configurations_idx, filtered_coeffs)
    """
    # Apply threshold
    mask = np.abs(ci_coeffs) >= threshold
    i_indices, j_indices = np.nonzero(mask)

    # Stack the passing indices into a configuration array
    filtered_configurations_idx = np.stack((i_indices, j_indices), axis=-1)  # shape (N, 2)

    # Extract corresponding coefficients
    filtered_coeffs = ci_coeffs[i_indices, j_indices]

    return filtered_configurations_idx, filtered_coeffs

def ci_strs_to_bitstring(ci_str: int, num_orbitals: int) -> np.ndarray:
    """
    Convert an integer CI string (address) back into a bit pattern.
    
    Args:
        ci_str (int): Integer representation of the CI string.
        num_orbitals (int): Number of spatial orbitals.
    
    Returns:
        np.ndarray: Array of bits (0 or 1).
    """
    bits = np.zeros(num_orbitals, dtype=int)
    for i in range(num_orbitals):
        bit = (ci_str >> (num_orbitals - 1 - i)) & 1
        bits[i] = bit
    return bits

def build_bitstring_matrix_and_probs(merged_configs, num_orbitals, *,
                                     return_coeffs=False):
    """
    Build the bitstring_matrix and probs_array from merged configurations.
    
    Args:
        merged_configs (dict): Dictionary with keys as (alpha_addr, beta_addr) tuples and values as summed coefficients.
        num_orbitals (int): Number of spatial orbitals.
    
    Returns:
        tuple: (bitstring_matrix, probs_array)
    """
    unique_configs = list(merged_configs.keys())
    unique_coeffs = np.array([merged_configs[k] for k in unique_configs])

    # Convert to bitstrings
    bitstring_matrix = []
    for alpha_addr, beta_addr in unique_configs:
        alpha_bits = ci_strs_to_bitstring(alpha_addr, num_orbitals)
        beta_bits  = ci_strs_to_bitstring(beta_addr, num_orbitals)
        bitstring = np.concatenate([alpha_bits, beta_bits])
        bitstring_matrix.append(bitstring)

    bitstring_matrix = np.array(bitstring_matrix, dtype=bool)

    # Build probs_array from |coeffs|^2 and normalize
    probs_array = np.abs(unique_coeffs)**2
    norm = probs_array.sum()
    if norm > 1e-15:
        probs_array /= norm

    return (bitstring_matrix, probs_array, unique_coeffs) \
           if return_coeffs else \
           (bitstring_matrix, probs_array)

def create_transitions_doubles_within_same_spin(norb):
    """
    Create all possible double excitation transitions within the same spin sector (alpha or beta).

    Each double excitation involves two creation ('+') and two annihilation ('-') operators
    on distinct spin orbitals within the same spin sector.

    Args:
        norb (int): Number of spatial orbitals.

    Returns:
        np.ndarray: Array of transitions, each transition is a list of 'I', '+', '-'.
    """
    from itertools import combinations
    
    transitions_doubles_within = []
    
    # Define spin sectors
    spin_up_orbitals = list(range(norb))
    spin_down_orbitals = list(range(norb, 2 * norb))
    
    for spin_orbitals in [spin_up_orbitals, spin_down_orbitals]:
        # Generate all unique pairs for annihilation
        annihilation_pairs = list(combinations(spin_orbitals, 2))
        
        # Generate all unique pairs for creation
        creation_pairs = list(combinations(spin_orbitals, 2))
        
        for remove_pair in annihilation_pairs:
            for add_pair in creation_pairs:
                # Ensure that removal and addition spin orbitals are distinct
                if set(remove_pair).isdisjoint(set(add_pair)):
                    transition = ['I'] * (2 * norb)
                    transition[remove_pair[0]] = '-'
                    transition[remove_pair[1]] = '-'
                    transition[add_pair[0]] = '+'
                    transition[add_pair[1]] = '+'
                    transitions_doubles_within.append(transition)
    
    transitions_doubles_within = np.array(transitions_doubles_within, dtype='<U1')
    return transitions_doubles_within

def create_transitions_doubles_across_spin(norb):
    """
    Create all possible double excitation transitions across spin sectors (alpha and beta).

    Each double excitation involves one creation ('+') and one annihilation ('-') operator
    in the alpha spin sector and one creation ('+') and one annihilation ('-') operator
    in the beta spin sector.

    Args:
        norb (int): Number of spatial orbitals.

    Returns:
        np.ndarray: Array of transitions, each transition is a list of 'I', '+', '-'.
    """
    from itertools import combinations
    transitions_doubles_across = []
    
    # Define spin sectors
    spin_up_orbitals = list(range(norb))
    spin_down_orbitals = list(range(norb, 2 * norb))
    
    # Generate all single excitations in alpha
    single_exc_alpha = list(combinations(spin_up_orbitals, 2))
    
    # Generate all single excitations in beta
    single_exc_beta = list(combinations(spin_down_orbitals, 2))
    
    for exc_alpha in single_exc_alpha:
        for exc_beta in single_exc_beta:
            # Each excitation in alpha can be i->j or j->i
            # Similarly for beta
            for direction_alpha in [(exc_alpha[0], exc_alpha[1]), (exc_alpha[1], exc_alpha[0])]:
                for direction_beta in [(exc_beta[0], exc_beta[1]), (exc_beta[1], exc_beta[0])]:
                    transition = ['I'] * (2 * norb)
                    # Apply alpha excitation
                    transition[direction_alpha[0]] = '+'
                    transition[direction_alpha[1]] = '-'
                    # Apply beta excitation
                    transition[direction_beta[0]] = '+'
                    transition[direction_beta[1]] = '-'
                    transitions_doubles_across.append(transition)
    
    transitions_doubles_across = np.array(transitions_doubles_across, dtype='<U1')
    return transitions_doubles_across

def create_all_double_transitions(norb):
    """
    Create all possible double excitation transitions, both within the same spin sector
    and across spin sectors.

    Args:
        norb (int): Number of spatial orbitals.

    Returns:
        np.ndarray: Combined array of double excitation transitions.
    """
    transitions_within = create_transitions_doubles_within_same_spin(norb)
    transitions_across = create_transitions_doubles_across_spin(norb)
    transitions_combined = np.vstack([transitions_within, transitions_across])
    return transitions_combined

def create_transitions_single(norb):
    """
    Create all possible single excitation transitions.

    Each single excitation involves one creation ('+') and one annihilation ('-') operator.

    Args:
        norb (int): Number of spatial orbitals.

    Returns:
        np.ndarray: Array of transitions, each transition is a list of 'I', '+', '-'.
    """
    from itertools import combinations
    transitions_single = []

    # Spin-Up Excitations
    for i, j in combinations(range(norb), 2):
        # Excite from j to i
        transition = ['I'] * (2 * norb)
        transition[i] = '+'
        transition[j] = '-'
        transitions_single.append(transition)

        # Excite from i to j
        transition = ['I'] * (2 * norb)
        transition[i] = '-'
        transition[j] = '+'
        transitions_single.append(transition)

    # Spin-Down Excitations
    for i, j in combinations(range(norb, 2 * norb), 2):
        # Excite from j to i
        transition = ['I'] * (2 * norb)
        transition[i] = '+'
        transition[j] = '-'
        transitions_single.append(transition)

        # Excite from i to j
        transition = ['I'] * (2 * norb)
        transition[i] = '-'
        transition[j] = '+'
        transitions_single.append(transition)

    transitions_single = np.array(transitions_single, dtype='<U1')
    return transitions_single

def create_transitions_doubles_and_singles(norb):
    """
    Create all possible single, double, and identity excitation transitions.

    Args:
        norb (int): Number of spatial orbitals.

    Returns:
        np.ndarray: Combined array of single, double, and identity transitions.
    """
    transitions_single = create_transitions_single(norb)
    transitions_doubles = create_all_double_transitions(norb)
    
    # Create the identity transition
    identity_transition = np.array([['I'] * (2 * norb)], dtype='<U1')
    
    # Combine all transitions
    transitions_combined = np.vstack([transitions_single, transitions_doubles, identity_transition])
    return transitions_combined

# ╰─────────────────────────────────────────────────────────────────╯


# ╭──────────────────── Dice batch executor (32 CPUs) ──────────────╮
@ray.remote(num_cpus=BATCH_CPUS)  # each batch uses MPI via subprocess, reserve 1 core for driver
def dice_batch(batch, hcore, eri, nuc_e, tmp_dir,
               high_parent_set, trans_singles, trans_doubles):
    """Expand each determinant rank-selectively, then solve with Dice."""
    import numpy as np, os, socket
    from qiskit_addon_sqd.fermion import (
        enlarge_batch_from_transitions,
        bitstring_matrix_to_ci_strs,
    )
    from qiskit_addon_dice_solver import solve_fermion

    os.environ.update(TMPDIR=str(tmp_dir), TEMP=str(tmp_dir), TMP=str(tmp_dir))

    expanded_rows = []
    for row in batch:                   # row = 1-D bool array
        key  = tuple(row)
        trans = trans_doubles if key in high_parent_set else trans_singles
        enlarged = enlarge_batch_from_transitions(row[None, :], trans)
        expanded_rows.append(enlarged)

    full_batch = np.unique(np.vstack(expanded_rows), axis=0)

    addrs = bitstring_matrix_to_ci_strs(full_batch, open_shell=False)
    print(f"[{socket.gethostname()}] Dice sub-space dim = "
          f"{len(addrs[0]) * len(addrs[1])}", flush=True)

    energy, state, occs = solve_fermion(
        full_batch, hcore, eri,
        mpirun_options=["-n", str(BATCH_CPUS)],
        temp_dir=str(tmp_dir),
    )
    energy += nuc_e
    occ_vec = np.concatenate([occs[0], occs[1]])
    return energy, occ_vec, state.amplitudes, [state.ci_strs_a, state.ci_strs_b]
# ╰─────────────────────────────────────────────────────────────────╯

# ╭────────────────── per‑orbital SQD / checkpoint task ────────────╮
@ray.remote(num_cpus=0)  # orchestration only, no heavy CPU
def run_ext_sqd_for_orbital(n_orb: int, pg: placement_group):
    import numpy as np, h5py, hickle, os, json
    from pyscf import gto, scf
    
    from qiskit_addon_sqd.configuration_recovery import recover_configurations
    from qiskit_addon_sqd.subsampling import postselect_and_subsample
    from qiskit_addon_sqd.fermion import flip_orbital_occupancies
    
    from qiskit_nature.second_q.operators.tensor_ordering import to_physicist_ordering
    # 1) Hamiltonian ---------------------------------------------
    hf = SCRATCH / f"Li_full/gth-dzv_dft_k0_HFtrans_7_NO_{n_orb}.h5"
    if not hf.exists():
        return f"{n_orb}o SKIPPED (no integrals)"
    ints = hickle.load(hf)
    h1     = ints['h1']
    h2     = ints['h2']
    E0     = ints['h0']
    na     = ints['na']
    nb     = ints['nb']
    nelec  = na+nb
    norb   = ints['no']
    h2_exp = np.einsum('gpr,gqs->prqs',h2[0][0],h2[0][0])
    h2_exp = to_physicist_ordering(h2_exp)
    
    n     = ints['no']
    na,nb = ints['na'],ints['nb']

    mol               = gto.M(verbose=2)
    mol.nelectron     = na+nb
    mol.spin          = na-nb
    mol.norb          = n
    mol.incore_anyway = True
    mol.nao_nr        = lambda *args : n
    mol.energy_nuc    = lambda *args : ints['h0']
    
    if(na==nb):
        mf            = scf.RHF(mol)
        mf.get_hcore  = lambda *args: ints['h1'][0,:,:]
        mf.get_ovlp   = lambda *args: np.eye(n)
        mf._eri       = np.einsum('gpr,gqs->prqs',ints['h2'][0][0],ints['h2'][0][0])
        rho           = np.zeros((n,n))
        for i in range(na): rho[i,i] += 1.0
        for i in range(nb): rho[i,i] += 1.0
    else:
        mf            = scf.ROHF(mol)
        mf.get_hcore  = lambda *args: ints['h1'][0,:,:]
        mf.get_ovlp   = lambda *args: np.eye(n)
        mf._eri       = np.einsum('gpr,gqs->prqs',ints['h2'][0][0],ints['h2'][0][0])
        rho           = np.zeros((2,n,n))
        for i in range(na): rho[0,i,i] += 1.0
        for i in range(nb): rho[1,i,i] += 1.0
    E0 = mf.kernel(rho)
    if(not mf.converged):
        mf = scf.newton(mf)
        E0 = mf.kernel(mf.make_rdm1())

    hcore = mf.get_hcore()
    eri = mf._eri
    nuc_e = mf.mol.energy_nuc()
    
    print(f"[{n}o]: Loaded Ham")

    # 2) Load previous SQD results & build merged batch ----------
    sqd_final = REAC_BASE / f"{n_orb}o/gef_hw_marrakesh_dice_7.h5"
    if not sqd_final.exists():
        return f"{n_orb}o SKIPPED (missing Dice‑SQD results)"

    sqd_e_hist, sqd_occ_hist, final_data = load_final_results(sqd_final)
    
    # Determine overall norb, n_elec_a, n_elec_b, Might be unnecessary if these are already known.
    # Assume that all batches have the same number of orbitals and electrons
    # Use the first batch with data as representative
    representative_batch = None
    for b in sorted(final_data.keys()):
        if final_data[b]['addresses_alpha'] is not None and final_data[b]['addresses_beta'] is not None:
            representative_batch = b
            break

    if representative_batch is None:
        raise ValueError("No valid batches with addresses found.")

    addresses_alpha_rep = final_data[representative_batch]['addresses_alpha']
    addresses_beta_rep = final_data[representative_batch]['addresses_beta']

    # Determine number of orbitals
    max_address = 0
    if len(addresses_alpha_rep) > 0:
        max_address = max(max_address, addresses_alpha_rep.max())
    if len(addresses_beta_rep) > 0:
        max_address = max(max_address, addresses_beta_rep.max())

    if max_address == 0:
        norb = 1
    else:
        norb = int(max_address).bit_length()

    # Count alpha electrons
    if len(addresses_alpha_rep) > 0:
        rep_alpha = int(addresses_alpha_rep[0])
        n_elec_a = sum(((rep_alpha >> i) & 1) for i in range(norb))
    else:
        n_elec_a = 0

    # Count beta electrons
    if len(addresses_beta_rep) > 0:
        rep_beta = int(addresses_beta_rep[0])
        n_elec_b = sum(((rep_beta >> i) & 1) for i in range(norb))
    else:
        n_elec_b = 0

    print("Number of orbitals:", norb)
    print("Number of alpha electrons:", n_elec_a)
    print("Number of beta electrons:", n_elec_b)

    # bitstring matrix & probs
    # Initialize a dictionary to hold merged configurations
    merged_configs = {}

    # Iterate over all batches
    for batch in sorted(final_data.keys()):
        ci_coeffs = final_data[batch]['ci_coeffs']
        addresses_alpha = final_data[batch]['addresses_alpha']
        addresses_beta = final_data[batch]['addresses_beta']

        if ci_coeffs is None or addresses_alpha is None or addresses_beta is None:
            print(f"Skipping batch {batch} due to missing data.")
            continue

        # Ensure that the current batch has the same number of orbitals
        current_max_address = 0
        if len(addresses_alpha) > 0:
            current_max_address = max(current_max_address, addresses_alpha.max())
        if len(addresses_beta) > 0:
            current_max_address = max(current_max_address, addresses_beta.max())
        
        current_norb = int(current_max_address).bit_length() if current_max_address > 0 else 1
        if current_norb != norb:
            print(f"Batch {batch} has a different number of orbitals ({current_norb}) than expected ({norb}). Skipping.")
            continue

        # Filter configurations in the current batch
        filtered_configurations_idx, filtered_coeffs = filter_configurations(ci_coeffs, THR_SINGLE)

        # Iterate over each passing (i, j) pair
        for (i, j), coeff in zip(filtered_configurations_idx, filtered_coeffs):
            alpha_addr = addresses_alpha[i]
            beta_addr  = addresses_beta[j]
            key = (alpha_addr, beta_addr)

            if key in merged_configs:
                merged_configs[key] += coeff
            else:
                merged_configs[key] = coeff

    print(f"Total unique configurations after merging all batches: {len(merged_configs)}")
    
    bitstring_matrix, probs_arr,coeff_arr = build_bitstring_matrix_and_probs(merged_configs, norb,return_coeffs=True)

    print("Final bitstring_matrix shape:", bitstring_matrix.shape)
    print("Final probs_array shape:", probs_arr.shape)
    print("Sum of probs_array:", probs_arr.sum())
    
    # mask of determinants whose |c| is above THR_DOUBLE
    high_mask         = np.abs(coeff_arr) >= THR_DOUBLE
    high_parent_set   = {tuple(bs) for bs in bitstring_matrix[high_mask]}
    print(f"[{n_orb}o] parents: {len(bitstring_matrix)}  "
        f"(high: {len(high_parent_set)})")
    
    # Build transition‑enlarged batch (singles + I)
    IDENTITY  = np.array([['I'] * (2 * norb)], dtype='<U1')
    SINGLES   = create_transitions_single(norb)
    DOUBLES   = create_all_double_transitions(norb)

    TRANS_SINGLES = np.vstack([SINGLES, IDENTITY])
    TRANS_DOUBLES = np.vstack([SINGLES, DOUBLES, IDENTITY])

    # 3) checkpoint book‑keeping --------------------------------
    ckpt_file = RESULT_BASE / f"{n_orb}o/gef_hw_marrakesh_ckpt_ext_dice_7_doubles.h5"
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)

   # checkpoint ─ store avg_occ but leave coeffs handling untouched
    def save_batch_checkpoint(iteration: int,
                          e_tmp: np.ndarray,
                          occs_tmp: np.ndarray,
                          occ_avg: np.ndarray,
                          checkpoint_file: str):
        """
        Append this iteration’s data to checkpoint_file:

        • e_tmp    : shape (NUM_BATCHES,)      – energy per batch
        • occs_tmp : shape (NUM_BATCHES, 2*n)  – occupancy per batch
        • occ_avg  : shape (2*n,)              – average occupancy over successful batches

        The HDF5 structure becomes:

        iter_<iteration>/
            e_hist    (NUM_BATCHES,)
            occ_hist  (NUM_BATCHES, 2*n)
            avg_occ   (2*n,)

        Subsequent calls for the same iteration will skip already‐written datasets.
        """
        import h5py

        with h5py.File(checkpoint_file, "a") as f:
            grp = f.require_group(f"iter_{iteration}".format(iteration))

            # energies
            if "e_hist" not in grp:
                grp.create_dataset("e_hist",   data=e_tmp)

            # per-batch occupancies
            if "occ_hist" not in grp:
                grp.create_dataset("occ_hist", data=occs_tmp)

            # iteration-average occupancy
            if "avg_occ" not in grp:
                grp.create_dataset("avg_occ",  data=occ_avg)
                
    # ── Resume logic ──────────────────────────────────────
    first_iter = 0
    occupancies_bitwise = None  # will be set from the last avg_occ
    
    e_hist      = np.zeros((ITERATIONS, NUM_BATCHES))
    occ_hist    = np.zeros((ITERATIONS, 2*norb))

    if ckpt_file.exists():
        with h5py.File(ckpt_file, "r") as f:
            # iterate over completed iterations in order
            while f"iter_{first_iter}" in f:
                grp = f[f"iter_{first_iter}"]
                # load the energies and the iteration-average occupancy
                e_hist[first_iter]   = grp["e_hist"][:]      # shape (NUM_BATCHES,)
                occ_hist[first_iter] = grp["avg_occ"][:]     # shape (2*n)
                first_iter += 1

            # if we found at least one completed iteration, recover occupancies
            if first_iter > 0:
                last_iter = first_iter - 1
                avg_occ   = occ_hist[last_iter]
                occupancies_bitwise = flip_orbital_occupancies(avg_occ)

    # if all iterations already done, exit early
    if first_iter >= ITERATIONS:
        return f"{n_orb}o ✓ (already done)"

    # 4) main iterations ----------------------------------------
    coeff_final = {}

    for it in range(first_iter, ITERATIONS):
        if occupancies_bitwise is None:
            bs_tmp, pr_tmp = bitstring_matrix, probs_arr
        else:
            bs_tmp, pr_tmp = recover_configurations(
                bitstring_matrix, probs_arr, occupancies_bitwise,
                na, nb, 469420)

        batches = postselect_and_subsample(
            bs_tmp, pr_tmp,
            hamming_right=na, hamming_left=nb,
            samples_per_batch=SAMPLES_PER_BATCH,
            num_batches=NUM_BATCHES, rand_seed=469420)

        # placement‑group for this orbital (32 CPUs) split into 1‑CPU bundles
        # pg = placement_group([{"CPU":1}]*BATCH_CPUS, strategy="PACK")
        # ray.get(pg.ready())

        refs = []
        for b in range(NUM_BATCHES):
            ref = dice_batch.options(
                    placement_group=pg,
                placement_group_bundle_index=-1,
                  ).remote(batches[b], hcore, eri, nuc_e, TMP_DIR,                  # old
              high_parent_set,
              TRANS_SINGLES,
              TRANS_DOUBLES)
            refs.append((b, ref))
            time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))
        e_tmp   = np.zeros(NUM_BATCHES)
        occ_tmp = np.zeros((NUM_BATCHES, 2*norb))
        sum_occ = np.zeros(occ_tmp.shape[1], dtype=float)
        coeffs  = {}
        successful_batches = 0
        for b, r in refs:
            try:
                e, oc, amp, addr = ray.get(r)
                e_tmp[b]   = e
                occ_tmp[b] = oc
                sum_occ   += oc 
                coeffs[f"batch_{b}"] = (amp, addr)      # ← unchanged
                successful_batches += 1
            except Exception as err:
                print(f"!!! WARNING: Orbital {n_orb}, iter {it}, batch {b} FAILED:", err)
                e_tmp[b] = np.nan
                
        e_hist[it] = e_tmp
        # turn sum into average
        if successful_batches > 0:
            avg_occ = sum_occ / successful_batches
        else:
            avg_occ = np.full((2*norb,), np.nan)
        occ_hist[it] = avg_occ
        occupancies_bitwise = flip_orbital_occupancies(avg_occ)

        save_batch_checkpoint(
                iteration=it,
                e_tmp=e_tmp,
                occs_tmp=occ_tmp,
                occ_avg=avg_occ,
                checkpoint_file=ckpt_file,
            )             # ← coeffs no longer passed
    # final H5 -----------------------------------------------------
    final_h5 = RESULT_BASE / f"{n_orb}o/gef_hw_marrakesh_ext_dice_7_doubles.h5"
    with h5py.File(final_h5,'w') as f:
        f.create_dataset('e_hist', data=e_hist)
        f.create_dataset('occupancy_hist', data=occ_hist)
        fin = f.create_group('final_iteration_data')
        for b in range(NUM_BATCHES):
            sub = fin.create_group(f'batch_{b}')
            sub.create_dataset('ci_coeffs', data=coeffs[f"batch_{b}"][0])
            sub.create_dataset('addresses_alpha', data=coeffs[f"batch_{b}"][1][0])
            sub.create_dataset('addresses_beta',  data=coeffs[f"batch_{b}"][1][1])

    return f"{n_orb}o ✓"
# ╰─────────────────────────────────────────────────────────────────╯

# ╭────────────────────────── driver  ─────────────────────────────╮
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--orbs", nargs="+", type=int)
    args = parser.parse_args()
    orbs = args.orbs or discover_orbitals()
    print("Orbitals to process:", orbs, flush=True)

    # ---------- Ray init ----------
    ray.init(
        address="auto",
        runtime_env={
            "env_vars": ENV
        },
    )

    num_available_nodes = len([n for n in ray.nodes() if n["Alive"]])
    # The number of orbitals to run in parallel.
    # For example, if you have 3 nodes, this will be 3.
    num_concurrent_orbitals = min(len(orbs), num_available_nodes)
    print(f"Will run up to {num_concurrent_orbitals} orbitals concurrently.")

    orbital_bundle = {"CPU": BATCH_CPUS * NUM_BATCHES}
    pg = placement_group([orbital_bundle] * num_concurrent_orbitals, strategy="SPREAD")
    print("Waiting for nodes to be reserved...")
    ray.get(pg.ready())
    print(f"Successfully reserved {num_concurrent_orbitals} nodes.")

    # Create an iterator for the orbitals so we can pull from it.
    orbital_iterator = iter(orbs)
    
    # Lists to keep track of running jobs and their results
    running_futures = []
    results = []
    
    # Start the initial batch of concurrent jobs
    for i in range(num_concurrent_orbitals):
        try:
            orb_num = next(orbital_iterator)
            print(f"Submitting initial job for orbital {orb_num}")
            ref = run_ext_sqd_for_orbital.options(
                name=f"ext_sqd_{orb_num}o",
                placement_group=pg,
                placement_group_bundle_index=i
            ).remote(orb_num, pg)
            running_futures.append(ref)
            
            if i < num_concurrent_orbitals - 1: # Don't sleep after the last one
                 time.sleep(random.uniform(DELAY_MIN, DELAY_MIN))
        except StopIteration:
            # Fewer orbitals than available slots
            break
        
    print(f"\n{len(running_futures)} initial jobs submitted. Starting main loop...")

    # Main loop: wait for a job to finish, then start a new one
    while running_futures:
        # 1. Wait for ANY of the running jobs to complete
        finished_futures, running_futures = ray.wait(running_futures, num_returns=1)
        
        # 2. Get the result of the finished job, now safely
        try:
            result = ray.get(finished_futures[0])
            print(f"COMPLETED: {result}", flush=True)
            results.append(result)
        except Exception as e_orbital:
            print(f"!!! ERROR: An entire orbital job has FAILED and will not be retried.", flush=True)
            print(f"    Error details: {e_orbital}", flush=True)

        # 3. Try to submit the NEXT job from the list
        try:
            next_orb_num = next(orbital_iterator)
            
            #print(f"Job finished. Waiting for {DELAY_BETWEEN_JOBS}s before submitting the next one...", flush=True)
            time.sleep(random.uniform(DELAY_MIN, DELAY_MAX))
            
            print(f"Submitting new job for orbital {next_orb_num}", flush=True)
            # Find which bundle index is now free. This is more complex than needed.
            # A simpler approach is to just let Ray handle placement within the PG.
            # However, for explicit control, we can find the finished bundle.
            # For simplicity here, we'll let Ray pick any available bundle in the PG.
            ref = run_ext_sqd_for_orbital.options(
                name=f"ext_sqd_{next_orb_num}o",
                placement_group=pg,
            ).remote(next_orb_num, pg)
            running_futures.append(ref)
        except StopIteration:
            # No more orbitals to run, the pool will shrink.
            print("No more orbitals to submit. Waiting for remaining jobs to finish...")
            
    print("\nAll orbitals processed.")
    print("Final results:", results)
    
if __name__ == "__main__":
    main()