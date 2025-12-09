#!/usr/bin/env python3
"""
generate_circ_and_mps.py (Combined & Corrected)
───────────────────────────────────────────────
This script performs the entire workflow from circuit creation to MPS
generation. It transpiles the circuit ONCE and saves two artifacts:
1. The MPS state object.
2. The corresponding layout dictionary needed for post-processing.
This script replaces `loop_ucjop.py` and `build_all_mps.py`.
"""
import os, sys, pickle, re, time, numpy as np, hickle, ffsim
from pathlib import Path
from datetime import datetime

from pyscf import gto, scf, mp, cc
from qiskit import transpile, qasm3, qpy
from qiskit.transpiler import CouplingMap
from qiskit.circuit import QuantumCircuit, QuantumRegister

# Your custom MPS generation imports
from qiskit_addon_aqc_tensor.simulation.aer.simulation import _aer_mps_from_circuit
from qiskit_addon_aqc_tensor.simulation.aer import QiskitAerSimulationSettings
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.transpiler import CouplingMap

# Your AerSimulator setup
from qiskit_aer import AerSimulator

from collections import defaultdict
from pyscf import gto, scf, mp, cc, mcscf, symm
from pyscf.cc import ccsd_t
from pyscf.symm.param import IRREP_ID_MOLPRO
from qiskit import transpile, qasm3
from qiskit.transpiler import CouplingMap
from qiskit.circuit import QuantumCircuit, QuantumRegister
from sparse import SparseArray
from qiskit_nature.second_q.operators.tensor_ordering import to_physicist_ordering


# ───────────────────── USER SETTINGS ─────────────────────
# Paths
scratch      = "/home/mabarroca/lithium_surface_reactions/Hams"
CIRCS_DIR    = Path("/home/mabarroca/lithium_surface_reactions/SQD_files/full/mps_sampling/circs")
BASE_MPS_DIR = Path("/home/mabarroca/lithium_surface_reactions/SQD_files/full/mps_sampling/mps")
TRUNC_THRES  = 1e-8

# Pyscf settings
tag       = "k0"
basis     = "gth-dzv"
runtype   = "dft"
fn_save   = f"Li_full/{basis}_{runtype}_{tag}_"

# Orbital sets to process
orbital_sets = [2,4,6, 8, 10,12, 14, 16, 18, 20, 23,25, 27, 30,32,34,36,38,40] if len(sys.argv) == 1 else list(map(int, sys.argv[1:]))

# Qiskit settings
SEED = 53

# Ensure output directories exist
CIRCS_DIR.mkdir(parents=True, exist_ok=True)
BASE_MPS_DIR.mkdir(parents=True, exist_ok=True)

# Simulator settings for MPS generation
simulator = AerSimulator(
    method="matrix_product_state",
    matrix_product_state_max_bond_dimension=10000,
    matrix_product_state_truncation_threshold=TRUNC_THRES,
    mps_log_data=True,
)
def my_simulation_callback(circuit, result):
    print(f"Simulated circuit of depth {circuit.depth()}")
    metadata = result.results[0].metadata
    print(metadata["MPS_log_data"])

settings = QiskitAerSimulationSettings(simulator, my_simulation_callback)
# ──────────────────────────────────────────────────────────


def strip_non_unitaries(qc: QuantumCircuit) -> QuantumCircuit:
    """Removes measurements, barriers, and classical registers from a circuit."""
    qc.data = [inst for inst in qc.data if inst.operation.name not in ("measure", "barrier")]
    if qc.cregs:
        qc.cregs.clear()
    if qc.clbits:
        qc.clbits.clear()
    return qc


def run_for_orbitals(n_orb: int):
    """Full workflow for one `ao_ints_<n_orb>.h5` file."""
    banner = f"\n───  {n_orb} ORBITALS  ───────────────────────────────────────────"
    print(banner)

    # ╭─ Load integrals ———————————————————————————————————
    t0 = time.time()
    ints_path = os.path.join(scratch, fn_save + f"HFtrans_7_NO_{n_orb}.h5")
    ints      = hickle.load(ints_path)
    print(f"  Loaded {ints_path}  ({time.time() - t0:.1f} s)")

    # ╭─ Basic bookkeeping ————————————————————————————
    h1, h2, E0_ints   = ints["h1"], ints["h2"], ints["h0"]
    na, nb            = ints["na"], ints["nb"]
    norb              = ints["no"]
    n                 = ints['no']
    nelec             = (na, nb)

    # Expand to full four-index form & reorder
    h2_exp = np.einsum("gpr,gqs->prqs", h2[0][0], h2[0][0])
    h2_exp = to_physicist_ordering(h2_exp)

    # ╭─ Build fake PySCF “molecule” ———————————————————
    mol               = gto.M(verbose=0)
    mol.nelectron     = na + nb
    mol.spin          = na - nb
    mol.norb          = norb
    mol.incore_anyway = True
    mol.nao_nr        = lambda *a: norb
    mol.energy_nuc    = lambda *a: ints["h0"]

    if(na==nb):
        mf            = scf.RHF(mol)
        mf.get_hcore  = lambda *args: ints['h1'][0,:,:]
        mf.get_ovlp   = lambda *args: np.eye(n)#ints['s1']#np.eye(n)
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

    hf_e = mf.kernel(rho)
    if not mf.converged:
        mf = scf.newton(mf)
        hf_e = mf.kernel(mf.make_rdm1())

    # MP2 / CCSD (retain amplitudes)
    mp2_e, mp2_t2    = mp.MP2(mf).kernel()
    ccsd_e, t1, t2   = cc.CCSD(mf).kernel()

    # ╭─ Build UCJ operator & circuit ————————————————
    alpha_alpha = [(p, p + 1) for p in range(norb - 1)]
    alpha_beta  = [(p, p) for p in range(norb) if p % 4 == 0]
    oper = ffsim.UCJOpSpinBalanced.from_t_amplitudes(t2, n_reps=2,interaction_pairs=(alpha_alpha, alpha_beta))
    op = ffsim.UCJOpSpinBalanced(
        diag_coulomb_mats=oper.diag_coulomb_mats[:-1],
        orbital_rotations=oper.orbital_rotations[:-1],
        final_orbital_rotation=oper.orbital_rotations[-1]
        )
    #op = ffsim.UCJOpSpinBalanced.from_t_amplitudes(t2, n_reps=1,interaction_pairs=(alpha_alpha, alpha_beta),t1=t1)

    
    norb = int(norb)

    qr=QuantumRegister(2*norb)
    qc  = QuantumCircuit(qr)
    qc.append(ffsim.qiskit.PrepareHartreeFockJW(norb, nelec), qr)
    qc.append(ffsim.qiskit.UCJOpSpinBalancedJW(op),            qr)
    #qc.append(ffsim.qiskit.OrbitalRotationJW(norb, mf.mo_coeff), qr)
    qc.measure_all()
    print("  Logical circuit created.")

    # 2. Perform the definitive one-time transpilation
    # ================================================
    print("  Performing the definitive transpilation...")
    pass_manager = generate_preset_pass_manager(basis_gates=["cx", "rx", "ry", "rz"],
                                            optimization_level=3,
                                            coupling_map=CouplingMap.from_line(qc.num_qubits),
                                            seed_transpiler=53,
                                            approximation_degree=1,
                                            )
# pass_manager.pre_init = ffsim.qiskit.PRE_INIT
    final_qc = pass_manager.run(qc)
    print("     -> Definitive transpiled circuit created.")

    # 3. Generate the MPS state from the transpiled circuit
    # =====================================================
    depth = final_qc.depth()
    orbit_root = BASE_MPS_DIR / f"{n_orb}o"
    act_root = orbit_root / "act_space_7" 
    depth_dir  = act_root / f"depth_{depth}"
    depth_dir.mkdir(parents=True, exist_ok=True)
    
    mps_file = depth_dir / f"{TRUNC_THRES}.pkl"
    if mps_file.exists():
        print(f"  ↳ MPS file already cached")
    else:
        print(f"    Generating MPS state from transpiled circuit...")
        t0 = time.time()
        # Create a copy and strip non-unitaries before generating the state
        qc_for_mps = strip_non_unitaries(final_qc.copy())
        mps = _aer_mps_from_circuit(qc_for_mps, settings)
        with open(mps_file, "wb") as f:
            pickle.dump(mps, f)
        print(f"      done in {time.time()-t0:.1f}s. Saved to {mps_file}")

    # 4. Extract and save the reliable layout dictionary
    # ==================================================
    layout_path = CIRCS_DIR / f"full_7_{n_orb}o_layout.pkl"
    if layout_path.exists():
        print(f"  ↳ Layout file already cached")
    else:
        print("     -> Extracting and saving layout map...")
        layout_obj = final_qc.layout
        # Use the documented public method to get the final permutation
        permutation_list = layout_obj.final_index_layout()
        # Create the simple {logical_index: physical_index} dictionary
        layout_dict = {logical: physical for logical, physical in enumerate(permutation_list)}
        
        with open(layout_path, "wb") as f:
            pickle.dump(layout_dict, f)
        print(f"       -> Layout map saved to {layout_path}")
        
    circ_path = CIRCS_DIR / f"full_7_{n_orb}o_circ.qpy"
    
    if circ_path.exists():
        print(f"  ↳ Layout file already cached")
    else:
        with open(circ_path,'wb') as file:
            qpy.dump(final_qc, file)

# ==================================================================
if __name__ == "__main__":
    print(f"[{datetime.now():%H:%M:%S}]  Will process orbital counts → {orbital_sets}")
    for n in orbital_sets:
        run_for_orbitals(n)
    print("\n✓ All circuits processed, MPS and layouts generated.")