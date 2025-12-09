import pyscf
import pyscf.mcscf
import ffsim

import hickle
from subroutines_twist import *
from time import time
from pyscf.pbc import gto

from qiskit_nature.second_q.operators.tensor_ordering import find_index_order, to_chemist_ordering, to_physicist_ordering

import pickle
from datetime import datetime
import math

def write_dict(a_dict, filename):
    # store list in binary file so 'wb' mode
    with open(filename, 'wb') as fp:
        pickle.dump(a_dict, fp, protocol=pickle.HIGHEST_PROTOCOL)
        print('Done writing dict into a binary file')

# Read list to memory
def read(filename):
    # for reading also binary mode is important
    with open(filename, 'rb') as fp:
        n_list = pickle.load(fp)
        return n_list

####______VARIABLES TO CHANGE ________###
scratch    = '../../Densities/' 
tag        = 'k0'       # choose corresponding k point tag
basis      = 'gth-dzv'
runtype    = 'dft'      # 'rhf' # Select meanfield method between dft and rhf
fn_str     = f'Li_full/{basis}_{runtype}_{tag}'
fn_save    = f'Li_full/CCSD_act_space/Li_full_{basis}_{runtype}_{tag}'
fn_load    = f'Li_full/NOs/Li_full_{basis}_{runtype}_{tag}'

import numpy as np
print('k-point tag:', tag)

##############################################
# A. DICTIONARY OF SPIN LAYOUTS (explicit)
##############################################
# spin_a_layout_dict = {
#     6:  [12, 18, 31, 30, 29, 36,   # example only
#          48, 47, 46, 55, 65, 64], # remove last etc...
#     8:  [12, 18, 31, 30, 29, 36, 48, 47,
#          46, 55, 65, 64, 63, 73, 82, 81],  # example only
#     # ...
#     20: [12, 18, 31, 30, 29, 36, 48, 47, 46, 55,
#          65, 64, 63, 73, 82, 81, 80, 92, 99, 98]
# }

# spin_b_layout_dict = {
#     6:  [10,  9,  8, 17, 27, 26,
#          25, 35, 44, 43, 42, 54],
#     8:  [10,  9,  8, 17, 27, 26, 25, 35,
#          44, 43, 42, 54, 61, 60, 59, 72],
#     # ...
#     20: [10,  9,  8, 17, 27, 26, 25, 35, 44, 43,
#          42, 54, 61, 60, 59, 72, 78, 77, 76, 91]
# }

##############################################
# B. LARGEST LAYOUT + A TRUNCATION FUNCTION
##############################################
# spin_a_layout_30 = [13, 12, 11, 18, 31, 30, 29, 38, 49, 48,
#                     47, 57, 67, 66, 65, 77, 85, 84, 83, 96,
#                     103,102,101,116,121,122,123,136,143,144,
#                     145,146,147,148,149,150,151,152,153,154
#                     ]
# spin_b_layout_30 = [15, 19, 35, 34, 33, 39, 53, 52, 51, 58,
#                     71, 70, 69, 78, 89, 88, 87, 97, 107, 106,
#                     105, 117, 125, 126, 127, 128, 129, 118, 109, 110, 
#                     111,98,91,92, 93, 79, 73, 74, 75, 59
#                     ]

spin_a_layout_30 = [13, 12, 11, 18, 31, 30, 29, 38, 49, 48,
                    47, 57, 67, 66, 65, 77, 85, 84, 83, 82,
                    81,76,61,62,63,56,43,44,45,37,
                    25,24,23,16,3,4,5,6,7,8
                    ]
spin_b_layout_30 = [15, 19, 35, 34, 33, 39, 53, 52, 51, 58,
                    71, 70, 69, 78, 89, 88, 87, 97, 107, 106,
                    105, 117, 125, 124, 123, 136, 143, 144, 145, 146, 
                    147,148,149,150, 151, 138, 131, 132, 133, 119
                    ]

def truncated_layout(norbs, max_orbs, spin_a_layout, spin_b_layout):
    """
    Remove qubits from the end if we want fewer orbitals than the max.
    For spin, each orbital is 1 qubit, so 2 orbitals = 2 qubits per spin, etc.
    Adjust to match your indexing scheme.
    """
    # how many orbitals to drop from the end
    drop = max_orbs - norbs
    # each orbital => 1 qubit for alpha, 1 qubit for beta?
    # => drop qubits = drop * 1 for alpha or beta if you are truly mapping 1 orb => 1 qubit
    # If you are using 2 qubits per orbital (JW encoding for alpha+beta?), 
    # you'll want to remove 2*drop from the combined layout, or else remove 'drop' from each spin layout.
    # For illustration: remove 'drop' from the end for each spin layout:
    trunc_a = spin_a_layout[:-drop] if drop > 0 else spin_a_layout
    trunc_b = spin_b_layout[:-drop] if drop > 0 else spin_b_layout
    return trunc_a, trunc_b

##############################################
# MAIN LOOP: Different orbital counts
##############################################
#orbital_list = [2,4,6,8,10,12,14,16,17,20,23,25,27,30,32, 34,36,38,40]  # Example set
orbital_list = [34,36,38,40]

# Qiskit/IBM stuff for sampling & backend
import pynvml
import os
import sys
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session
from qiskit_ibm_runtime.options import SamplerOptions, DynamicalDecouplingOptions, SamplerExecutionOptionsV2, TwirlingOptions, EnvironmentOptions
import mapomatic as mm
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

token=""

QiskitRuntimeService.save_account(
  token=token,
  channel="ibm_cloud",
  instance="qcsc-premium-us",
  name="Li+O2",
  overwrite=True
)

service = QiskitRuntimeService()
backend = service.backend('ibm_marrakesh', use_fractional_gates=True)


for n_orb in orbital_list:

    print("\n\n===========================")
    print(f"Processing n_orb = {n_orb}")
    print("===========================")

    # 1) Load the .h5 integrals for n_orb
    #    Adjust your file-naming if it differs
    h5_filename = f"{scratch}{fn_str}_HFtrans_7_NO_{n_orb}.h5"
    print("Loading h5 file:", h5_filename)
    t0 = time()
    ints = hickle.load(h5_filename)
    t1 = time()
    print('Time taken to load the ao_int file in sec:', t1 - t0)

    # 2) Build your pyscf / integrals
    h1       = ints['h1']
    h2       = ints['h2']
    E0       = ints['h0']
    na       = ints['na']
    nb       = ints['nb']
    nelec    = na + nb
    n        = ints['no']

    h2_exp   = np.einsum('gpr,gqs->prqs', h2[0][0], h2[0][0])
    h2_exp   = to_physicist_ordering(h2_exp)

    from qiskit_nature.second_q.operators import ElectronicIntegrals, PolynomialTensor
    from qiskit_nature.second_q.operators import FermionicOp, PolynomialTensor
    from qiskit_nature.second_q.problems import ElectronicStructureProblem, ElectronicBasis
    from qiskit_nature.second_q.hamiltonians import ElectronicEnergy
    alpha = PolynomialTensor({"+-": h1[0], "++--": h2_exp})
    beta = PolynomialTensor({"+-": h1[0], "++--": h2_exp})
    beta_alpha = PolynomialTensor({"++--": h2_exp})

    from pyscf import gto, scf, mp, cc, fci, symm
    from pyscf.symm.param import IRREP_ID_MOLPRO
    from pyscf.cc import ccsd_t

    assert(ints['nk'] == 1 and np.abs(ints['k'][0,:]).max() < 1e-4)

    n     = ints['no']
    na, nb = ints['na'], ints['nb']

    mol               = gto.M(verbose=2)
    mol.nelectron     = na + nb
    mol.spin          = na - nb
    mol.norb          = n
    mol.incore_anyway = True
    mol.nao_nr        = lambda *args : n
    mol.energy_nuc    = lambda *args : ints['h0']

    if (na == nb):
        mf            = scf.RHF(mol)
        mf.get_hcore  = lambda *args: ints['h1'][0,:,:]
        mf.get_ovlp   = lambda *args: np.eye(n)
        mf._eri       = np.einsum('gpr,gqs->prqs', ints['h2'][0][0], ints['h2'][0][0])
        rho           = np.zeros((n,n))
        for i in range(na): rho[i,i] += 1.0
        for i in range(nb): rho[i,i] += 1.0
    else:
        mf            = scf.ROHF(mol)
        mf.get_hcore  = lambda *args: ints['h1'][0,:,:]
        mf.get_ovlp   = lambda *args: np.eye(n)
        mf._eri       = np.einsum('gpr,gqs->prqs', ints['h2'][0][0], ints['h2'][0][0])
        rho           = np.zeros((2,n,n))
        for i in range(na): rho[0,i,i] += 1.0
        for i in range(nb): rho[1,i,i] += 1.0

    E0 = mf.kernel(rho)
    if (not mf.converged):
        mf = scf.newton(mf)
        E0 = mf.kernel(mf.make_rdm1())

    mp2          = mp.MP2(mf)
    mp2_energy, mp2_t2 = mp2.kernel()

    ccsd = cc.CCSD(mf)
    ccsd_energy, ccsd_t1, ccsd_t2 = ccsd.kernel()
    if (na == nb):
        E3 = ccsd_t.kernel(ccsd, ccsd.ao2mo())
    else:
        E3 = np.nan
    orbsym = None

    from pyscf import mcscf
    if n < 15:
        mc = mcscf.CASCI(mf, n, na+nb)
        fci_energy, _, fci_vec, _, _ = mc.kernel()

    # ...
    mol_data = ffsim.MolecularData(
        atom              = mf.mol.atom,
        basis             = mf.mol.basis,
        spin              = mf.mol.spin,
        symmetry          = mf.mol.symmetry,
        norb              = mf.mol.norb,
        nelec             = mf.mol.nelectron,
        mo_coeff          = mf.mo_coeff,
        mo_occ            = mf.mo_occ,
        active_space      = mf.mol.nao_nr(),
        core_energy       = mf.mol.energy_nuc(),
        one_body_integrals= mf.get_hcore(),
        two_body_integrals= mf._eri,
        hf_energy         = E0,
        mp2_energy        = mp2_energy,
        mp2_t2            = mp2_t2,
        ccsd_energy       = ccsd_energy,
        ccsd_t1           = ccsd_t1,
        ccsd_t2           = ccsd_t2,
        orbital_symmetries= orbsym
    )

    norb  = mol_data.norb
    nelec = (na, nb)
    t2    = mol_data.ccsd_t2
    t1    = mol_data.ccsd_t1

    from qiskit.circuit import QuantumCircuit, QuantumRegister
    # Build UCJOpSpinBalanced Operator
    n_reps = 2
    operator = ffsim.UCJOpSpinBalanced.from_t_amplitudes(t2, n_reps=n_reps,t1=t1)
    operator = ffsim.UCJOpSpinBalanced(
        diag_coulomb_mats   = operator.diag_coulomb_mats[:-1],
        orbital_rotations   = operator.orbital_rotations[:-1],
        final_orbital_rotation = operator.orbital_rotations[-1]
    )
    norb=int(norb)
    # Create circuit
    qubits = QuantumRegister(2 * norb)
    circuit = QuantumCircuit(qubits)
    circuit.append(ffsim.qiskit.PrepareHartreeFockJW(norb, nelec), qubits)
    circuit.append(ffsim.qiskit.UCJOpSpinBalancedJW(operator), qubits)
    circuit.measure_all()

    # ==============================
    # CHOOSE a spin layout approach
    # ==============================
    # Approach A: direct dictionary usage
    # spin_a_layout = spin_a_layout_dict[n_orb]
    # spin_b_layout = spin_b_layout_dict[n_orb]

    # Approach B: truncated from the largest layout
    spin_a_layout, spin_b_layout = truncated_layout(
        n_orb, 
        max_orbs=40, 
        spin_a_layout=spin_a_layout_30, 
        spin_b_layout=spin_b_layout_30
    )
    initial_layout = spin_a_layout + spin_b_layout
    print("Initial layout:", initial_layout)

    pass_manager = generate_preset_pass_manager(
        optimization_level=3, 
        backend=backend,
        basis_gates=['cz', 'x', 'sx', 'rz'],
        initial_layout=initial_layout,
        approximation_degree=1,
        seed_transpiler=1
    )

    pass_manager.pre_init = ffsim.qiskit.PRE_INIT
    tp_circ = pass_manager.run(circuit)

    # Use mapomatic to find a new layout
    small_qc = mm.deflate_circuit(tp_circ)
    layouts = mm.matching_layouts(small_qc, backend)

    # EXCLUDE QUBITS AND GATES
    
    excludeQ = [90
    #             126,
    #             135,
    #             1,
    #             122,
    #             130,
    #             127,
    #             145,
    #             155,
    #             132
              ]
    exclude_G = [[90,89],[90,81]
    #             [127, 128],
    #             [70, 71],
    #             [19, 35],
    #             [146, 147],
    #            [72, 73],
    #             [30, 31],
    #             [86, 87],
    #             [122, 123],
    #             [113, 119]
    ]
    
    goodlay = []
    temp = []
    for l in layouts:
        if len(set(l) - set(excludeQ)) == len(l):
            temp.append(l)
    for t in temp:
        cntr = 0
        for g in exclude_G:
            if g[0] in t and g[1] in t:
                cntr += 1
        if cntr == 0:
            goodlay.append(t)


    #scores = mm.evaluate_layouts(small_qc, goodlay, backend)
    scores = mm.evaluate_layouts(small_qc, layouts, backend)


    # Re-run pass manager with best new layout
    pm_aftermappo = generate_preset_pass_manager(
        optimization_level=3,
        backend=backend,
        initial_layout=scores[0][0],
        basis_gates=['cz', 'sx','x', 'rz'],
        approximation_degree=1,
        seed_transpiler=1
    )
    tp_circ = pm_aftermappo.run(small_qc)

    # Publish job
    pubs = [(tp_circ, None, 100_000) for _ in range(60)]  # 15 reps, for example
    
    tags=[f"{n_orb}","prod",'marrakesh',"final_orb_rot"]
    
    dd_options = DynamicalDecouplingOptions(enable=True, sequence_type="XpXm")
    tw_options = TwirlingOptions(enable_measure=True)
    options    = SamplerOptions(
        default_shots=1_000_000,
        dynamical_decoupling=dd_options,
        twirling=tw_options
    )
    options.environment = EnvironmentOptions(job_tags=tags)
    sampler = SamplerV2(mode=backend, options=options)

    print("Submitting job for n_orb =", n_orb)
    job = sampler.run(pubs)
    print("JOB ID:", job.job_id())
    # Optionally: job.result() or store the job ID.
    print("Done with n_orb =", n_orb)
