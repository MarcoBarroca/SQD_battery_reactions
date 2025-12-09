import pyscf
import pyscf.mcscf
import ffsim
import math

import hickle
from subroutines_twist import *
from time import time
import numpy 
from pyscf.pbc import gto
import itertools
#from mpi4py import MPI
# mpiexec -n 4 python mpi_example.py

import scipy.optimize
from collections import defaultdict
from ffsim.optimize import minimize_linear_method
from IPython.display import display, clear_output

from qiskit_nature.second_q.operators.tensor_ordering import find_index_order, to_chemist_ordering, to_physicist_ordering

import pickle

def write_dict(a_dict,filename):
    # store list in binary file so 'wb' mode
    with open(filename, 'wb') as fp:
        pickle.dump(a_dict, fp,protocol=pickle.HIGHEST_PROTOCOL)
        print('Done writing dict into a binary file')

# Read list to memory
def read(filename):
    # for reading also binary mode is important
    with open(filename, 'rb') as fp:
        n_list = pickle.load(fp)
        return n_list

#size = MPI.COMM_WORLD.Get_size()    # size: number of processes (n)
#rank = MPI.COMM_WORLD.Get_rank()    # rank: ID of a process     (0,...,n-1)
#name = MPI.Get_processor_name()     # name: name of the machine 
#comm = MPI.COMM_WORLD               # comm: communicator, group of processes involved in operations

####______VARIABLES TO CHANGE ________###
scratch    = '../../Densities/' #Folder to save the data, Step1 here is referring to the reactant geometry
tag        = 'k0' #choose corresponding k point tag
basis      = 'gth-dzv'
runtype    = 'dft'  #'rhf' # Select meanfield method between dft and rhf
fn_str     = 'Li_reac/Li_reac_'+basis+'_'+runtype+'_'+tag
fn_save     = 'Li_reac/CCSD_act_space/Li_reac_'+basis+'_'+runtype+'_'+tag
fn_load    = 'Li_reac/NOs/Li_reac_'+basis+'_'+runtype+'_'+tag

print('k-point tag:', tag)

t0 = time()
#mol_data = hickle.load(scratch+fn_str+'_7_245HFtrans_NO.h5')
ints = hickle.load(scratch+fn_str+'_HFtrans_NO_20.h5')
#mol_data =hickle.load(scratch+fn_save+f'ao_ints_6'+'.h5')
t1 = time()
print('Time taken to load the ao_int file in sec:',t1-t0)
#active_orbitals=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20]
#active_orbitals=[ 5,6,7, 8,9,10]
#construct_active_space(mol_data,active_orbitals)

h1     = ints['h1']
h2       = ints['h2']
E0        = ints['h0']
na        =ints['na']
nb        =ints['nb']
nelec     =na+nb
norb        = ints['no']
h2_exp      = np.einsum('gpr,gqs->prqs',h2[0][0],h2[0][0])
h2_exp=to_physicist_ordering(h2_exp)
#h2_exp      = np.einsum('gpr,gqs->prsq',h2[0][0],h2[0][0])

from qiskit_nature.second_q.operators import ElectronicIntegrals, PolynomialTensor
from qiskit_nature.second_q.operators import FermionicOp, PolynomialTensor
from qiskit_nature.second_q.problems import ElectronicStructureProblem, ElectronicBasis
from qiskit_nature.second_q.hamiltonians import ElectronicEnergy

alpha = PolynomialTensor({"+-": h1[0], "++--": h2_exp})
beta = PolynomialTensor({"+-": h1[0], "++--": h2_exp})
beta_alpha = PolynomialTensor({"++--": h2_exp})

from pyscf    import gto,scf,mp,cc,fci, symm
from pyscf.symm.param import IRREP_ID_MOLPRO
from pyscf.cc import ccsd_t
#from ffsim.molecular_data import orbital_symmetries

assert(ints['nk']==1 and np.abs(ints['k'][0,:]).max()<1e-4)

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
E0 = mf.kernel(rho)
if(not mf.converged):
    mf = scf.newton(mf)
    E0 = mf.kernel(mf.make_rdm1())
mp2   = mp.MP2(mf)
#E1    = mp2.kernel()[0]
mp2_energy, mp2_t2 = mp2.kernel()
ccsd  = cc.CCSD(mf)
#E2    = ccsd.kernel()[0]
ccsd_energy, ccsd_t1, ccsd_t2 = ccsd.kernel()
if(na==nb):
    E3    = ccsd_t.kernel(ccsd,ccsd.ao2mo())
else:
    E3    = np.nan
if n <15:

    from pyscf import mcscf
    mc = mcscf.CASCI(mf,n,na+nb) 
    #E  = mc.kernel()[0]
    fci_energy, _, fci_vec, _, _ =mc.kernel()

orbsym=None
if mf.mol.symmetry:
    idx = symm.label_orb_symm(
        mf.mol, mf.mol.irrep_id, mf.mol.symm_orb, mf.mo_coeff[:, active_space]
    )
    orbsym = [IRREP_ID_MOLPRO[mf.mol.groupname][i] for i in idx]

num_orbitals = mf.mol.norb
num_elec_a = num_elec_b = na
open_shell = False
spin_sq = 0
#exact_energy=fci_energy

hcore = mf.get_hcore()
eri = mf._eri
nuclear_repulsion_energy = mf.mol.energy_nuc()

mol_data = ffsim.MolecularData(
        atom              =mf.mol.atom,
        basis             =mf.mol.basis,
        spin              =mf.mol.spin,
        symmetry          =mf.mol.symmetry,
        norb              =mf.mol.norb,
        nelec             =mf.mol.nelectron,
        mo_coeff          = mf.mo_coeff,
        mo_occ            = mf.mo_occ,
        active_space      = mf.mol.nao_nr(),
        core_energy       = mf.mol.energy_nuc(),
        one_body_integrals   = mf.get_hcore(),
        two_body_integrals= mf._eri,
        hf_energy = E0,
        mp2_energy = mp2_energy,
        mp2_t2= mp2_t2,
        ccsd_energy = ccsd_energy,
        ccsd_t1= ccsd_t1 ,
        ccsd_t2= ccsd_t2 ,
        #fci_energy = fci_energy,
        #fci_vec= fci_vec,
        #dipole_integrals: The dipole integrals.
        orbital_symmetries=orbsym
        )
norb = mol_data.norb
nelec = (na,nb)
mol_hamiltonian = mol_data.hamiltonian

from qiskit.circuit import QuantumCircuit, QuantumRegister
# Initialize qubits
qubits = QuantumRegister(2 * norb, name="q")

# Initialize random number generator
rng = np.random.default_rng(42)
norb = int(mol_data.norb)
t2 = mol_data.ccsd_t2
t1=mol_data.ccsd_t1

# n_reps = 1
alpha_alpha_indices = [(p, p + 1) for p in range(norb-1)]
alpha_beta_indices = [(p, p) for p in range(norb) if p % 4 == 0]
# operator = ffsim.UCJOpSpinBalanced.from_t_amplitudes(t2, n_reps=n_reps,interaction_pairs=(alpha_alpha_indices,alpha_beta_indices),t1=t1)

n_reps = 2
oper = ffsim.UCJOpSpinBalanced.from_t_amplitudes(t2, n_reps=n_reps,interaction_pairs=(alpha_alpha_indices,alpha_beta_indices))
operator = ffsim.UCJOpSpinBalanced(
    diag_coulomb_mats=oper.diag_coulomb_mats[:-1],
    orbital_rotations=oper.orbital_rotations[:-1],
    final_orbital_rotation=oper.orbital_rotations[-1]
    )

#alpha_alpha_indices = [(p, p + 1) for p in range(norb - 1)]
#alpha_beta_indices = [(p, p) for p in range(norb)]
#alpha_beta_indices = [(0, 0),(norb-1,norb-1)]

#alpha_alpha_indices = [(p, p + 1) for p in range(norb-1)]
#alpha_beta_indices = [(p, p) for p in range(norb) if p % 4 == 0]

# Construct circuit
qubits = QuantumRegister(2 * norb)
circuit = QuantumCircuit(qubits)
circuit.append(ffsim.qiskit.PrepareHartreeFockJW(norb, nelec), qubits)
circuit.append(ffsim.qiskit.UCJOpSpinBalancedJW(operator), qubits)
circuit.measure_all()

# # # # Sample 10,000 shots from the circuit using FfsimSampler
sampler = ffsim.qiskit.FfsimSampler(default_shots=2_000_000, seed=12345)
pub = (circuit,)
job = sampler.run([pub])
result = job.result()
pub_result = result[0]
counts = pub_result.data.meas.get_counts()

########################### GPU SMPLING #####################################

# import pynvml
# import time
# import os
# import sys
# import threading
# from qiskit_ibm_runtime import QiskitRuntimeService
# from qiskit_aer.primitives import SamplerV2
# from qiskit_aer import AerSimulator 
# from qiskit import transpile

# os.environ['CUTENSORNET_LOG_LEVEL'] = '2' 
# # Initialize NVML

# def log_gpu_memory():
#     pynvml.nvmlInit()
#     # Check if specific GPUs are allocated using CUDA_VISIBLE_DEVICES
#     gpu_indices = os.environ.get('CUDA_VISIBLE_DEVICES', None)
#     if gpu_indices is not None:
#         # Split the indices and log memory usage for each allocated GPU
#         gpu_indices = gpu_indices.split(',')
#         print("-------------------------------------------------------")
#         for idx in gpu_indices:
#             try:
#                 gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(int(idx))
#                 mem_info = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle)
#                 used_memory = mem_info.used / 1024**2  # Convert to MB
#                 total_memory = mem_info.total / 1024**2  # Convert to MB
#                 print(f"GPU {idx} - Used memory: {used_memory:.2f} MB, Total memory: {total_memory:.2f} MB")
#                 sys.stdout.flush()
#             except pynvml.NVMLError as e:
#                 print(f"Error retrieving GPU {idx} info: {str(e)}")
#                 sys.stdout.flush()
#     else:
#         print("No GPUs specified in CUDA_VISIBLE_DEVICES.")
#         sys.stdout.flush()
#     pynvml.nvmlShutdown()

# marker=True
# def monitor_gpu_memory(interval=60):
#     try:
#         while marker:
#             log_gpu_memory()
#             time.sleep(interval)  # Wait for the specified interval
#     except KeyboardInterrupt:
#         print("Logging stopped.")
#         sys.stdout.flush()

# # Start the GPU memory monitoring in a separate thread

# #monitoring_thread = threading.Thread(target=monitor_gpu_memory, args=(10,), daemon=True)
# #monitoring_thread.start()

# # Main computation
# service = QiskitRuntimeService(channel='ibm_quantum', token="")
# backend = service.least_busy(min_num_qubits=127)
# simulator = AerSimulator(method='statevector').from_backend(backend)

# options = {
#     "backend_options": {'method': 'tensor_network', 'device': 'CPU'},
#     "run_options": {}
# }

# sampler = SamplerV2(options=options)
# sampler._backend.set_options(
#     method="tensor_network",
#     device='GPU',
#     batched_shots_gpu=True,
#     batched_shots_gpu_max_qubits=16,
#     shot_branching_enable=True
# )

# # Sample job execution
# tp_circ = transpile(circuit, backend)
# pub = (tp_circ,)
# job = sampler.run(pub, shots=2_000_000)
# result = job.result()
# pub_result = result[0]
# counts = pub_result.data.meas.get_counts()

# # Display the 10 most commonly seen bitstrings and their counts

# marker=False

# Write dictionary to file
write_dict(counts, 'ffsim_count_dicts_final_orb_reac_20_2M.pkl')
