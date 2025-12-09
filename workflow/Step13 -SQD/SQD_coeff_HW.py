import pyscf
import pyscf.mcscf
import ffsim
import math 
import h5py
import hickle
from subroutines_twist import *
from time import time
import numpy as np
from pyscf.pbc import gto
import itertools
import os
import sys
os.environ['JAX_PLATFORMS'] = 'cpu'
import ray

RAY_PORT=20022
num_cpus=16

context=ray.init(dashboard_port=RAY_PORT+1,include_dashboard=True,dashboard_host='0.0.0.0',object_store_memory=4000000000,
                 num_cpus=num_cpus,num_gpus=0,_temp_dir='/dccstor/quant4clim/Quant4Batt/tmpray')
print(context.dashboard_url)
os.environ['JAX_PLATFORMS'] = 'cpu'

from qiskit_nature.second_q.operators.tensor_ordering import to_physicist_ordering

#####LOADING HAMILTONIAN INFO #############################

scratch    = '../../../Densities/'
tag        = 'k0'
basis      = 'gth-dzv'
runtype    = 'dft'
fn_str     = 'Li_reac/Li_reac_'+basis+'_'+runtype+'_'+tag
fn_save    = 'Li_reac/CCSD_act_space/Li_reac_'+basis+'_'+runtype+'_'+tag
fn_load    = 'Li_reac/NOs/Li_reac_'+basis+'_'+runtype+'_'+tag

print('k-point tag:', tag)

t0 = time()
ints = hickle.load(scratch+fn_str+'_HFtrans_NO_20.h5')
t1 = time()
print('Time taken to load the ao_int file in sec:',t1-t0)

h1     = ints['h1']
h2     = ints['h2']
E0     = ints['h0']
na     = ints['na']
nb     = ints['nb']
nelec  = na+nb
norb   = ints['no']
h2_exp = np.einsum('gpr,gqs->prqs',h2[0][0],h2[0][0])
h2_exp = to_physicist_ordering(h2_exp)

from qiskit_nature.second_q.operators import PolynomialTensor

alpha = PolynomialTensor({"+-": h1[0], "++--": h2_exp})
beta = PolynomialTensor({"+-": h1[0], "++--": h2_exp})
beta_alpha = PolynomialTensor({"++--": h2_exp})

from pyscf    import gto,scf,mp,cc,fci, symm
from pyscf.symm.param import IRREP_ID_MOLPRO
from pyscf.cc import ccsd_t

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
mp2   = mp.MP2(mf)
mp2_energy, mp2_t2 = mp2.kernel()
ccsd  = cc.CCSD(mf)
ccsd_energy, ccsd_t1, ccsd_t2 = ccsd.kernel()
if(na==nb):
    E3    = ccsd_t.kernel(ccsd,ccsd.ao2mo())
else:
    E3    = np.nan
if n <15:
    from pyscf import mcscf
    mc = mcscf.CASCI(mf,n,na+nb) 
    fci_energy, _, fci_vec, _, _ = mc.kernel()

orbsym=None
if mf.mol.symmetry:
    idx = symm.label_orb_symm(
        mf.mol, mf.mol.irrep_id, mf.mol.symm_orb, mf.mo_coeff
    )
    orbsym = [IRREP_ID_MOLPRO[mf.mol.groupname][i] for i in idx]

num_orbitals = mf.mol.norb
num_elec_a = na
num_elec_b = nb
open_shell = False
spin_sq = 0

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
        one_body_integrals= mf.get_hcore(),
        two_body_integrals= mf._eri,
        hf_energy = E0,
        mp2_energy = mp2_energy,
        mp2_t2= mp2_t2,
        ccsd_energy = ccsd_energy,
        ccsd_t1= ccsd_t1 ,
        ccsd_t2= ccsd_t2 ,
        orbital_symmetries=orbsym
        )
norb = mol_data.norb
nelec = (na,nb)
mol_hamiltonian = mol_data.hamiltonian

print("Loaded Ham", flush=True)

##################### COUNTS DICT FROM HW ###########################################

from qiskit_ibm_runtime import QiskitRuntimeService
from collections import defaultdict

# Main computation
service = QiskitRuntimeService(channel='ibm_quantum', token="")

#job = service.job('cw2t724vka8g008bdg3g')
job = service.job('cxe6ac9fdnwg008s4ex0')


job_result = job.result()

merged_dict = defaultdict(int)

# List of dictionaries to merge
dicts = [job_result[i].data.c.get_counts() for i in range(15)]

# Iterate over each dictionary and sum values for common keys
for d in dicts:
    for key, value in d.items():
        merged_dict[key] += value

# Convert back to a regular dictionary if needed
counts = dict(merged_dict)

from qiskit_addon_sqd.counts import counts_to_arrays

bitstring_matrix_full, probs_arr_full = counts_to_arrays(counts)

from qiskit_addon_sqd.configuration_recovery import recover_configurations
from qiskit_addon_sqd.subsampling import postselect_and_subsample
from qiskit_addon_sqd.fermion import bitstring_matrix_to_sorted_addresses, flip_orbital_occupancies, enlarge_batch_from_transitions, solve_fermion, bitstring_matrix_to_ci_strs


iterations = 5
n_batches = num_cpus
checkpoint_interval = num_cpus
samples_per_batch = 1200
max_davidson_cycles = 200

e_hist = np.zeros((iterations, n_batches))
s_hist = np.zeros((iterations, n_batches))
occupancy_hist = np.zeros((iterations, 2 * num_orbitals))
occupancies_bitwise = None

checkpoint_file = 'results_checkpoint_coeff_HW_3.h5'

# Prepare variable-length string dtype
vlen_str_dtype = h5py.special_dtype(vlen=str)

vlen_int = h5py.vlen_dtype(np.dtype('int64'))
vlen_float = h5py.vlen_dtype(np.dtype('float64'))

def save_batch_checkpoint(iteration, batch_start, batch_end, e_tmp, s_tmp, occs_tmp, ci_coeffs_list, addresses_list, checkpoint_file):
    with h5py.File(checkpoint_file, 'a') as f:
        for batch_num in range(batch_start, batch_end + 1):
            if f.get(f'e_hist_{iteration}_batch_{batch_num}') is None:
                # Save energies, spin, and occupations as normal arrays
                f.create_dataset(f'e_hist_{iteration}_batch_{batch_num}', data=e_tmp[batch_num])
                f.create_dataset(f's_hist_{iteration}_batch_{batch_num}', data=s_tmp[batch_num])
                f.create_dataset(f'occ_hist_{iteration}_batch_{batch_num}', data=occs_tmp[batch_num, :])
                
                # Extract data from lists
                ci_coeffs_sci = ci_coeffs_list[batch_num]  # e.g., a 2D float array
                addresses_alpha = addresses_list[batch_num][0]  # array of ints
                addresses_beta = addresses_list[batch_num][1]   # array of ints

                # Convert to np arrays if needed
                # addresses_alpha = np.array(addresses_alpha, dtype=np.int64)
                # addresses_beta = np.array(addresses_beta, dtype=np.int64)

                # If ci_coeffs_sci is a simple 2D NumPy array (and shape differs batch-to-batch is fine), no vlen needed:
                # Just do:
                f.create_dataset(f'ci_coeffs_{iteration}_batch_{batch_num}', data=ci_coeffs_sci)
                
                # Create datasets for addresses with vlen dtype (not strictly needed if we trust each dataset to have its own shape)
                f.create_dataset(f'addresses_alpha_{iteration}_batch_{batch_num}', data=addresses_alpha)#, dtype=vlen_int)
                f.create_dataset(f'addresses_beta_{iteration}_batch_{batch_num}', data=addresses_beta)#, dtype=vlen_int)


def load_completed_batches(iteration):
    completed_batches = set()
    if os.path.exists(checkpoint_file):
        with h5py.File(checkpoint_file, 'r') as f:
            for key in f.keys():
                if key.startswith(f'e_hist_{iteration}_batch_'):
                    # Extract batch number
                    parts = key.split('_')
                    batch_num = int(parts[-1])
                    completed_batches.add(batch_num)
    return completed_batches

def load_iteration_from_checkpoint(iteration, n_batches, num_orbitals):
    e_tmp = np.zeros(n_batches)
    s_tmp = np.zeros(n_batches)
    occs_tmp = np.zeros((n_batches, 2 * num_orbitals))
    ci_coeffs_list = [None]*n_batches
    addresses_list = [None]*n_batches
    if os.path.exists(checkpoint_file):
        with h5py.File(checkpoint_file, 'r') as f:
            for batch_num in range(n_batches):
                if f.get(f'e_hist_{iteration}_batch_{batch_num}') is not None:
                    e_tmp[batch_num] = f[f'e_hist_{iteration}_batch_{batch_num}'][()]
                    s_tmp[batch_num] = f[f's_hist_{iteration}_batch_{batch_num}'][()]
                    occs_tmp[batch_num, :] = f[f'occ_hist_{iteration}_batch_{batch_num}'][:]

                    # Load ci_coeffs and addresses if present
                    ci_coeff_key = f'ci_coeffs_{iteration}_batch_{batch_num}'
                    addr_alpha_key = f'addresses_alpha_{iteration}_batch_{batch_num}'
                    addr_beta_key = f'addresses_beta_{iteration}_batch_{batch_num}'
                    if (ci_coeff_key in f.keys()) and (addr_alpha_key in f.keys()) and (addr_beta_key in f.keys()):
                        ci_coeffs_list[batch_num] = f[ci_coeff_key][:]
                        alpha_addrs = f[addr_alpha_key][:]
                        beta_addrs = f[addr_beta_key][:]
                        addresses_list[batch_num] = (alpha_addrs, beta_addrs)
    return e_tmp, s_tmp, occs_tmp, ci_coeffs_list, addresses_list

@ray.remote
def process_batch_ray(batch, hcore, eri, spin_sq, max_davidson_cycles, nuclear_repulsion_energy, open_shell, transitions_single):
    print(f"Processing batch...", flush=True)
    sys.stdout.flush()
    #enl_batch = enlarge_batch_from_transitions(batch, transitions_single)
    addresses = bitstring_matrix_to_ci_strs(batch, open_shell=open_shell)
    print(f"Subspace dimension: {len(addresses[0]) * len(addresses[1])}")
    
    energy_sci, state_sci, avg_occs, spin = solve_fermion(
        batch,
        hcore,
        eri,
        spin_sq=spin_sq,
        max_davidson=max_davidson_cycles,
    )
    energy_sci += nuclear_repulsion_energy
    occs_tmp = np.append(avg_occs[0], avg_occs[1])
    
    return energy_sci, spin, occs_tmp, state_sci.amplitudes, [[state_sci.ci_strs_a],[state_sci.ci_strs_b]]

transitions_single = np.array([['I' for i in range(2 * norb)] for j in range(4 * (norb**2-norb)//2 + 1)])
count = 1
for i in range(norb):
    for j in range(i + 1, norb):
        #spin up
        transitions_single[count, i] = '+'
        transitions_single[count, j] = '-'
        count += 1
        transitions_single[count, i] = '-'
        transitions_single[count, j] = '+'
        count += 1

        #spin down
        transitions_single[count, i + norb] = '+'
        transitions_single[count, j + norb] = '-'
        count += 1
        transitions_single[count, i + norb] = '-'
        transitions_single[count, j + norb] = '+'
        count += 1

rand_seed = 469420

for i in range(iterations):
    print(f"Starting configuration recovery iteration {i}", flush=True)

    if occupancies_bitwise is None:
        bs_mat_tmp = bitstring_matrix_full
        probs_arr_tmp = probs_arr_full
    else:
        bs_mat_tmp, probs_arr_tmp = recover_configurations(
            bitstring_matrix_full,
            probs_arr_full,
            occupancies_bitwise,
            num_elec_a,
            num_elec_b,
            rand_seed=rand_seed,
        )

    batches = postselect_and_subsample(
        bs_mat_tmp,
        probs_arr_tmp,
        hamming_right=num_elec_a,
        hamming_left=num_elec_b,
        samples_per_batch=samples_per_batch,
        num_batches=n_batches,
        rand_seed=rand_seed,
    )

    completed_batches = load_completed_batches(i)
    print(f"Completed batches in iteration {i}: {completed_batches}", flush=True)

    e_tmp, s_tmp, occs_tmp, ci_coeffs_list, addresses_list = load_iteration_from_checkpoint(i, n_batches, num_orbitals)
    if ci_coeffs_list[0] is None:
        ci_coeffs_list = [None]*n_batches
    if addresses_list[0] is None:
        addresses_list = [None]*n_batches

    for j in range(0, n_batches, checkpoint_interval):
        end_idx = min(j + checkpoint_interval - 1, n_batches - 1)
        batch_indices = [k for k in range(j, end_idx + 1) if k not in completed_batches]
        if not batch_indices:
            print(f"Skipping group of batches {j}-{end_idx} for iteration {i} (already completed)", flush=True)
            continue

        results = [
            process_batch_ray.remote(batches[k], hcore, eri, spin_sq, max_davidson_cycles, nuclear_repulsion_energy, open_shell, transitions_single)
            for k in batch_indices
        ]

        batch_results = ray.get(results)
        for idx, result in enumerate(batch_results):
            batch_idx = batch_indices[idx]
            e_tmp[batch_idx], s_tmp[batch_idx], occs_tmp[batch_idx, :], ci_coeffs_sci, addresses = result
            ci_coeffs_list[batch_idx] = ci_coeffs_sci
            addresses_list[batch_idx] = addresses

        save_batch_checkpoint(i, j, end_idx, e_tmp, s_tmp, occs_tmp, ci_coeffs_list, addresses_list, checkpoint_file)
        print(f"Saved checkpoint for iteration {i}, batches {j}-{end_idx}", flush=True)

    avg_occupancy = np.mean(occs_tmp, axis=0)
    occupancies_bitwise = flip_orbital_occupancies(avg_occupancy)

    e_hist[i, :] = e_tmp
    s_hist[i, :] = s_tmp
    occupancy_hist[i, :] = avg_occupancy

# Save final results including addresses and ci_coeffs
# Since these arrays differ per batch, we store them similarly in a final results file.
with h5py.File('results_cp_coeff_HW_3.h5', 'w') as f:
    f.create_dataset('e_hist', data=e_hist)
    f.create_dataset('s_hist', data=s_hist)
    f.create_dataset('occupancy_hist', data=occupancy_hist)
    # Also store final ci_coeffs and addresses from last iteration
    # They are lists of length n_batches
    grp = f.create_group('final_iteration_data')
    for b in range(n_batches):
        # Only store if not None
        if ci_coeffs_list[b] is not None:
            grp.create_dataset(f'ci_coeffs_batch_{b}', data=ci_coeffs_list[b])
            grp.create_dataset(f'addresses_alpha_batch_{b}', data=addresses_list[b][0])#, dtype=vlen_str_dtype)
            grp.create_dataset(f'addresses_beta_batch_{b}', data=addresses_list[b][1])#, dtype=vlen_str_dtype)

ray.shutdown()