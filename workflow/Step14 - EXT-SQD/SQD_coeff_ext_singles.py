import pyscf
import pyscf.mcscf
import ffsim
import math 
import h5py
import hickle
#from subroutines_twist import *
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

# context=ray.init(dashboard_port=RAY_PORT+1,include_dashboard=True,dashboard_host='0.0.0.0',object_store_memory=300_000_000_000,
#                  num_cpus=num_cpus,num_gpus=0,_temp_dir='/dccstor/quant4clim/Quant4Batt/tmpray')
# print(context.dashboard_url)
os.environ['JAX_PLATFORMS'] = 'cpu'

ray.init(address="auto")

from qiskit_nature.second_q.operators.tensor_ordering import to_physicist_ordering

#####LOADING HAMILTONIAN INFO #############################

scratch    = '/home/mabarroca/lithium_surface_reactions/Hams/'
tag        = 'k0'
basis      = 'gth-dzv'
runtype    = 'dft'
fn_str     = 'Li_full/Li_full_'+basis+'_'+runtype+'_'+tag
fn_save    = 'Li_full/CCSD_act_space/Li_full_'+basis+'_'+runtype+'_'+tag
fn_load    = 'Li_full/NOs/Li_full_'+basis+'_'+runtype+'_'+tag
no=25

print('k-point tag:', tag)

t0 = time()
ints = hickle.load(scratch+fn_str+f'_HFtrans_NO_{no}.h5')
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

print("Loaded Ham")

########################################## Removing configs from prvious SQD run#######################

import numpy as np
import h5py
import os

final_file = f'/media/storage/mabarroca/SQD_files/full/SQD_runs/{no}o/results_cp_coeff_{no}.h5'
threshold = 1e-2  # example threshold, adjust as needed

def load_final_results(final_file):
    """
    Load data from the final HDF5 file.
    
    Args:
        final_file (str): Path to the HDF5 file.
    
    Returns:
        tuple: (e_hist, s_hist, occupancy_hist, final_data)
    """
    if not os.path.exists(final_file):
        raise FileNotFoundError("Final results file not found.")

    with h5py.File(final_file, 'r') as f:
        e_hist = f['e_hist'][:]
        s_hist = f['s_hist'][:]
        occupancy_hist = f['occupancy_hist'][:]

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

    return e_hist, s_hist, occupancy_hist, final_data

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

def build_bitstring_matrix_and_probs(merged_configs, num_orbitals):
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

    return bitstring_matrix, probs_array

# Load all data
e_hist, s_hist, occupancy_hist, final_data = load_final_results(final_file)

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
    filtered_configurations_idx, filtered_coeffs = filter_configurations(ci_coeffs, threshold)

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

# Build bitstring_matrix and probs_array from merged configurations
bitstring_matrix, probs_array = build_bitstring_matrix_and_probs(merged_configs, norb)

print("Final bitstring_matrix shape:", bitstring_matrix.shape)
print("Final probs_array shape:", probs_array.shape)
print("Sum of probs_array:", probs_array.sum())
################################# SQD ##################################

from qiskit_addon_sqd.configuration_recovery import recover_configurations
from qiskit_addon_sqd.subsampling import postselect_and_subsample
from qiskit_addon_sqd.fermion import bitstring_matrix_to_sorted_addresses, flip_orbital_occupancies, enlarge_batch_from_transitions, solve_fermion, bitstring_matrix_to_ci_strs


iterations = 1
n_batches = num_cpus
checkpoint_interval = num_cpus
samples_per_batch = 600
max_davidson_cycles = 500

e_hist = np.zeros((iterations, n_batches))
s_hist = np.zeros((iterations, n_batches))
occupancy_hist = np.zeros((iterations, 2 * num_orbitals))
occupancies_bitwise = None

checkpoint_file = f'/media/storage/mabarroca/SQD_files/full/EXT-SQD_runs/{no}o/results_checkpoint_coeff_ext_{no}.h5'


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
def process_batch_ray(batch, hcore, eri, spin_sq, max_davidson_cycles, nuclear_repulsion_energy, open_shell, transitions):
    print(f"Processing batch...", flush=True)
    sys.stdout.flush()
    enl_batch = enlarge_batch_from_transitions(batch, transitions)
    addresses = bitstring_matrix_to_ci_strs(enl_batch, open_shell=open_shell)
    print(f"Subspace dimension: {len(addresses[0]) * len(addresses[1])}")
    
    energy_sci, state_sci, avg_occs, spin = solve_fermion(
        enl_batch,
        hcore,
        eri,
        spin_sq=spin_sq,
        max_davidson=max_davidson_cycles,
    )
    energy_sci += nuclear_repulsion_energy
    occs_tmp = np.append(avg_occs[0], avg_occs[1])
    
    return energy_sci, spin, occs_tmp, state_sci.amplitudes, [state_sci.ci_strs_a,state_sci.ci_strs_b]


########################################## Trantitions setup ###########################################
from itertools import combinations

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
    
identity_transition = np.array([['I'] * (2 * norb)], dtype='<U1')
singles = create_transitions_single(norb)
transitions=np.vstack([singles, identity_transition])
########################################################################################################

rand_seed = 469420

for i in range(iterations):
    print(f"Starting configuration recovery iteration {i}", flush=True)

    if occupancies_bitwise is None:
        bs_mat_tmp = bitstring_matrix
        probs_arr_tmp = probs_array
    else:
        bs_mat_tmp, probs_arr_tmp = recover_configurations(
            bitstring_matrix,
            probs_array,
            occupancies_bitwise,
            n_elec_a,
            n_elec_b,
            rand_seed=rand_seed,
        )

    batches = postselect_and_subsample(
        bs_mat_tmp,
        probs_arr_tmp,
        hamming_right=n_elec_a,
        hamming_left=n_elec_b,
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
            process_batch_ray.remote(batches[k], hcore, eri, spin_sq, max_davidson_cycles, nuclear_repulsion_energy, open_shell, transitions)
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
with h5py.File(f'/media/storage/mabarroca/SQD_files/full/EXT-SQD_runs/{no}o/results_cp_coeff_ext.h5', 'w') as f:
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