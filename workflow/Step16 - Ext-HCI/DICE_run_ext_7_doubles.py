import pyscf
import pyscf.mcscf
import ffsim
import math 
import h5py
import hickle

from time import time
import time as time_module
import numpy as np
from pyscf.pbc import gto
import itertools
import os
import sys
os.environ['JAX_PLATFORMS'] = 'cpu'
import ray

RAY_PORT=20022
num_batches=1
iterations = 1
n_batches = num_batches
checkpoint_interval = num_batches
samples_per_batch = 33

ray.init(address="auto")
#context=ray.init(dashboard_port=RAY_PORT+1,include_dashboard=True,dashboard_host='0.0.0.0',object_store_memory=100_000_000_000,
#                 num_cpus=num_cpus,num_gpus=0,_temp_dir='/home/mabarroca/temp_ray')
#print(context.dashboard_url)
os.environ['JAX_PLATFORMS'] = 'cpu'

from qiskit_nature.second_q.operators.tensor_ordering import to_physicist_ordering

threshold_single = 1e-2        # keep determinant, spawn singles (+I)
threshold_double = 1e-1        # additionally spawn doubles

#####LOADING HAMILTONIAN INFO #############################

scratch    = '/home/mabarroca/lithium_surface_reactions/Hams/'
tag        = 'k0'
basis      = 'gth-dzv'
runtype    = 'dft'
fn_str     = 'Li_full/'+basis+'_'+runtype+'_'+tag
fn_save    = 'Li_full/CCSD_act_space/Li_full_'+basis+'_'+runtype+'_'+tag
fn_load    = 'Li_full/NOs/'+basis+'_'+runtype+'_'+tag
no=25

print('k-point tag:', tag)

t0 = time()
ints = hickle.load(scratch+fn_str+f'_HFtrans_7_NO_{no}.h5')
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

t2=ccsd.t2
t1=ccsd.t1

########################################## Removing configs from prvious SQD run#######################

import numpy as np
import h5py
import os

final_file = f'/media/storage/mabarroca/SQD_files/full/HCI_runs/{no}o/DICE_HCI_7.h5'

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
        e_hist = f['e_hist']
        occupancy_hist = f['occupancy_hist'][:]

        final_data = {}
        if 'final_iteration_data' in f:
            grp = f['final_iteration_data']

            final_data = {}
            ci_key = f'ci_coeffs'
            alpha_key = f'addresses_alpha'
            beta_key = f'addresses_beta'

            final_data['ci_coeffs'] = grp[ci_key][:]
            final_data['addresses_alpha'] = grp[alpha_key][:]
            final_data['addresses_beta'] = grp[beta_key][:]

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

# Load all data
e_hist, occupancy_hist, final_data = load_final_results(final_file)

# Determine overall norb, n_elec_a, n_elec_b, Might be unnecessary if these are already known.
# Assume that all batches have the same number of orbitals and electrons
# Use the first batch with data as representative

addresses_alpha_rep = final_data['addresses_alpha']
addresses_beta_rep = final_data['addresses_beta']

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

ci_coeffs = final_data['ci_coeffs']
addresses_alpha = final_data['addresses_alpha']
addresses_beta = final_data['addresses_beta']


# Ensure that the current batch has the same number of orbitals
current_max_address = 0
if len(addresses_alpha) > 0:
    current_max_address = max(current_max_address, addresses_alpha.max())
if len(addresses_beta) > 0:
    current_max_address = max(current_max_address, addresses_beta.max())

current_norb = int(current_max_address).bit_length() if current_max_address > 0 else 1
if current_norb != norb:
    print(f"Different number of orbitals ({current_norb}) than expected ({norb}). Skipping.")
# Filter configurations in the current batch
filtered_configurations_idx, filtered_coeffs = filter_configurations(ci_coeffs, threshold_single)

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

########################################## Trantitions setup ###########################################
from itertools import combinations

from itertools import combinations

def create_double_transitions_window(norb,
                                     occ_window,   # list[int]  in   0 …  norb-1
                                     virt_window   # list[int]  in   0 …  norb-1
                                    ):
    """
    Build only those |ij⟩→|ab⟩ doubles where
        i,j  ∈ occ_window   (occupied indices)
        a,b  ∈ virt_window  (virtual  indices)

    The window is applied symmetrically to the β spin sector by
    adding +norb to every index.
    """
    transitions = []

    # helper to write one transition row
    def _push(row, r1, r2, c1, c2):
        tr = ['I'] * (2 * norb)
        tr[r1] = tr[r2] = '-'
        tr[c1] = tr[c2] = '+'
        transitions.append(tr)

    # -------- αα or ββ (within same spin) -------------------------
    for i, j in combinations(occ_window, 2):
        for a, b in combinations(virt_window, 2):
            if len({i, j, a, b}) < 4:
                continue
            _push(transitions, i, j, a, b)               # αα
            _push(transitions, i+norb, j+norb,            # ββ
                               a+norb,   b+norb)

    # -------- αβ (across spin) -----------------------------------
    for i in occ_window:
        for a in virt_window:
            for j in [j+norb for j in occ_window]:
                for b in [b+norb for b in virt_window]:
                    if len({i, a, j, b}) < 4:
                        continue
                    _push(transitions, i, j, a, b)        # -i↓j +a↓b

    return np.array(transitions, dtype='<U1')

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


# Build bitstring_matrix and probs_array from merged configurations
# ---------- convert → matrix + coeff vector ----------------------
bitstring_matrix, probs_array, coeff_arr = build_bitstring_matrix_and_probs(
        merged_configs, norb, return_coeffs=True  # helper tweak below
)

high_mask       = np.abs(coeff_arr) >= threshold_double
bit_high        = bitstring_matrix[high_mask]     # parents that get doubles
bit_low         = bitstring_matrix[~high_mask]    # parents that get singles
print(f"parents: {len(bitstring_matrix)}   "
      f"(high: {len(bit_high)}, low: {len(bit_low)})")

from qiskit_addon_sqd.fermion import enlarge_batch_from_transitions, bitstring_matrix_to_ci_strs
# transition tables (build once!)
IDENTITY  = np.array([['I'] * (2 * norb)], dtype='<U1')
SINGLES   = create_transitions_single(norb)
DOUBLES   = create_all_double_transitions(norb)

occ_window  = [i for i, occ in enumerate(occupancy_hist[:norb])
                        if 0.01 < occ < 0.95][:na]
virt_window = [i for i, occ in enumerate(occupancy_hist[:norb])
                        if    0.005 < occ < 0.01][-(norb-na):]
#occ_window  =[4,5,6]
#virt_window =[7,8,9]
doubles_win = create_double_transitions_window(
                  norb, occ_window, virt_window)

TRANS_SINGLES  = np.vstack([SINGLES, IDENTITY])
TRANS_DOUBLES  = np.vstack([SINGLES, DOUBLES, IDENTITY])

batch_low  = enlarge_batch_from_transitions(bit_low,  TRANS_SINGLES)
batch_high = enlarge_batch_from_transitions(bit_high, TRANS_DOUBLES)

bitstring_matrix = np.unique(np.vstack([batch_low, batch_high]), axis=0)
#bitstring_matrix = enlarge_batch_from_transitions(bitstring_matrix,  TRANS_SINGLES)
ci_strs=bitstring_matrix_to_ci_strs(bitstring_matrix)

print("Final bitstring_matrix shape:", bitstring_matrix.shape)
print("Final probs_array shape:", probs_array.shape)
print("Sum of probs_array:", probs_array.sum())

from qiskit_addon_dice_solver import solve_fermion, solve_hci

e_hist = np.zeros((iterations, n_batches))
s_hist = np.zeros((iterations, n_batches))
occupancy_hist = np.zeros((iterations, 2 * num_orbitals))
occupancies_bitwise = None

# Prepare variable-length string dtype


@ray.remote(num_cpus=32)
def process_batch_ray(hcore, eri,norb,nelec, nuclear_repulsion_energy, open_shell):
    print(f"Processing batch...", flush=True)
    sys.stdout.flush()
    
    energy_sci, state_sci, avg_occs = solve_hci(
        hcore,
        eri,
        ci_strs=ci_strs,
        norb=norb,
        nelec=nelec,
        max_iter=80,
        mpirun_options=["-n", "32"],
        temp_dir="/media/storage/mabarroca/tmp"
    )
    energy_sci += nuclear_repulsion_energy
    occs_tmp = np.append(avg_occs[0], avg_occs[1])
    
    return energy_sci, occs_tmp, state_sci.amplitudes, [state_sci.ci_strs_a,state_sci.ci_strs_b]

rand_seed = 469420


time_module.sleep(5)
# Now submit the Ray task
ref = process_batch_ray.remote(
    hcore,
    eri,
    norb,
    nelec,
    nuclear_repulsion_energy,
    open_shell
)

result = ray.get(ref)
e_tmp, occs_tmp, ci_coeffs_sci, addresses = result
ci_coeffs_list = ci_coeffs_sci
addresses_list = addresses

print(e_tmp)
print(ci_coeffs_sci)

avg_occupancy = np.mean(occs_tmp, axis=0)



# Save final results including addresses and ci_coeffs
# Since these arrays differ per batch, we store them similarly in a final results file.
with h5py.File(f'/media/storage/mabarroca/SQD_files/full/HCI_runs/{no}o/DICE_HCI_ext_7_doubles.h5', 'w') as f:
    f.create_dataset('e_hist', data=e_tmp)
    f.create_dataset('occupancy_hist', data=occs_tmp)
    # Also store final ci_coeffs and addresses from last iteration
    # They are lists of length n_batches
    grp = f.create_group('final_iteration_data')
    # Only store if not None
    if ci_coeffs_list is not None:
        grp.create_dataset(f'ci_coeffs', data=ci_coeffs_list)
        grp.create_dataset(f'addresses_alpha', data=addresses_list[0])#, dtype=vlen_str_dtype)
        grp.create_dataset(f'addresses_beta', data=addresses_list[1])#, dtype=vlen_str_dtype)

ray.shutdown()
