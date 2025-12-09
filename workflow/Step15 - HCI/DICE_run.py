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

#####LOADING HAMILTONIAN INFO #############################

scratch    = '/home/mabarroca/lithium_surface_reactions/Hams/'
tag        = 'k0'
basis      = 'gth-dzv'
runtype    = 'dft'
fn_str     = 'Li_full/Li_full_'+basis+'_'+runtype+'_'+tag
fn_save    = 'Li_full/CCSD_act_space/Li_full_'+basis+'_'+runtype+'_'+tag
fn_load    = 'Li_full/NOs/Li_full_'+basis+'_'+runtype+'_'+tag
no=27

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



from qiskit_addon_sqd.fermion import  bitstring_matrix_to_ci_strs, flip_orbital_occupancies
from qiskit_addon_dice_solver import solve_fermion, solve_hci

e_hist = np.zeros((iterations, n_batches))
s_hist = np.zeros((iterations, n_batches))
occupancy_hist = np.zeros((iterations, 2 * num_orbitals))
occupancies_bitwise = None

# Prepare variable-length string dtype


@ray.remote(num_cpus=24)
def process_batch_ray(hcore, eri,norb,nelec, nuclear_repulsion_energy, open_shell):
    print(f"Processing batch...", flush=True)
    sys.stdout.flush()
    
    energy_sci, state_sci, avg_occs = solve_hci(
        hcore,
        eri,
        norb=norb,
        nelec=nelec,
        max_iter=80,
        mpirun_options=["-n", "24"],
        temp_dir="/home/mabarroca/lithium_surface_reactions/temp_dice",
        clean_temp_dir= False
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
with h5py.File(f'/media/storage/mabarroca/SQD_files/full/HCI_runs/{no}o/DICE_HCI.h5', 'w') as f:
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
