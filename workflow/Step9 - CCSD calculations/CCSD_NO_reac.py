import hickle
from subroutines_twist import *
from time import time
import numpy 
from pyscf.pbc import gto
import itertools
#from mpi4py import MPI
# mpiexec -n 4 python mpi_example.py

#size = MPI.COMM_WORLD.Get_size()    # size: number of processes (n)
#rank = MPI.COMM_WORLD.Get_rank()    # rank: ID of a process     (0,...,n-1)
#name = MPI.Get_processor_name()     # name: name of the machine 
#comm = MPI.COMM_WORLD               # comm: communicator, group of processes involved in operations

####______VARIABLES TO CHANGE ________###
scratch    = '../Densities/' #Folder to save the data, Step1 here is referring to the reactant geometry
tag        = 'k0' #choose corresponding k point tag
basis      = 'gth-dzv'
runtype    = 'dft'  #'rhf' # Select meanfield method between dft and rhf
fn_str     = 'Li_reac/Li_reac_'+basis+'_'+runtype+'_'+tag
fn_save     = 'Li_reac/NOs/Li_reac_'+basis+'_'+runtype+'_'+tag

print('k-point tag:', tag)

####___________________________________###

t0 = time()
ao_ints = hickle.load(scratch+fn_str+'_loc_PM.h5')
t1 = time()
print('Time taken to load the ao_int file in sec:',t1-t0)

print_ao_integrals(ao_ints)

# t0 = time()
# Ehf = reconstruct_HF_energy(ao_ints); print("E(HF) - E(HF,MO) = ",np.abs(Ehf-ao_ints['E_hf']))
# t1 = time()
# print('Time taken to re-construct HF energy in sec:',t1-t0)

occ_reac = list(np.load('occ_list_reac_b.npy'))
vir_reac = list(np.load('vir_list_reac_b.npy'))

occ = occ_reac
vir = vir_reac
print('No. occ orbs:', len(occ))
print('No. vir orbs:', len(vir))

occ.extend(vir)
active_orbitals = occ
print('Current orbitals:',active_orbitals)
construct_active_space(ao_ints,active_orbitals)
res = to_natural_orbitals_mine(ao_ints,scratch+fn_save+'ao_ints_mine_b.h5')
#res, n_cc,UU,C_cc = get_active_space_info_NO(ao_ints)
SCF  = res['E_scf']
MP2  = res['E_mp2']
CCSD = res['E_ccsd']
#act_orbs[i,j] = active_orbitals

print('SCF:',SCF)
#print('MP2:',MP2)
print('CCSD:',CCSD)
print('act_orbs:',active_orbitals)

# SCF = comm.reduce(SCF, root=0) # sum over processes the various matrices M(root) = M1+M2+M3+...
# SCF = comm.bcast(SCF, root=0)  # then the root broadcasts M(root) to everyone
# MP2 = comm.reduce(MP2, root=0) # sum over processes the various matrices M(root) = M1+M2+M3+...
# MP2 = comm.bcast(MP2, root=0)  # then the root broadcasts M(root) to everyone
# CCSD = comm.reduce(CCSD, root=0) # sum over processes the various matrices M(root) = M1+M2+M3+...
# CCSD = comm.bcast(CCSD, root=0)  # then the root broadcasts M(root) to everyone
# act_orbs = comm.reduce(act_orbs, root=0) # sum over processes the various matrices M(root) = M1+M2+M3+...
# act_orbs = comm.bcast(act_orbs, root=0)  # then the root broadcasts M(root) to everyone



np.save(scratch+fn_save+'_NO_SCF_mine_b.npy', SCF)
np.save(scratch+fn_save+'_NO_MP2_mine_b.npy', MP2)
np.save(scratch+fn_save+'_NO_CCSD_mine_b.npy', CCSD)
#np.save(scratch+fn_save+'_NO_occupation.npy', n_cc)
#np.save(scratch+fn_save+'_NO_no.npy', UU)
#to_natural_orbitals(ao_ints,C_cc,scratch+fn_save+'ao_ints.h5')
print('Saving files complete')
