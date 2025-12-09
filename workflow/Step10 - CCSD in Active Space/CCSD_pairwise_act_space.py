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
fn_str     = 'Li_full/Li_full_'+basis+'_'+runtype+'_'+tag
fn_save     = 'Li_full/CCSD_act_space/Li_full_'+basis+'_'+runtype+'_'+tag

print('k-point tag:', tag)

####___________________________________###

t0 = time()
ao_ints = hickle.load(scratch+fn_str+'_loc_PM.h5')
t1 = time()
print('Time taken to load the ao_int file in sec:',t1-t0)

print_ao_integrals(ao_ints)

t0 = time()
Ehf = reconstruct_HF_energy(ao_ints); print("E(HF) - E(HF,MO) = ",np.abs(Ehf-ao_ints['E_hf']))
t1 = time()
print('Time taken to re-construct HF energy in sec:',t1-t0)


active_space =np.load(scratch+fn_save+'_pairwise_act_space_b.npy').tolist()


active_orbitals=[
active_space[:2],
active_space[:4],
active_space[:6],
active_space[:8],
active_space[:16],
active_space[:20],
active_space[:30],
active_space[:40],
active_space[:50],
active_space[:100],
active_space[:150],
active_space[:200],
active_space[:249],
]
res_f={}
res_f['E_scf']=[]
res_f['E_mp2']=[]
res_f['E_ccsd']=[]
for i in range(len(active_orbitals)):
    print('Current orbitals:',active_orbitals[i])
    ao_ints = hickle.load(scratch+fn_str+'_loc_PM.h5')
    construct_active_space(ao_ints,active_orbitals[i])
    res = CCSD_act_space(ao_ints)
    SCF  = res['E_scf']
    MP2  = res['E_mp2']
    CCSD = res['E_ccsd']
    res_f['E_scf'].append(SCF)
    res_f['E_mp2'].append(MP2)
    res_f['E_ccsd'].append(CCSD)
#act_orbs[i,j] = active_orbitals

    print('SCF:',SCF)
    print('MP2:',MP2)
    print('CCSD:',CCSD)
#print('act_orbs:',active_orbitals)

# SCF = comm.reduce(SCF, root=0) # sum over processes the various matrices M(root) = M1+M2+M3+...
# SCF = comm.bcast(SCF, root=0)  # then the root broadcasts M(root) to everyone
# MP2 = comm.reduce(MP2, root=0) # sum over processes the various matrices M(root) = M1+M2+M3+...
# MP2 = comm.bcast(MP2, root=0)  # then the root broadcasts M(root) to everyone
# CCSD = comm.reduce(CCSD, root=0) # sum over processes the various matrices M(root) = M1+M2+M3+...
# CCSD = comm.bcast(CCSD, root=0)  # then the root broadcasts M(root) to everyone
# act_orbs = comm.reduce(act_orbs, root=0) # sum over processes the various matrices M(root) = M1+M2+M3+...
# act_orbs = comm.bcast(act_orbs, root=0)  # then the root broadcasts M(root) to everyone



np.save(scratch+fn_save+f'_pairwise_act_space_SCF_b.npy',res_f['E_scf'] )
np.save(scratch+fn_save+f'_pairwise_act_space_MP2_b.npy', res_f['E_mp2'])
np.save(scratch+fn_save+f'_pairwise_act_space_CCSD_b.npy',res_f['E_ccsd'])
    #np.save(scratch+fn_save+'_NO_occupation.npy', noons)
   # np.save(scratch+fn_save+'_NO_no.npy', nat_o)
print('Saving files complete')
