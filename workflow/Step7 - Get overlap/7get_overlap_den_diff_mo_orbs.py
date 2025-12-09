import argparse
import numpy as np
import pyscf
from pyscf.tools.cubegen import *
from pyscf.pbc import gto
from ..utils.subroutines_twist import *
from ..utils.utils_classical_twist import *
import itertools
import sys,os


#from mpi4py import MPI              # import library
                                    # mpiexec -n 4 python mpi_example.py
#size = MPI.COMM_WORLD.Get_size()    # size: number of processes (n)
#rank = MPI.COMM_WORLD.Get_rank()    # rank: ID of a process     (0,...,n-1)
#name = MPI.Get_processor_name()     # name: name of the machine 
#comm = MPI.COMM_WORLD               # comm: communicator, group of processes involved in operations


####______VARIABLES TO CHANGE ________###
scratch    = '../Densities/' #Folder to save the data, Step1 here is referring to the reactant geometry
tag        = 'k0' #choose corresponding k point tag
#tag        = 'k'+args.kpt #choose corresponding k point tag
basis      = 'gth-dzv'
runtype    = 'dft'  #'rhf' # Select meanfield method between dft and rhf
fn_str     = 'Li_reac/Li_reac_'+basis+'_'+runtype+'_'+tag

print('k-point tag:', tag)

fn_contrast = scratch + fn_str + '_den_diff.cub'

# a,b,c lengths of the three vectors; they form a right-handed cartesian basis
# alpha: angle between b and c
# beta:  angle between c and a 
# gamma: angle between a and b

R  = 3.426817996
nk = [1,1,1] #k-point grid
ik = nk[0]*nk[1]*nk[2] #total number of k-points in the grid

psp        = 'gth-pbe'

cell                = gto.Cell()
cell.a              = produce_parallelepiped(a=3*R,b=3*R,c=20,alpha=90,beta=90,gamma=90)
cell.atom           ="../Li_reac.xyz"
# cell.atom           = [
#                         ["Li",(0.85670  ,  0.85670  ,  5.90000  )],
#                         ["Li",( 0.85670 ,   0.85670 ,   9.32682 )],
#                         ["Li",(  0.85670,    4.28352,    5.90000)],
#                         ["Li",(  0.85670,    4.28352,    9.32682)],
#                         ["Li",(  0.85670,    7.71034,    5.90000)],
#                         ["Li",(  0.85670,    7.71034,    9.32682)],
#                         ["Li",(  4.28352,    0.85670,    5.90000)],
#                         ["Li",(  4.28352,    0.85670,    9.32682)],
#                         ["Li",(  4.28352,    4.28352,    5.90000)], 
#                         ["Li",(  4.28352,    4.28352,    9.32682)], 
#                         ["Li",(  4.28352,    7.71034,    5.90000)], 
#                         ["Li",(  4.28352,    7.71034,    9.32682)], 
#                         ["Li",(  7.71034,    0.85670,    5.90000)], 
#                         ["Li",(  7.71034,    0.85670,    9.32682)], 
#                         ["Li",(  7.71034,    4.28352,    5.90000)], 
#                         ["Li",(  7.71034,    4.28352,    9.32682)], 
#                         ["Li",(  7.71034,    7.71034,    5.90000)], 
#                         ["Li",(  7.71034,    7.71034,    9.32682)], 
#                         ["Li",(  2.57011,    2.57011,    7.61341)], 
#                         ["Li",(  2.57011,    2.57011,   11.04023)], 
#                         ["Li",(  2.57011,    5.99693,    7.61341)], 
#                         ["Li",(  2.57011,    5.99693,   11.04023)], 
#                         ["Li",(  2.57011,    9.42375,    7.61341)], 
#                         ["Li",(  2.57011,    9.42375,   11.04023)], 
#                         ["Li",(  5.99693,    2.57011,    7.61341)], 
#                         ["Li",(  5.99693,    2.57011,   11.04023)], 
#                         ["Li",(  5.99693,    5.99693,    7.61341)], 
#                         ["Li",(  5.99693,    5.99693,   11.04023)], 
#                         ["Li",(  5.99693,    9.42375,    7.61341)], 
#                         ["Li",(  5.99693,    9.42375,   11.04023)], 
#                         ["Li",(  9.42375,    2.57011,    7.61341)], 
#                         ["Li",(  9.42375,    2.57011,   11.04023)], 
#                         ["Li",(  9.42375,    5.99693,    7.61341)], 
#                         ["Li",(  9.42375,    5.99693,   11.04023)], 
#                         ["Li",(  9.42375,    9.42375,    7.61341)], 
#                         ["Li",(  9.42375,    9.42375,   11.04023)],
#                         ["O",(  5.99693,    5.99693,   12.90000)], 
#                         ["O",(  6.09974,    6.09974,   14.10000)] 
#                        ] 
#cell.atom           = [['H',(-0.788,-0.616,0)],['O',(0,0,0)],['H',(0.788,-0.616,0)]] #test molecule
cell.basis          = basis
cell.pseudo         = psp
cell.verbose        = 1
cell.exp_to_discard = 0.05 # removes very diffuse gaussians to avoid det(S) to diverge with a cutoff of 0.05 1/Angstrom**2
cell.max_memory     = 410000 ## Memory is in MB
cell.build()

cube = Cube(cell)
rho_contrast = cube.read(fn_contrast)

num_orbitals = cell.nao
print('num_orbitals:', num_orbitals)

my_idx = [(k,orb) for m,(k,orb) in enumerate(itertools.product(range(ik),range(num_orbitals)))] # if m%size==rank]

for k,orb in my_idx:
#####TH    fn = scratch + fn_str +'_mo_loc_PM_'+'_'+str(orb)+'.cub'
    fn = scratch + fn_str +'_mo_loc_PM_'+str(orb)+'.cub'    
    rho_mo = cube.read(fn)
    rho_mo = np.absolute(rho_mo)
    rho_mo = np.square(rho_mo)
    rho_prod = np.sqrt(np.absolute(np.multiply(rho_mo,rho_contrast)))

    fn_save = scratch + fn_str + '_rho_prod_'+str(orb)+'.npy'
    np.save(fn_save,rho_prod)
