import argparse
import numpy as np
import pyscf
from pyscf.tools.cubegen import *
from pyscf.pbc import gto
from ..utils.subroutines_twist import *
from ..utils.utils_classical_twist import *
import itertools
import sys,os
from pyscf.tools           import cubegen

#parser = argparse.ArgumentParser()
#parser.add_argument( "-i",  dest="xyz_file" )
#parser.add_argument( "-k",  dest="kpt" )
#parser.add_argument( "-d",  dest="dir" )
#parser.add_argument( "-t",  dest="threshold" ) #This value determines threshold for summing the product of mo_density and den_diff
#parser.add_argument( "-n",  dest="num_occ_orb" ) # from log1 output grep the line ([INPUT] num. electrons) and divided by 2 (120/2=60)

#parser.add_argument( "-ra",  dest="RA" )
#parser.add_argument( "-rb",  dest="RB" )
#parser.add_argument( "-rc",  dest="RC" )
#parser.add_argument( "-a",   dest="ALPHA" )
#parser.add_argument( "-b",   dest="BETA" )
#parser.add_argument( "-g",   dest="GAMMA" )

#args = parser.parse_args()

#from mpi4py import MPI              # import library
                                    # mpiexec -n 4 python mpi_example.py
#size = MPI.COMM_WORLD.Get_size()    # size: number of processes (n)
#rank = MPI.COMM_WORLD.Get_rank()    # rank: ID of a process     (0,...,n-1)
#name = MPI.Get_processor_name()     # name: name of the machine 
#comm = MPI.COMM_WORLD               # comm: communicator, group of processes involved in operations


####______VARIABLES TO CHANGE ________###
#####TH scratch    = './' #Folder to save the data, Step1 here is referring to the reactant geometry
scratch    = '../Densities/' #Folder to save the data, Step1 here is referring to the reactant geometry
#scratch    = './'+args.dir+'_k'+args.kpt+'/' #Folder to save the data
tag        = 'k0' #choose corresponding k point tag
#tag        = 'k'+args.kpt #choose corresponding k point tag
basis      = 'gth-dzv'
runtype    = 'dft'  #'rhf' # Select meanfield method between dft and rhf
####fn_str     = 'CO2_MOF_full_'+basis+'_'+runtype+'_'+tag
fn_str     = 'Li_reac/Li_reac_'+basis+'_'+runtype+'_'+tag
threshold   = 0.00001  #This value determines threshold for summing the product of mo_density and den_diff
num_occ_orb = 60
#num_occ_orb = int( args.num_occ_orb )

fn_contrast = scratch + fn_str + '_den_diff.cub'


#####TH
#threshold = float( args.threshold )  #This value determines threshold for summing the product of mo_density and den_diff

print('Threshold:',threshold)
print('k-point tag:', tag)


# a,b,c lengths of the three vectors; they form a right-handed cartesian basis
# alpha: angle between b and c
# beta:  angle between c and a 
# gamma: angle between a and b
#####TH R  = 12.7
#####TH Rz = 2


R  = 3.426817996
nk = [1,1,1] #k-point grid
ik = nk[0]*nk[1]*nk[2] #total number of k-points in the grid

psp        = 'gth-pbe'

cell                = gto.Cell()
#####cell.a              = produce_parallelepiped(a=R,b=R,c=2*R,alpha=90,beta=90,gamma=120)
cell.a              = produce_parallelepiped(a=3*R,b=3*R,c=20,alpha=90,beta=90,gamma=90)
cell.atom           = '../Li_reac.xyz'
#cell.atom           = [['H',(-0.788,-0.616,0)],['O',(0,0,0)],['H',(0.788,-0.616,0)]] #test molecule
cell.basis          = basis
cell.pseudo         = psp
cell.verbose        = 1
cell.exp_to_discard = 0.05 # removes very diffuse gaussians to avoid det(S) to diverge with a cutoff of 0.05 1/Angstrom**2
cell.max_memory     = 410000 ## Memory is in MB
cell.build()

num_orbitals = cell.nao

print('num_orbitals:', num_orbitals)

my_idx = [(k,orb) for m,(k,orb) in enumerate(itertools.product(range(ik),range(num_orbitals)))] # if m%size==rank]

### Make sure the orbitals are localized before calling them here
ovp_mat = np.zeros([ik,num_orbitals])
orb_ind = []

print('\nNon-zero entries in ovp_mat:')
print('k-pt,orb,ovp_value')
for k,orb in my_idx:
    fn_save = scratch + fn_str + '_rho_prod_'+str(orb)+'.npy'
    rho_prod = np.load(fn_save)
    ovp_mat[k,orb] = np.sum(rho_prod[rho_prod > threshold])
    if ovp_mat[k,orb] != 0:
        orb_ind.append([k,orb,ovp_mat[k,orb]])
        print(orb_ind[-1])
    #fn_cub = scratch + fn_str + '_rho_prod_'+str(orb)+'.cub'
    #ßcubegen.density(cell,fn_cub,rho_prod)

#ovp_mat = comm.reduce(ovp_mat, root=0) # sum over processes the various matrices M(root) = M1+M2+M3+...
#ovp_mat = comm.bcast(ovp_mat, root=0)  # then the root broadcasts M(root) to everyone
if len(orb_ind) == 0:
    print('[--, --, --]')
    print('\nNo non-zero entries in ovp_mat')
else:
    print('\nNum indices having non-zero values in ovp_mat:',len(orb_ind))
    min_vec = np.array(orb_ind)[:,1:]
    occ_vec = []
    vir_vec = []
    for i in range(len(orb_ind)):
       if min_vec[i,0] < num_occ_orb:
          occ_vec.append(min_vec[i,:])
       else:
          vir_vec.append(min_vec[i,:])
    occ_vec = np.array(occ_vec)
    vir_vec = np.array(vir_vec)

    if np.shape(occ_vec)[0] != 0:
       ind_sort_occ = np.argsort(occ_vec[:,1])[::-1]
       sorted_occ = occ_vec[ind_sort_occ,:]
       sorted_occ =  sorted_occ[:,0].astype(int)
       print('Sorted occ:\n',list(sorted_occ))
    else:
       print('Occupied list is empty')
    if np.shape(vir_vec)[0] != 0:
       ind_sort_vir = np.argsort(vir_vec[:,1])[::-1]
       sorted_vir = vir_vec[ind_sort_vir,:]
       sorted_vir =  sorted_vir[:,0].astype(int)
       print('Sorted vir:\n',list(sorted_vir))
    else:
       print('Virtual list is empty')

