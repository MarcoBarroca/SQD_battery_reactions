import numpy as np
from pyscf.pbc import gto
from ..utils.subroutines_twist import *
from ..utils.utils_classical_twist import *
from pyscf.tools import cubegen
#import argparse

####______VARIABLES TO CHANGE ________###
scratch    = '../Densities/' #Folder to save the data, Step1 here is referring to the reactant geometry
tag        = 'k0' #choose corresponding k point tag
basis      = 'gth-dzv'
runtype    = 'dft' # Select meanfield method between dft and rhf
fn_str_full          = 'Li_reac/Li_reac_'+basis+'_'+runtype+'_'+tag
fn_str_slab          = 'Li_slab/Li_slab_'+basis+'_'+runtype+'_'+tag
fn_str_adsorbate     = 'Li_adsorbate/Li_adsorbate_'+basis+'_'+runtype+'_'+tag

####__________________________###
##Note: It is assumed that only single-k-point densities are provided obtained from
# single k-point calculations.  
full_rho         = np.load(scratch + fn_str_full + '_1rdm.npy',allow_pickle = True)
slab_rho         = np.load(scratch + fn_str_slab + '_1rdm.npy',allow_pickle = True)
adsorbate_rho    = np.load(scratch + fn_str_adsorbate + '_1rdm.npy',allow_pickle = True)

if len(np.shape(adsorbate_rho)) ==4:
    print('Adsorbate density provided was calculated in the unrestricted formalism')
    print('Adsorbate den shape unrestricted:',np.shape(adsorbate_rho))
    adsorbate_rho_unrestricted = adsorbate_rho[0,0,:,:]+adsorbate_rho[1,0,:,:]
    adsorbate_rho =  adsorbate_rho_unrestricted

if len(np.shape(adsorbate_rho)) ==3:
    print('Adsorbate density provided was calculated in the restricted formalism')
    print('Adsorbate den shape restricted:',np.shape(adsorbate_rho))
    adsorbate_rho = adsorbate_rho[0,:,:]

full_rho     = full_rho[0,:,:]
slab_rho     = slab_rho[0,:,:]

dim_full_rho = np.shape(full_rho)
dim_slab_rho = np.shape(slab_rho)
dim_adsorbate_rho  = np.shape(adsorbate_rho)

print('shape of full density:', dim_full_rho)
print('shape of slab only density:', dim_slab_rho)
print('shape of adsorbate only density:', dim_adsorbate_rho)

assert dim_full_rho[0]==dim_slab_rho[0]+dim_adsorbate_rho[0]
assert dim_full_rho[1]==dim_slab_rho[1]+dim_adsorbate_rho[1]
assert dim_full_rho[0]==dim_full_rho[1]

len_slab_AO = np.shape(slab_rho)[1]
len_adsorbate_AO = np.shape(adsorbate_rho)[1]

print('length_slab_AO:',len_slab_AO)
print('length_adsorbate_AO:',len_adsorbate_AO)

rho_ind = np.zeros(dim_full_rho,dtype = 'complex')

rho_ind[:len_slab_AO,:len_slab_AO] = slab_rho
rho_ind[len_slab_AO:,len_slab_AO:] = adsorbate_rho

rho_left = full_rho - rho_ind

# parser = argparse.ArgumentParser()
# parser.add_argument( "-i",  dest="xyz_file" )
# args = parser.parse_args()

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
cell.verbose        = 5
cell.precision      = 1e-25 #PYSCF suggested values
#cell.rcut           = 40 #Pyscf suggested values
cell.exp_to_discard = 0.05 # removes very diffuse gaussians to avoid det(S) to diverge with a cutoff of 0.05 1/Angstrom**2
cell.max_memory     = 512000 ## Memory is in MB
cell.build()

cubegen.density(cell,scratch +fn_str_full +'_den_diff.cub',rho_left)
