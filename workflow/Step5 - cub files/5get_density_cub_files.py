#import argparse
import numpy as np
import hickle #( used hickle version 4.0.4 with h5py version 2.10.0)
import sys,os
import pyscf
from time import time
from pyscf.pbc             import gto,scf,dft,tools
from pyscf.pbc.tools.pbc   import super_cell
from pyscf.tools           import cubegen
from pyscf                 import lo
from ..utils.subroutines_twist import *
from ..utils.utils_classical_twist import *
from datetime              import datetime
from pyscf                 import ao2mo
from pyscf.scf             import ADIIS as adiis
# define the cell
# http://www.crystallography.net/cod/
# google "magnesium COD crystallography"
# http://www.crystallography.net/cod/9008506.html

time_stamp = datetime.today().strftime('%Y%m%d_%H%M%S')
print('Start time: {}'.format(time_stamp))
ta = time()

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
###List of 16 k-points used created from a (4,4,1) grid

k0 = np.array([[0.0,0.0,0.0]])             # gamma point 
k1 = np.array([[0.0,0.080855,0.0]])        # one of 2x2x1
k2 = np.array([[0.0,0.161711,0.0]])   # two of 2x2x1
k3 = np.array([[0.0,0.242566,0.0]])   # three of 2x2x1
k4 = np.array([[0.080855,0.0,0.0]])        #one of 4x4x1-2x2x1
k5 = np.array([[0.080855,0.080855,0.0]])        #two of 4x4x1-2x2x1
k6 = np.array([[0.080855,0.161711,0.0]])   #three of 4x4x1-2x2x1
k7 = np.array([[0.080855,0.242566,0.0]])   #four of 4x4x1-2x2x1
k8 = np.array([[0.161711,0.0,0.0]])   #five of 4x4x1-2x2x1
k9 = np.array([[0.161711,0.080855,0.0]])   #six of 4x4x1-2x2x1
k10 = np.array([[0.161711,0.161711,0.0]])  #seven of 4x4x1-2x2x1
k11 = np.array([[0.161711,0.242566,0.0]])  #eight of 4x4x1-2x2x1
k12 = np.array([[0.242566,0.0,0.0]])  #nine of 4x4x1-2x2x1
k13 = np.array([[0.242566,0.080855,0.0]])  #ten of 4x4x1-2x2x1
k14 = np.array([[0.242566,0.161711,0.0 ]])  #eleven of 4x4x1-2x2x1
k15 = np.array([[0.242566,0.242566,0.0 ]])  #twelve of 4x4x1-2x2x1
####______VARIABLES TO CHANGE ________###
scratch    = '../Densities/' #Folder to save the data
kpts       = k0  #choose which k-point 
tag        = 'k0' #choose corresponding k point tag
basis      = 'gth-dzv'
runtype    = 'dft'  #'rhf' # Select meanfield method between dft and rhf
fn_str_slab     = 'Li_slab/Li_slab_'+basis+'_'+runtype+'_'+tag
fn_str_full     = 'Li_reac/Li_reac_'+basis+'_'+runtype+'_'+tag
fn_str_adsorbate     = 'Li_adsorbate/Li_adsorbate_'+basis+'_'+runtype+'_'+tag
####__________________________###

functional = 'pbe,pbe'
basis      =  basis
psp        = 'gth-pbe'

#######
#SLAB
#######

cell_slab                = gto.Cell()
cell_slab.a              = produce_parallelepiped(a=3*R,b=3*R,c=20,alpha=90,beta=90,gamma=90)
cell_slab.atom           ="../Li_slab.xyz"
# cell_slab.atom           = [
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
#                         ["Li",(  9.42375,    9.42375,   11.04023)] 
#                        ] 

#cell.atom           = [['H',(-0.788,-0.616,0)],['O',(0,0,0)],['H',(0.788,-0.616,0)]] #test molecule

cell_slab.basis          = basis
cell_slab.pseudo         = psp
cell_slab.verbose        = 5
cell_slab.precision      = 1e-25 #PYSCF suggested values
#cell.rcut           = 40 #Pyscf suggested values
cell_slab.exp_to_discard = 0.05 # removes very diffuse gaussians to avoid det(S) to diverge with a cutoff of 0.05 1/Angstrom**2
cell_slab.max_memory     = 512000 ## Memory is in MB
cell_slab.build()

print("orbitals, particles in the slab cell (alpha,beta) ",cell_slab.nao_nr(),(cell_slab.nelectron+cell_slab.spin)//2,(cell_slab.nelectron-cell_slab.spin)//2)

dm_slab = np.load(scratch+fn_str_slab+'_1rdm.npy')

for k in range(ik):
    cubegen.density(cell_slab,scratch+fn_str_slab+'_'+str(k)+'_1rdm.cub',dm_slab[k,:,:]) 

#######
#Adsorbate
#######


cell_ads               = gto.Cell()
cell_ads.a              = produce_parallelepiped(a=3*R,b=3*R,c=20,alpha=90,beta=90,gamma=90)
cell_ads.atom           ="../ad_atoms.xyz"
# cell_ads.atom           = [
#                         ["O",(  5.99693,    5.99693,   12.90000)], 
#                         ["O",(  6.09974,    6.09974,   14.10000)]
#                        ] 

#cell.atom           = [['H',(-0.788,-0.616,0)],['O',(0,0,0)],['H',(0.788,-0.616,0)]] #test molecule

cell_ads.basis          = basis
cell_ads.pseudo         = psp
cell_ads.verbose        = 5
cell_ads.precision      = 1e-25 #PYSCF suggested values
#cell.rcut           = 40 #Pyscf suggested values
cell_ads.exp_to_discard = 0.05 # removes very diffuse gaussians to avoid det(S) to diverge with a cutoff of 0.05 1/Angstrom**2
cell_ads.max_memory     = 512000 ## Memory is in MB
cell_ads.build()

dm_adsorbate = np.load(scratch+fn_str_adsorbate+'_1rdm.npy')
for k in range(ik):
    cubegen.density(cell_ads,scratch+fn_str_adsorbate+'_'+str(k)+'_1rdm.cub',dm_adsorbate[k,:,:])

print("orbitals, particles in the adsorbate cell (alpha,beta) ",cell_ads.nao_nr(),(cell_ads.nelectron+cell_ads.spin)//2,(cell_ads.nelectron-cell_ads.spin)//2)

#######
#Full
#######

cell_full                = gto.Cell()
cell_full.a              = produce_parallelepiped(a=3*R,b=3*R,c=20,alpha=90,beta=90,gamma=90)
cell_full.atom           ="../Li_reac.xyz"
# cell_full.atom           = [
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
cell_full.basis          = basis
cell_full.pseudo         = psp
cell_full.verbose        = 5
cell_full.precision      = 1e-25 #PYSCF suggested values
#cell.rcut           = 40 #Pyscf suggested values
cell_full.exp_to_discard = 0.05 # removes very diffuse gaussians to avoid det(S) to diverge with a cutoff of 0.05 1/Angstrom**2
cell_full.max_memory     = 512000 ## Memory is in MB
cell_full.build()

print("orbitals, particles in the full cell (alpha,beta) ",cell_full.nao_nr(),(cell_full.nelectron+cell_full.spin)//2,(cell_full.nelectron-cell_full.spin)//2)


dm_full=np.load(scratch+fn_str_full+'_1rdm.npy')

for k in range(ik):
    cubegen.density(cell_full,scratch+fn_str_full+'_'+str(k)+'_1rdm.cub',dm_full[k,:,:])

# perform a mean-field calculation
# k points: Monkhorst-Pack mesh k(ix,iy,iz) = ix/Nx bx + iy/Ny by + iz/Nz bz, ix=0...Nx-1 iy=0...Ny-1 iz=0...Nz-1 
# k points are stored in a matrix 
# M(0,:) = (k_0x,k_0y,k_0z)
# M(1,:) = (k_1x,k_1y,k_1z)
# M(r,:) = (k_rx,k_ry,k_rz)

## If a k-point is not selected from the list, then uncomment the commands below to generate k-points
#kpts = cell.make_kpts(nk)

#print_k_points(kpts) #prints k points in a table

#exit()
# dm_slab = np.load(scratch_slab+fn_str+'_1rdm.npy')
# dm_adsorbate = np.load(scratch_adsorabte+fn_str+'_1rdm.npy')
# dm_full=np.load(scratch+_fullfn_str+'_1rdm.npy')
    
# for k in range(ik):
#     cubegen.density(cell_slab,scratch+fn_str_slab+'_'+str(k)+'_1rdm.cub',dm_slab[k,:,:]) 
#     cubegen.density(cell_adsorbate,scratch+fn_str_adsorbate+'_'+str(k)+'_1rdm.cub',dm_adsorbate[k,:,:])
#     cubegen.density(cell_full,scratch+fn_str_full+'_'+str(k)+'_1rdm.cub',dm_full[k,:,:])
#     # Save the density of the created one particle orbitals


