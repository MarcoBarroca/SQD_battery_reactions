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

# define the cell
# https://materialsproject.org/materials/mp-135#surface_energies

time_stamp = datetime.today().strftime('%Y%m%d_%H%M%S')
print('Start time: {}'.format(time_stamp))
ta = time()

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
scratch    = 'Step1_dzv_k0/' #Folder to save the data, Step1 here is referring to the reactant geometry
kpts       = k0  #choose which k-point 
tag        = 'k0_open_shell' #choose corresponding k point tag
basis      = 'gth-dzv'
runtype    = 'dft'  #'rhf' # Select meanfield method between dft and rhf
fn_str     = 'Li_full_'+basis+'_'+runtype+'_'+tag

####__________________________###

functional = 'pbe,pbe'
basis      =  basis
psp        = 'gth-pbe'

cell                = gto.Cell()
cell.a              = produce_parallelepiped(a=3*R,b=3*R,c=20,alpha=90,beta=90,gamma=90)
cell.atom           = '../Li_full.xyz'
# [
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

print("orbitals, particles in the cell (alpha,beta) ",cell.nao_nr(),(cell.nelectron+cell.spin)//2,(cell.nelectron-cell.spin)//2)

# perform a mean-field calculation
# k points: Monkhorst-Pack mesh k(ix,iy,iz) = ix/Nx bx + iy/Ny by + iz/Nz bz, ix=0...Nx-1 iy=0...Ny-1 iz=0...Nz-1 
# k points are stored in a matrix 
# M(0,:) = (k_0x,k_0y,k_0z)
# M(1,:) = (k_1x,k_1y,k_1z)
# M(r,:) = (k_rx,k_ry,k_rz)

## If a k-point is not selected from the list, then uncomment the commands below to generate k-points
#kpts = cell.make_kpts(nk)

print_k_points(kpts) #prints k points in a table

# density fitting: (pr|qs) = \sum_g L*(pr;g) L(qs;g)

if(runtype=='rhf'): # performs Restricted Hartree Fock Calculations
    mf    = scf.KRHF(cell,kpts).density_fit(auxbasis='def2-universal-jkfit')
   #mf.max_cycle = 200
   #mf.diis_space = 40
    mf.kernel()
    if(not mf.converged):
        mf = scf.newton(mf)
        mf.kernel(mf.make_rdm1())

if(runtype=='dft'): # performs DFT calculations
    mf    = dft.KROKS(cell,kpts).density_fit(auxbasis='def2-universal-jfit')
    mf.xc = functional
    mf.max_cycle = 200
    mf.conv_tol = 1e-6
   #mf = scf.addons.smearing_(mf,sigma=0.001, method='gaussian') # to add smearing
   #mf.diis_space = 40
   #dm1 = np.load(scratch+fn_str+'_1rdm.npy') # if loading a starting point
   #mf.kernel(dm0 = dm1)
    mf.kernel()
    #a = mf.stability()[0]
    if(not mf.converged):
        mf.max_cycle = 300
        mf.conv_tol = 1e-6
        mf = scf.newton(mf)
        #mf.kernel(dm0 = mf.make_rdm1(a,mf.mo_occ)) # using rdm1 constructed from stability analysis
        mf.kernel(mf.make_rdm1()) #using the rdm from the non-converged calculation
        if (not mf.converged):
            mf.conv_tol = 1e-6
            mf.max_cycle = 300
            mf = scf.newton(mf) #Second order solver
            mf.kernel(dm0 = mf.make_rdm1())

tb = time()
print('Time taken for running DFT calculation in sec:',tb-ta)

dm = mf.make_rdm1()
np.save(scratch+fn_str+'_1rdm.npy',dm) # Save the converged density matrix

print('MO_Occupations:',mf.mo_occ)

for k in range(ik):
    cubegen.density(cell,scratch+fn_str+'_'+str(k)+'_1rdm.cub',dm[k,:,:]) # Save the density of the created one particle orbitals

mf.analyze() # Population and charge analysis

ao_ints = ao_integrals(cell,mf,kpts)
np.save(scratch+fn_str+'_mo_coeff_before_PM_loc.npy', ao_ints['c']) # Save the molecular co-efficients for the constructed orbitals

ta = time()
print_ao_integrals(ao_ints)

hickle.dump(ao_ints,scratch+fn_str+'_bef_loc.h5')


