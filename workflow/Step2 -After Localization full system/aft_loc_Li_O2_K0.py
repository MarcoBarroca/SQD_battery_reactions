import numpy as np
import hickle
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
tag        = 'k0' #choose corresponding k point tag
basis      = 'gth-dzv'
runtype    = 'dft'  #'rhf' # Select meanfield method between dft and rhf
fn_str     = 'Li_full_'+basis+'_'+runtype+'_'+tag

####__________________________###

functional = 'pbe,pbe'
basis      =  basis
psp        = 'gth-pbe'

psp        = 'gth-pbe'

cell                = gto.Cell()
cell.a              = produce_parallelepiped(a=3*R,b=3*R,c=20,alpha=90,beta=90,gamma=90)
cell.atom           = "../Li_full.xyz"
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

print("orbitals, particles in the cell (alpha,beta) ",cell.nao_nr(),(cell.nelectron+cell.spin)//2,(cell.nelectron-cell.spin)//2)

#kpts = cell.make_kpts(nk) #If k-point is not specified, construct k-points

print_k_points(kpts) #prints k points in a table

fn = scratch+fn_str+'_bef_loc.h5'
ao_ints = hickle.load(fn)

localize_mos(cell,ao_ints)  #Localize MOs with Pipek Mezey localization
np.save(scratch+fn_str+'_mo_coeff_after_PM_loc.npy',ao_ints['c']) # Save molecular co-efficients after localization

## Save the localized orbitals as .cub files
ta = time()
ki_list = [(k,i) for k in range(len(kpts)) for i in range(cell.nao_nr())]
for (k,i) in ki_list:
    cubegen.orbital(cell,scratch+fn_str+'_mo_loc_PM_'+str(i)+'.cub',np.absolute(ao_ints['c'][k][:,i]))
    print('Max value of imag part for (k,i)='+str((k,i))+' is '+str(np.imag(np.array(ao_ints['c'][k])[:,i]).max()))
    print('Max value of real part for (k,i)='+str((k,i))+' is '+str(np.real(np.array(ao_ints['c'][k])[:,i]).max()))

tb = time()
print('Time taken for saving the MOs from localized orbitals:',tb-ta)

## Rotate to the frame of localized orbitals
ta = time()
ao2mo_transformation(ao_ints)  
tb = time()
print('Time taken for ao2mo_transformation:',tb-ta)

#Saving the integrals before localization
import os
if os.path.isfile(fn):
    os.remove(fn)
    print("File %s has been deleted" % (fn))
else:
    print("File %s does not exist" % (fn))


#Saving the integrals after localization
t0 = time()
hickle.dump(ao_ints,scratch+fn_str+'_loc_PM.h5')
t1 = time()
print('Time taken to dump the ao_ints in sec using hickle:', t1-t0)

time_stamp = datetime.today().strftime('%Y%m%d_%H%M%S')
print('End time: {}'.format(time_stamp))
