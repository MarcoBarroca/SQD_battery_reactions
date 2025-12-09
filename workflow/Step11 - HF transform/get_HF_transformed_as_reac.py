import numpy as np
import hickle
from pyscf   import scf, gto


####______VARIABLES TO CHANGE ________###
scratch    = '../Densities/' #Folder to save the data, Step1 here is referring to the reactant geometry
tag        = 'k0' #choose corresponding k point tag
basis      = 'gth-dzv'
runtype    = 'dft'  #'rhf' # Select meanfield method between dft and rhf
fn_str     = 'Li_reac/Li_reac_'+basis+'_'+runtype+'_'+tag
fn_save     = 'Li_reac/CCSD_act_space/Li_reac_'+basis+'_'+runtype+'_'+tag
fn_load    = 'Li_reac/NOs/Li_reac_'+basis+'_'+runtype+'_'+tag

len_occ = 7     #Number of selected occupied orbitals
len_vir = 244   #Number of selected virtual orbitals

####__________________________###




def dag(M):
    if(np.abs(np.imag(M)).max()>1e-8): return np.conj(M.T)
    else:                              return M.T

def ao2mo_transformation(ao_dict):
    for i in range(ao_dict['nk']):         
        Ci = ao_dict['HF_mo_coeff'][i]
        Cid = dag(Ci)
        ao_dict['s1'][i,:,:] = np.dot(ao_dict['s1'][i,:,:],Ci)       # S -> SC
        ao_dict['s1'][i,:,:] = np.dot(Cid,ao_dict['s1'][i,:,:])      # S -> C*S
        ao_dict['h1'][i,:,:] = np.dot(ao_dict['h1'][i,:,:],Ci)       # H -> HC
        ao_dict['h1'][i,:,:] = np.dot(Cid,ao_dict['h1'][i,:,:])      # H -> C*H
    for i in range(ao_dict['nk']):
        Ci = ao_dict['HF_mo_coeff'][i]
        Cid = dag(Ci)
        for j in range(ao_dict['nk']):
            Cj = ao_dict['HF_mo_coeff'][j]
            print('Shape h2ij:',np.shape(ao_dict['h2'][i][j]))
            ao_dict['h2'][i][j] = np.einsum('gpq,qn->gpn',ao_dict['h2'][i][j],Cj)
            ao_dict['h2'][i][j] = np.einsum('mp,gpn->gmn',Cid,ao_dict['h2'][i][j])

it_list=[32,34,36,38]
for j in it_list:
    mol_ints=hickle.load(scratch+fn_save+f'ao_ints_{j}'+'.h5')
    n     = mol_ints['no']
    na,nb = mol_ints['na'],mol_ints['nb']
    mol               = gto.M(verbose=4)
    mol.nelectron     = na+nb
    mol.spin          = na-nb
    mol.incore_anyway = True
    mol.nao_nr        = lambda *args : n
    mol.energy_nuc    = lambda *args : mol_ints['h0']

    if(na==nb):
       mf            = scf.RHF(mol)
       mf.get_hcore  = lambda *args: mol_ints['h1'][0,:,:]
       mf.get_ovlp   = lambda *args: np.eye(n)
       mf._eri       = np.einsum('gpr,gqs->prqs',mol_ints['h2'][0][0],mol_ints['h2'][0][0])
       rho           = np.zeros((n,n))
       for i in range(na): rho[i,i] += 1.0
       for i in range(nb): rho[i,i] += 1.0
    else:
       mf            = scf.ROHF(mol)
       mf.get_hcore  = lambda *args: mol_ints['h1'][0,:,:]
       mf.get_ovlp   = lambda *args: np.eye(n)
       mf._eri       = np.einsum('gpr,gqs->prqs',mol_ints['h2'][0][0],mol_ints['h2'][0][0])
       rho           = np.zeros((2,n,n))
       for i in range(na): rho[0,i,i] += 1.0
       for i in range(nb): rho[1,i,i] += 1.0

    res = {}

    E0 = mf.kernel(rho)
    if(not mf.converged):
       mf = scf.newton(mf)
       E0 = mf.kernel(mf.make_rdm1())

    mo_coeff_HF = mf.mo_coeff
    print('Size of HF MO coeffs:',np.shape(mo_coeff_HF))

    mol_ints['HF_mo_coeff'] = [mo_coeff_HF]

    ao2mo_transformation(mol_ints)

    hickle.dump(mol_ints,'HF_trans/Li_reac_'+basis+'_'+runtype+'_'+tag+f'_HFtrans_NO_{j}.h5')