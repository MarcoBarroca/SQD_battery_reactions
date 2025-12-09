import numpy  as np
from scipy import linalg as LA
from time import time
#from   pyscf import gto,scf,cc,ao2mo
from   prettytable import PrettyTable

def print_k_points(kpts):
    t = PrettyTable(['index','k(x)','k(y)','k(z)'])
    for ik in range(kpts.shape[0]):
        t.add_row([str(ik)]+[str(round(np.real(x),6)) for x in kpts[ik,:]])
    print(str(t))
    
def produce_parallelepiped(a,b,c,alpha,beta,gamma):
    alpha = alpha * np.pi/180.0
    beta  = beta  * np.pi/180.0
    gamma = gamma * np.pi/180.0

    ax    = a
    a_vec = np.array([ax,0,0])

    bx    = b*np.cos(gamma)
    by    = np.sqrt(b**2-bx**2)
    b_vec = np.array([bx,by,0])

    cx = c*np.cos(beta)
    cy = (b*c*np.cos(alpha)-bx*cx)/by
    cz = np.sqrt(c**2-cx**2-cy**2)

    c_vec = np.array([cx,cy,cz])

    a_matrix = np.zeros((3,3))
    a_matrix[0,:] = a_vec
    a_matrix[1,:] = b_vec
    a_matrix[2,:] = c_vec

    print("The cell")
    for i,(nv,v) in enumerate(zip(['a','b','c'],[a_vec,b_vec,c_vec])):
        for j,(nw,w) in enumerate(zip(['a','b','c'],[a_vec,b_vec,c_vec])):
            if(j>=i):
               lv,lw = np.linalg.norm(v),np.linalg.norm(w)
               tlv   = np.dot(v,w)/lv/lw
               if(tlv>+1): tlv = 1
               if(tlv<-1): tlv = -1
               tlv   = 180*np.arccos(tlv)/np.pi
               print("vectors, lengths, angle ",nv,nw,round(lv,2),round(lw,2),round(tlv,2))

    print("Cell volume ",LA.det(a_matrix))
    return a_matrix


def compute_particle_numbers(ao_dict,rho):
    N = np.real(np.einsum('kpr,Akrp->kA',ao_dict['s1'],rho))
    print("spin-up   ",N[:,0])
    print("spin-down ",N[:,1])
    assert(np.std(N[:,0])<1e-4)
    assert(np.std(N[:,1])<1e-4)
    ao_dict['na'] = int(N[0,0])
    ao_dict['nb'] = int(N[0,1])

def print_ao_integrals(ao_dict):
    print("E(SCF), E(El,1) E(El,2) = ",ao_dict['E_hf'],ao_dict['E_el_1'],ao_dict['E_el_2'])
    print("nao = ",ao_dict['no'])
    print("nel = ",ao_dict['na'],ao_dict['nb'])
    print("nk  = ",ao_dict['nk'])
    for ik in range(ao_dict['nk']):
        print("k[%d]=%s " % (ik,str(ao_dict['k'][ik,:])))
    for ik in range(ao_dict['nk']):
        for jk in range(ao_dict['nk']):
            for kk in range(ao_dict['nk']):
                print("k conserving quartet ",ik,jk,kk,ao_dict['kconserv'][ik,jk,kk])
    for ik in range(ao_dict['nk']):
        print("C[%d] shape " % ik,ao_dict['c'][ik].shape)
    print("h0 ",ao_dict['h0'])
    print("S shape ",ao_dict['s1'].shape)
    print("T shape ",ao_dict['h1'].shape)
    for i in range(ao_dict['nk']):
        for j in range(ao_dict['nk']):
            print("L[%d,%d] = " % (i,j),ao_dict['h2'][i][j].shape)

def get_offsets(cell,mf,kpts):
    from pyscf.pbc.tools import madelung
    Ehf = mf.energy_tot()
    Eel = mf.energy_elec()
    Mad = -madelung(cell,kpts)*cell.nelectron/2.0
    return Ehf,Eel,Mad

def ao_integrals(cell,mf,kpts):
    from pyscf.pbc.lib.kpts_helper import get_kconserv
    Ehf,Eel,Mad         = get_offsets(cell,mf,kpts)
    ao_dict             = {}
    ao_dict['E_hf']     = Ehf
    ao_dict['E_el_1']   = Eel[0]-Eel[1]
    ao_dict['E_el_2']   = Eel[1]-Mad
    ao_dict['no']       = cell.nao_nr()
    ao_dict['na']       = (cell.nelectron+cell.spin)//2
    ao_dict['nb']       = (cell.nelectron-cell.spin)//2
    ao_dict['nk']       = len(kpts)
    ao_dict['k']        = kpts
    ao_dict['c']        = mf.mo_coeff
    ao_dict['h0']       = Ehf-Eel[0]+Mad
    ao_dict['s1']       = mf.get_ovlp(cell,kpts)
    ao_dict['h1']       = mf.get_hcore(cell,kpts)
    ao_dict['kconserv'] = get_kconserv(cell,kpts)
    mydf = mf.with_df
    eri_3d_kpts = []
    for i,kpti in enumerate(kpts):
        eri_3d_kpts.append([])
        for j,kptj in enumerate(kpts):
            eri_3d = []
            for LpqR,LpqI,sign in mydf.sr_loop([kpti,kptj], compact=False):
                eri_3d.append(LpqR+LpqI*1j)
            eri_3d = np.vstack(eri_3d).reshape(-1,ao_dict['no'],ao_dict['no'])/np.sqrt(ao_dict['nk'])   
            if(np.abs(np.imag(eri_3d)).max()<1e-8): eri_3d_kpts[i].append(np.real(eri_3d))
            else:                                   eri_3d_kpts[i].append(eri_3d)
    ao_dict['h2'] = eri_3d_kpts
    return ao_dict

def dag(M):
    if(np.abs(np.imag(M)).max()>1e-8): return np.conj(M.T)
    else:                              return M.T

def ao2mo_transformation_einsum(ao_dict):
    for i in range(ao_dict['nk']):
        Ci = ao_dict['c'][i]         
        ao_dict['s1'][i,:,:] = np.einsum('mp,pq,qn->mn',dag(Ci),ao_dict['s1'][i,:,:],Ci)
        ao_dict['h1'][i,:,:] = np.einsum('mp,pq,qn->mn',dag(Ci),ao_dict['h1'][i,:,:],Ci)
    for i in range(ao_dict['nk']):
        Ci = ao_dict['c'][i]
        for j in range(ao_dict['nk']):
            Cj = ao_dict['c'][j]
            ao_dict['h2'][i][j] = np.einsum('mp,gpq,qn->gmn',dag(Ci),ao_dict['h2'][i][j],Cj)

def ao2mo_transformation(ao_dict):
    for i in range(ao_dict['nk']):
        Ci  = ao_dict['c'][i]         
        Cid = dag(Ci)
        ao_dict['s1'][i,:,:] = np.dot(ao_dict['s1'][i,:,:],Ci)       # S -> SC
        ao_dict['s1'][i,:,:] = np.dot(Cid,ao_dict['s1'][i,:,:])      # S -> C*S
        ao_dict['h1'][i,:,:] = np.dot(ao_dict['h1'][i,:,:],Ci)       # H -> HC
        ao_dict['h1'][i,:,:] = np.dot(Cid,ao_dict['h1'][i,:,:])      # H -> C*H
    for i in range(ao_dict['nk']):
        Ci  = ao_dict['c'][i]
        Cid = dag(Ci)
        for j in range(ao_dict['nk']):
            Cj = ao_dict['c'][j]
            ao_dict['h2'][i][j] = np.einsum('gpq,qn->gpn',ao_dict['h2'][i][j],Cj)
            ao_dict['h2'][i][j] = np.einsum('mp,gpn->gmn',Cid,ao_dict['h2'][i][j])

def reconstruct_HF_energy(ao_dict):
    t0 = time()
    E_hf_0 = ao_dict['h0']
    E_hf_1 = 0.0
    E_hf_2 = 0.0

    rho    = np.zeros((2,ao_dict['no'],ao_dict['no']))
    for ia in range(ao_dict['na']): rho[0,ia,ia] = 1.0
    for ib in range(ao_dict['nb']): rho[1,ib,ib] = 1.0

    #print("HF energy -- 1rdm ",flush=True)
    t1 = time()
    print('Time taken for generating the 1 rdm in sec:',t1-t0)
    for i in range(ao_dict['nk']):
        E_hf_1 += np.einsum('pq,Apq->',ao_dict['h1'][i,:,:],rho)
    #print("HF energy -- 1h ",flush=True)
    t0 = time()
    print('Time taken for h1 calculation in sec:', t0-t1)
    for i in range(ao_dict['nk']):
        for j in range(ao_dict['nk']):
            li  = np.einsum('gpr,Apr->gA',ao_dict['h2'][i][i],rho)
            lj  = np.einsum('gqs,Aqs->gA',ao_dict['h2'][j][j],rho)
            print("HF energy -- J intermediates ",flush=True)
            lij = np.einsum('gpr,Aps->gArs',ao_dict['h2'][i][j],rho)
            lji = np.einsum('gqs,Aqr->gAsr',ao_dict['h2'][j][i],rho)
            print("HF energy -- K intermediates ",flush=True)
            E_hf_2 += 0.5*np.einsum('gA,gB->',li,lj)
            E_hf_2 -= 0.5*np.einsum('gArs,gAsr->',lij,lji)
            print("HF energy -- h2 ",flush=True)
    E_hf_0,E_hf_1,E_hf_2 = np.real(E_hf_0),np.real(E_hf_1/ao_dict['nk']),np.real(E_hf_2/ao_dict['nk'])
    print("HF terms ",E_hf_0,E_hf_1,E_hf_2)
    t1 = time()
    print('Time taken for the h2 calculation:',t1-t0)
    return E_hf_0+E_hf_1+E_hf_2

def localize_mos_old(cell,ao_dict):
    from pyscf import lo
    for i in range(ao_dict['nk']):
        Cik = ao_dict['c'][i].copy()
        na  = ao_dict['na']
        nb  = ao_dict['nb']
        if(na==nb):
           Cik_occ_loc = lo.PM(cell,Cik[:,:na]).kernel()
           Cik_vrt_loc = lo.PM(cell,Cik[:,na:]).kernel()
           ao_dict['c'][i][:,:na] = Cik_occ_loc
           ao_dict['c'][i][:,na:] = Cik_vrt_loc
        else:
           Cik_Docc_loc = lo.PM(cell,Cik[:,:nb]).kernel()
           Cik_Socc_loc = lo.PM(cell,Cik[:,nb:na]).kernel()
           Cik_vrt_loc  = lo.PM(cell,Cik[:,na:]).kernel()
           ao_dict['c'][i][:,:nb]   = Cik_Docc_loc
           ao_dict['c'][i][:,nb:na] = Cik_Socc_loc
           ao_dict['c'][i][:,na:]   = Cik_vrt_loc

def localize_mos(cell,ao_dict):
    from pyscf import lo
    S = ao_dict['s1']
    for i in range(ao_dict['nk']):
        mik   = np.array(ao_dict['c'][i].copy())
        na  = ao_dict['na']
        nb  = ao_dict['nb']
        if(na==nb):
            mik_o = mik[:,:na]
            mik_v = mik[:,na:]
            mik_o = mik_o.copy(order='C')
            mik_v = mik_v.copy(order='C')
            print('Localizing Occupied orbitals')
            loc_ik_occ = lo.PM(cell,mo_coeff=mik_o).kernel()
            print('Localizing Virtual orbitals')
            loc_ik_vrt = lo.PM(cell,mo_coeff=mik_v).kernel()
            ao_dict['c'][i][:,:na] = loc_ik_occ
            ao_dict['c'][i][:,na:] = loc_ik_vrt
        else:
            mik_do = mik[:,:nb]
            mik_so = mik[:,nb:na]
            mik_v = mik[:,na:]
            mik_do = mik_do.copy(order='C')
            mik_so = mik_so.copy(order='C')
            mik_v = mik_v.copy(order='C')
            pm_Dooc = lo.PM(cell,mo_coeff = mik_do).kernel()
            pm_Sooc = lo.PM(cell,mo_coeff = mik_so).kernel()
            pm_vir  = lo.PM(cell,mo_coeff = mik_v).kernel()
            ao_dict['c'][i][:,:nb]   = pm_Dooc
            ao_dict['c'][i][:,nb:na] = pm_Sooc
            ao_dict['c'][i][:,na:]   = pm_vir

        #### Check orthonormality of the PM loc DFT orbitals
        print('k point number:',i)
        mo_coeff_i = np.dot(S[i,:,:],np.array(ao_dict['c'][i]))
        M = np.dot(np.array(ao_dict['c'][i]).conj().T,mo_coeff_i)
        #print('mo_coeff orth check PM loc DFT:',M)
        print("|M-I| for PM loc DFT_k= ",np.abs(M-np.eye(M.shape[0])).max())### to check for identity





def construct_active_space(ao_dict,active_orbitals):
    inactive_virtual  = [i for i in range(ao_dict['no']) if i not in active_orbitals and i>=ao_dict['na']]
    #print("DOWNFOLDED INACTIVE VIRTUALS",ao_dict['s1'].shape,ao_dict['h1'].shape,ao_dict['h2'].shape)
    downfold(ao_dict,inactive_virtual,doubly_occupied=False)
    #print('ao_dict no,na,nb,ovp_shape:',(ao_dict['no'],ao_dict['na'],ao_dict['nb'],np.shape(ao_dict['s1'])))
    inactive_occupied = [i for i in range(ao_dict['no']) if i not in active_orbitals and i<ao_dict['nb']]
    #print('inactive occ, virtuals:',(inactive_occupied,inactive_virtual))
    freeze_core(ao_dict,inactive_occupied)

def downfold(ao_dict,to_remove,doubly_occupied=False):
    to_keep           = [i for i in range(ao_dict['no']) if i not in to_remove]
    ao_dict['s1'] = ao_dict['s1'][np.ix_(range(ao_dict['nk']),to_keep,to_keep)]
    ao_dict['h1'] = ao_dict['h1'][np.ix_(range(ao_dict['nk']),to_keep,to_keep)]
    #print(ao_dict['no'],to_remove,to_keep)
    for i in range(ao_dict['nk']):
        for j in range(ao_dict['nk']):
            ng = ao_dict['h2'][i][j].shape[0]
            ao_dict['h2'][i][j] = ao_dict['h2'][i][j][np.ix_(range(ng),to_keep,to_keep)]
    ao_dict['no'] = ao_dict['no'] - len(to_remove)
    if(doubly_occupied): 
       ao_dict['na'] = ao_dict['na'] - len(to_remove)
       ao_dict['nb'] = ao_dict['nb'] - len(to_remove)

'''
def freeze_core(ao_dict,inactive_occupied):
    to_keep  = [i for i in range(ao_dict['no']) if i not in inactive_occupied]
    rho_core = np.zeros((2,ao_dict['no'],ao_dict['no']))
    for ia in inactive_occupied: rho_core[:,ia,ia] = 1.0
    dE = 0.0 
    for i in range(ao_dict['nk']):
        print(ao_dict['h1'][i,:,:])
        dE += np.einsum('pq,Apq->',ao_dict['h1'][i,:,:],rho_core)
    for i in range(ao_dict['nk']):
        ng = ao_dict['h2'][i][i].shape[0]
        tii = ao_dict['h2'][i][i][np.ix_(range(ng),inactive_occupied,inactive_occupied)]
        tii = np.einsum('gpp->g',tii)
        for j in range(ao_dict['nk']):
            tjj = ao_dict['h2'][j][j][np.ix_(range(ng),inactive_occupied,inactive_occupied)]
            tjj = np.einsum('gpp->g',tjj)
            tij = ao_dict['h2'][i][j][np.ix_(range(ng),inactive_occupied,inactive_occupied)]
            tji = ao_dict['h2'][j][i][np.ix_(range(ng),inactive_occupied,inactive_occupied)]
            dE += 0.5*4*np.einsum('g,g->',tii,tjj)
            dE -= 0.5*2*np.einsum('grs,gsr->',tij,tji)
    ao_dict['h0'] = ao_dict['h0'] + dE/ao_dict['nk']
    for i in range(ao_dict['nk']):
        for j in range(ao_dict['nk']):
            li = np.einsum('gpr,Apr->gA',ao_dict['h2'][i][i],rho_core)
            lj = np.einsum('gpr,Apr->gA',ao_dict['h2'][j][j],rho_core)
            lij = np.einsum('gpr,ps->grs',ao_dict['h2'][i][j],rho_core[0,:,:])
            lji = np.einsum('gqs,qr->gsr',ao_dict['h2'][j][i],rho_core[0,:,:])
            ao_dict['h1'][i,:,:] += 0.5*np.einsum('gpr,gA->pr',ao_dict['h2'][i][i],lj)
            ao_dict['h1'][j,:,:] += 0.5*np.einsum('gpr,gA->pr',ao_dict['h2'][j][j],li)
            ao_dict['h1'][i,:,:] -= 0.5*np.einsum('gqs,grs->qr',ao_dict['h2'][j][i],lij)
            ao_dict['h1'][i,:,:] -= 0.5*np.einsum('gqs,grs->qr',ao_dict['h2'][i][j],lji)
    downfold(ao_dict,inactive_occupied,doubly_occupied=True)
'''

def freeze_core(ao_dict,inactive_occupied):
    to_keep  = [i for i in range(ao_dict['no']) if i not in inactive_occupied]
    # core contributions from 1b
    dE = 0.0
    dE += 2*np.einsum('kpp->',ao_dict['h1'][np.ix_(range(ao_dict['nk']),inactive_occupied,inactive_occupied)])
    # core contributions from 2b
    tii_tensors = []
    for i in range(ao_dict['nk']):
        ng = ao_dict['h2'][i][i].shape[0]
        tii = ao_dict['h2'][i][i][np.ix_(range(ng),inactive_occupied,inactive_occupied)]
        tii_tensors.append(np.einsum('gpp->g',tii))
    tij_tensors = []
    for i in range(ao_dict['nk']):
        tij_tensors.append([])
        for j in range(ao_dict['nk']):
            ng  = ao_dict['h2'][i][j].shape[0]
            tij = ao_dict['h2'][i][j][np.ix_(range(ng),inactive_occupied,inactive_occupied)]
            tij_tensors[i].append(tij)
    for i in range(ao_dict['nk']):
        for j in range(ao_dict['nk']):
            dE += 0.5*4*np.einsum('g,g->',tii_tensors[i],tii_tensors[j])
            dE -= 0.5*2*np.einsum('grs,gsr->',tij_tensors[i][j],tij_tensors[j][i])
    ao_dict['h0'] = ao_dict['h0'] + dE/ao_dict['nk']
    # changes to the 1b part from 2b
    vij_tensors = []
    for i in range(ao_dict['nk']):
        vij_tensors.append([])
        for j in range(ao_dict['nk']):
            ng  = ao_dict['h2'][i][i].shape[0]
            l_tilde = ao_dict['h2'][i][j][np.ix_(range(ng),range(ao_dict['no']),inactive_occupied)]
            m_tilde = ao_dict['h2'][i][j][np.ix_(range(ng),inactive_occupied,range(ao_dict['no']))]
            vij_tensors[i].append(np.einsum('gqs,gsr->qr',l_tilde,m_tilde))
    for i in range(ao_dict['nk']):
        for j in range(ao_dict['nk']):
            ao_dict['h1'][i,:,:] += 0.5*2*np.einsum('gpr,g->pr',ao_dict['h2'][i][i],tii_tensors[j])
            ao_dict['h1'][j,:,:] += 0.5*2*np.einsum('gpr,g->pr',ao_dict['h2'][j][j],tii_tensors[i])
            ao_dict['h1'][i,:,:] -= 0.5*vij_tensors[i][j] #np.einsum('gqs,grs->qr',ao_dict['h2'][j][i],vij_tensors[i][j])
            ao_dict['h1'][i,:,:] -= 0.5*vij_tensors[j][i] #np.einsum('gpr,gsr->ps',ao_dict['h2'][i][j],vij_tensors[j][i])
    downfold(ao_dict,inactive_occupied,doubly_occupied=True)

def get_active_space_info(ao_ints):

    from pyscf    import gto,scf,mp,cc,fci
    from pyscf.cc import ccsd_t

    assert(ao_ints['nk']==1 and np.abs(ao_ints['k'][0,:]).max()<1e-4)

    n     = ao_ints['no']
    na,nb = ao_ints['na'],ao_ints['nb']

    mol               = gto.M(verbose=2)
    mol.nelectron     = na+nb
    mol.spin          = na-nb
    mol.incore_anyway = True
    mol.nao_nr        = lambda *args : n
    mol.energy_nuc    = lambda *args : ao_ints['h0']

    if(na==nb):
       mf            = scf.RHF(mol)
       mf.get_hcore  = lambda *args: ao_ints['h1'][0,:,:]
       mf.get_ovlp   = lambda *args: np.eye(n)
       mf._eri       = np.einsum('gpr,gqs->prqs',ao_ints['h2'][0][0],ao_ints['h2'][0][0])
       rho           = np.zeros((n,n))
       for i in range(na): rho[i,i] += 1.0
       for i in range(nb): rho[i,i] += 1.0
    else:
       mf            = scf.ROHF(mol)
       mf.get_hcore  = lambda *args: ao_ints['h1'][0,:,:]
       mf.get_ovlp   = lambda *args: np.eye(n)
       mf._eri       = np.einsum('gpr,gqs->prqs',ao_ints['h2'][0][0],ao_ints['h2'][0][0])
       rho           = np.zeros((2,n,n))
       for i in range(na): rho[0,i,i] += 1.0
       for i in range(nb): rho[1,i,i] += 1.0

    res = {}

    E0 = mf.kernel(rho)
    if(not mf.converged):
       mf = scf.newton(mf)
       E0 = mf.kernel(mf.make_rdm1())
    mp2   = mp.MP2(mf)
    E1    = mp2.kernel()[0]
    ccsd  = cc.CCSD(mf)
    E2    = ccsd.kernel()[0]
    if(na==nb):
       E3    = ccsd_t.kernel(ccsd,ccsd.ao2mo())
    else:
       E3    = np.nan
    res['E_scf']     = E0
    res['E_mp2']     = E0+E1
    res['E_ccsd']    = E0+E2
    res['E_ccsd(t)'] = E0+E2+E3
    res['E_fci']     = np.nan


#     mc  = cc.CCSD(mf).run()

#     ## CCSD density matrices in the HF basis 
#     dm1 = mc.make_rdm1()
#     n, U = LA.eigh(rdm1)
#     n = n[::-1]
#     U = U[:, ::-1]
#     #n,U = LA.eigh(dm1)
#     ##TODO: Save U and n
#     #print(dm1.shape)
#     #print(n)

    if ao_ints['no'] <15:

       from pyscf import mcscf
       mc = mcscf.CASCI(mf,ao_ints['no'],ao_ints['na']+ao_ints['nb'])
       E  = mc.kernel()[0]
       res['E_fci']     = E

    for k in res.keys():
        print(k+' '*(20-len(k)),res[k])
#    print('E_ccsd:',res['E_ccsd'])
    return res

def get_active_space_info_NO(ao_ints):

    from pyscf    import gto,scf,mp,cc,fci
    from pyscf.cc import ccsd_t

    assert(ao_ints['nk']==1 and np.abs(ao_ints['k'][0,:]).max()<1e-4)

    n     = ao_ints['no']
    na,nb = ao_ints['na'],ao_ints['nb']

    mol               = gto.M(verbose=2)
    mol.nelectron     = na+nb
    mol.spin          = na-nb
    mol.incore_anyway = True
    mol.nao_nr        = lambda *args : n
    mol.energy_nuc    = lambda *args : ao_ints['h0']
    mol.max_memory    = 512000 # MB 

    if(na==nb):
       mf            = scf.RHF(mol)
       mf.get_hcore  = lambda *args: ao_ints['h1'][0,:,:]
       mf.get_ovlp   = lambda *args: np.eye(n)
       mf._eri       = np.einsum('gpr,gqs->prqs',ao_ints['h2'][0][0],ao_ints['h2'][0][0])
       rho           = np.zeros((n,n))
       for i in range(na): rho[i,i] += 1.0
       for i in range(nb): rho[i,i] += 1.0
    else:
       mf            = scf.ROHF(mol)
       mf.get_hcore  = lambda *args: ao_ints['h1'][0,:,:]
       mf.get_ovlp   = lambda *args: np.eye(n)
       mf._eri       = np.einsum('gpr,gqs->prqs',ao_ints['h2'][0][0],ao_ints['h2'][0][0])
       rho           = np.zeros((2,n,n))
       for i in range(na): rho[0,i,i] += 1.0
       for i in range(nb): rho[1,i,i] += 1.0

    res = {}

    E0 = mf.kernel(rho)
    if(not mf.converged):
       mf = scf.newton(mf)
       E0 = mf.kernel(mf.make_rdm1())
    mp2   = mp.MP2(mf)
    E1    = mp2.kernel()[0]
    ccsd  = cc.CCSD(mf)
    ccsd.diis_space=20
    E2    = ccsd.kernel(verbose=3)[0]
    if(na==nb):
       E3    = ccsd_t.kernel(ccsd,ccsd.ao2mo())
    else:
       E3    = np.nan
    res['E_scf']     = E0
    res['E_mp2']     = E0+E1
    res['E_ccsd']    = E0+E2
    res['E_ccsd(t)'] = E0+E2+E3
    res['E_fci']     = np.nan


    mc  = cc.CCSD(mf).run()

    ## CCSD density matrices in the HF basis 
    rdm1 = mc.make_rdm1()
    n, U = LA.eigh(rdm1)
    n = n[::-1]
    U = U[:, ::-1]
    #n,U = LA.eigh(dm1)
    ##TODO: Save U and n
    print(rdm1.shape)
    print(n)

    if ao_ints['no'] <15:

       from pyscf import mcscf
       mc = mcscf.CASCI(mf,ao_ints['no'],ao_ints['na']+ao_ints['nb'])
       E  = mc.kernel()[0]
       res['E_fci']     = E

    for k in res.keys():
        print(k+' '*(20-len(k)),res[k])
#    print('E_ccsd:',res['E_ccsd'])
    return res,n,U

def CCSD_act_space(ao_ints):

    from pyscf    import gto,scf,mp,cc,fci
    from pyscf.cc import ccsd_t

    assert(ao_ints['nk']==1 and np.abs(ao_ints['k'][0,:]).max()<1e-4)

    n     = ao_ints['no']
    na,nb = ao_ints['na'],ao_ints['nb']

    mol               = gto.M(verbose=2)
    mol.nelectron     = na+nb
    mol.spin          = na-nb
    mol.incore_anyway = True
    mol.nao_nr        = lambda *args : n
    mol.energy_nuc    = lambda *args : ao_ints['h0']
    mol.max_memory    = 512000 # MB 

    if(na==nb):
       mf            = scf.RHF(mol)
       mf.get_hcore  = lambda *args: ao_ints['h1'][0,:,:]
       mf.get_ovlp   = lambda *args: np.eye(n)
       mf._eri       = np.einsum('gpr,gqs->prqs',ao_ints['h2'][0][0],ao_ints['h2'][0][0])
       rho           = np.zeros((n,n))
       for i in range(na): rho[i,i] += 1.0
       for i in range(nb): rho[i,i] += 1.0
    else:
       mf.get_hcore  = lambda *args: ao_ints['h1'][0,:,:]
       mf.get_ovlp   = lambda *args: np.eye(n)
       mf._eri       = np.einsum('gpr,gqs->prqs',ao_ints['h2'][0][0],ao_ints['h2'][0][0])
       rho           = np.zeros((2,n,n))
       for i in range(na): rho[0,i,i] += 1.0
       for i in range(nb): rho[1,i,i] += 1.0

    res = {}

    E0 = mf.kernel(rho)
    if(not mf.converged):
       mf = scf.newton(mf)
       E0 = mf.kernel(mf.make_rdm1())
    mp2   = mp.MP2(mf)
    E1    = mp2.kernel()[0]
    ccsd  = cc.CCSD(mf)
    E2    = ccsd.kernel()[0]
    # if(na==nb):
    #    E3    = ccsd_t.kernel(ccsd,ccsd.ao2mo())
    # else:
    E3    = np.nan
    res['E_scf']     = E0
    res['E_mp2']     = E0+E1
    res['E_ccsd']    = E0+E2
    res['E_ccsd(t)'] = E0+E2+E3
    res['E_fci']     = np.nan


    mc  = cc.CCSD(mf).run()

    if ao_ints['no'] <15:

       from pyscf import mcscf
       mc = mcscf.CASCI(mf,ao_ints['no'],ao_ints['na']+ao_ints['nb'])
       E  = mc.kernel()[0]
       res['E_fci']     = E

    for k in res.keys():
        print(k+' '*(20-len(k)),res[k])
#    print('E_ccsd:',res['E_ccsd'])
    return res

def CCSD_act_space_no(ao_ints):

    from pyscf    import gto,scf,mp,cc,fci
    from pyscf.cc import ccsd_t

    assert(ao_ints['nk']==1 and np.abs(ao_ints['k'][0,:]).max()<1e-4)

    n     = ao_ints['no']
    na,nb = ao_ints['na'],ao_ints['nb']

    mol               = gto.M(verbose=2)
    mol.nelectron     = na+nb
    mol.spin          = na-nb
    mol.incore_anyway = True
    mol.nao_nr        = lambda *args : n
    mol.energy_nuc    = lambda *args : ao_ints['h0']
    mol.max_memory    = 512000 # MB 

    if(na==nb):
        mf            = scf.RHF(mol)
        mf.get_hcore  = lambda *args: ao_ints['h1'][0,:,:]
        mf.get_ovlp   = lambda *args: np.eye(n)
        mf._eri       = np.einsum('gpr,gqs->prqs',ao_ints['h2'][0][0],ao_ints['h2'][0][0])
        rho           = np.zeros((n,n))
        for i in range(na): rho[i,i] += 1.0
        for i in range(nb): rho[i,i] += 1.0
    else:
        mf            = scf.ROHF(mol)
        mf.get_hcore  = lambda *args: ao_ints['h1'][0,:,:]
        mf.get_ovlp   = lambda *args: np.eye(n)
        mf._eri       = np.einsum('gpr,gqs->prqs',ao_ints['h2'][0][0],ao_ints['h2'][0][0])
        rho           = np.zeros((2,n,n))
        for i in range(na): rho[0,i,i] += 1.0
        for i in range(nb): rho[1,i,i] += 1.0

    res = {}

    E0 = mf.kernel(rho)
    if(not mf.converged):
        mf = scf.newton(mf)
        E0 = mf.kernel(mf.make_rdm1())
    mp2   = mp.MP2(mf)
    E1    = mp2.kernel()[0]
    ccsd  = cc.CCSD(mf)
    E2    = ccsd.kernel()[0]
    if(na==nb):
        E3    = ccsd_t.kernel(ccsd,ccsd.ao2mo())
    else:
        E3    = np.nan
    res['E_scf']     = E0
    res['E_mp2']     = E0+E1
    res['E_ccsd']    = E0+E2
    res['E_ccsd(t)'] = E0+E2+E3
    res['E_fci']     = np.nan


    mc  = cc.CCSD(mf).run()

    if ao_ints['no'] <34:

        from pyscf import mcscf,dmrgscf
        dmrgscf.settings.BLOCKEXE  = "/u/mabarroca/.conda/envs/qiskit_1.2/bin/block2main"
        dmrgscf.settings.MPIPREFIX = (
            "mpirun -n 4 --bind-to core --map-by socket:PE=8 "
            "-x LD_LIBRARY_PATH -x OMP_NUM_THREADS -x MKL_NUM_THREADS "
            "-x MKL_THREADING_LAYER"                   # send env vars to all ranks
        )
        mc = mcscf.CASCI(mf,ao_ints['no'],ao_ints['na']+ao_ints['nb'])
        mc.fcisolver = dmrgscf.DMRGCI(mol)
        E  = mc.kernel()[0]
        res['E_fci']     = E

    for k in res.keys():
        print(k+' '*(20-len(k)),res[k])
#    print('E_ccsd:',res['E_ccsd'])
    return res