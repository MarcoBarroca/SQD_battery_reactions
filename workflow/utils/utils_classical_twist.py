import numpy as np
import pyscf
from   scipy       import linalg as LA
from   pyscf       import tools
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

# -----

def get_offsets(cell,mf,kpts):
    from pyscf.pbc.tools import madelung
    Ehf = mf.energy_tot()
    Eel = mf.energy_elec()
    Mad = -madelung(cell,kpts)*cell.nelectron/2.0
    print("total SCF  ",Ehf)
    print("offset     ",Ehf-Eel[0])
    print("electronic ",Eel[0]-Eel[1],Eel[1])
    print("ewald      ",Mad)
    return Ehf-Eel[0]+Mad


def plot_MOs(cell,mf,path_to_mos,select='None',ki_list=[]):
    # select = 'None',    ki_list = []
    # select = 'all',     ki_list = [(k,i) for k in range(kpts.shape[0]) for i in range(cell.nao_nr())]
    # select = 'ki_list', ki_list = [user defined]
    from pyscf.tools import cubegen
    dm = mf.make_rdm1()
    np.save(path_to_mos+'/1rdm_full',dm)
    mo_coeffs = mf.mo_coeff
    #cubegen.density(cell,path_to_mos+'/density.cub',dm)
    for k in range(mf.kpts.shape[0]):
       cubegen.density(cell,path_to_mos+'/_density'+str(k)+'.cub',dm[k,:,:])
    if(select=='None'):
       return
    elif(select=='all'):
       ki_list = [(k,i) for k in range(mf.kpts.shape[0]) for i in range(cell.nao_nr())]
       for (k,i) in ki_list:
            cubegen.orbital(cell,path_to_mos+'/mo_'+str(k)+'_'+str(i)+'.cub',np.real(mo_coeffs[k][:,i]))
    else:
       for (k,i) in ki_list:
            cubegen.orbital(cell,path_to_mos+'/mo_'+str(k)+'_'+str(i)+'.cub',np.real(mo_coeffs[k][:,i]))

#
#E0       = get_offsets(cell,mf,kpts)
#E0,H1,H2 = get_MO_integrals(cell,mf,kpts,ki_list,E0)

def get_MO_integrals(cell,mf,kpts,ki_list,E0):
    from pyscf import ao2mo
    S1 = mf.get_ovlp( cell,kpts)
    H1 = mf.get_hcore(cell,kpts)
    S_list = []
    H_list = []
    for k,ik in enumerate(ki_list):
        Ck  = mf.mo_coeff[k][:,ik]
        S_k = np.einsum('am,ab,bn->mn',np.conj(Ck),S1[k,:,:],Ck)
        H_k = np.einsum('am,ab,bn->mn',np.conj(Ck),H1[k,:,:],Ck)
        S_list.append(S_k)
        H_list.append(H_k)

    # beware of condition number in S! nao/=nmo
    E_freeze = 0.0
    nao = cell.nao_nr()
    print(mf.kpts.shape)
    nk  = mf.kpts.shape[0]
    dm_occupied_inactive = np.zeros((nk,nao,nao),dtype=complex)
    for k,ik in enumerate(ki_list):
        occupied_inactive_k = list(set(range(nao)).difference(set(ik)))
        Ck = mf.mo_coeff[k][:,occupied_inactive_k]
        dm_occupied_inactive[k,:,:] += np.einsum('ai,bi->ab',np.conj(Ck),Ck)
        E_freeze += np.einsum('pr,pr',dm_occupied_inactive[k,:,:],H_list[k])
    vj,vk = mf.get_jk(cell,dm_occupied_inactive,0,mf.kpts)
    print(vj.shape,vk.shape)

    for k,ik in enumerate(ki_list):
        H_list[k] += (vj[k,:,:]-vk[k,:,:])
        E_freeze  += 0.5*np.einsum('pr,pr',dm_occupied_inactive[k,:,:],vj[k,:,:]-vk[k,:,:])

    from pyscf.pbc.lib.kpts_helper import get_kconserv
   
    kconserv = get_kconserv(cell,kpts)
    nkpts    = len(kpts)
    nmo      = mf.mo_coeff[0].shape[1]
    
    H2 = []   
    for kp in range(nkpts):
        for kr in range(nkpts):
            for kq in range(nkpts):
                ks = kconserv[kp,kq,kr]
                orbitals = []
                kpts     = [kp,kq,kr,ks]
                for k in kpts:
                    orbitals.append(mf.mo_coeff[k][:,ki_list[k]])
                eri_kpt = mf.with_df.ao2mo(orbitals,kpts)
                eri_kpt = eri_kpt.reshape([len(ki_list[k]) for k in kpts])
                print(eri_kpt.shape)
                #eri_kpt = mf.with_df.get_eri([kpts[kp],kpts[kr],kpts[kq],kpts[ks]])
                #if(np.abs(np.imag(eri_kpt)).max()<1e-8): eri_kpt = ao2mo.restore(1,np.real(eri_kpt),nmo)
                #else: eri_kpt = eri_kpt.reshape([nmo]*4)
                #eri_kpt = np.einsum('prqs,pi->irqs',eri_kpt,np.conj(mf.mo_coeff[kp]))
                #eri_kpt = np.einsum('irqs,rj->ijqs',eri_kpt,mf.mo_coeff[kr])
                #eri_kpt = np.einsum('ijqs,qk->ijks',eri_kpt,np.conj(mf.mo_coeff[kq]))
                #eri_kpt = np.einsum('ijks,sl->ijkl',eri_kpt,mf.mo_coeff[ks])
                H2.append([kp,kr,kq,ks,eri_kpt])
    return H1,H2


# -----

def print_orbitals(cell,mf,kpts):
    from prettytable import PrettyTable
    for i in range(kpts.shape[0]):
        print("k point ",i,kpts[i])
        Cki = mf.mo_coeff[i]
        for m in range(Cki.shape[1]):
            print("orbital, occupation, energy ",m,mf.mo_occ[i][m],mf.mo_energy[i][m])
            t = PrettyTable(['AO','Re(C)','Im(C)'])
            for a,ai in enumerate(cell.ao_labels()):
                t.add_row([ai,str(round(np.real(Cki[a,m]),6)),str(round(np.imag(Cki[a,m]),6))])
            print(t)

def recompute_HF_energy(H1,H2,cell,mf,kpts):
    Ra = np.zeros(H1.shape,dtype=complex)
    Rb = np.zeros(H1.shape,dtype=complex)
    na,nb = [],[]
    for i,ki in enumerate(kpts):
        mf.mo_occ[i] = np.array([int(x) for x in mf.mo_occ[i]],dtype=int)
        Ra[i,:,:]    = np.diag(mf.mo_occ[i]//2)+np.diag(mf.mo_occ[i]%2)
        Rb[i,:,:]    = np.diag(mf.mo_occ[i]//2)
        na.append(sum(mf.mo_occ[i]//2)+sum(mf.mo_occ[i]%2))
        nb.append(sum(mf.mo_occ[i]//2))
    E1 = np.einsum('kmn,knm->',Ra+Rb,H1)
    E2 = 0.0
    for kp,kr,kq,ks,eri_kpt in H2:
        if(kp==kr and kq==ks): E2 += 0.5*np.einsum('prqs,pr,qs',eri_kpt,Ra[kp,:,:]+Rb[kp,:,:],Ra[kq,:,:]+Rb[kq,:,:])
        if(kp==ks and kq==kr): E2 -= 0.5*np.einsum('prqs,ps,qr',eri_kpt,Ra[kp,:,:],Ra[kq,:,:])
        if(kp==ks and kq==kr): E2 -= 0.5*np.einsum('prqs,ps,qr',eri_kpt,Rb[kp,:,:],Rb[kq,:,:])
    E1 /= kpts.shape[0]
    E2 /= kpts.shape[0]**2
    print("reconstructed 1-body and 2-body energies ",E1,E2)
    return na,nb,E1,E2

def dump_hamiltonian(cell,mf,kpts,na,nb,E0,H1,H2,filename):
    assert(kpts.shape[0]==1)
    dct = [cell.nao_nr(),na[0],nb[0],kpts,E0,H1[0,:,:],H2[0][4].transpose((0,1,3,2))]
    np.save(filename,dct,allow_pickle=True)
