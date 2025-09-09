#!/usr/bin/env python
import os
import h5py
import numpy as np


def main():
    ibnd_lst = list(range(1, 5)) # band index list starting from 1
    ik_lst = list(range(1, 10)) # k-point index list starting from 1
    for ik in ik_lst:
        print()
        print('Working on ik:',ik)
        unkg_blst_fn = f'Unkg_k{ik}'
        miller_ids_fn = f'Gvecs_k{ik}'
        unkg_blst,  miller_ids = h5tonpy(ik, ibnd_lst)
        np.save(unkg_blst_fn, unkg_blst)
        print('UnkG saved in', unkg_blst_fn)
        np.save(miller_ids_fn, miller_ids)
        print('Miller indices saved in', miller_ids_fn)
    return None


def h5tonpy(ik, ibnd_lst):
    wfc_fn = 'wfc'+str(ik)+'.hdf5'.format(ik)
    unkg_set, miller_ids, _ = read_wfc(wfc_fn)

    return unkg_set[ibnd_lst[0]-1:ibnd_lst[-1],:], miller_ids


def read_wfc(fn):
    #Read wfc file
    print("Read ",fn)
    f = h5py.File(fn)

    igwx = f.attrs['igwx'] # int
    nbnd = f.attrs['nbnd'] # int
    npol = f.attrs['npol'] # int
    #gamma_only = f.attrs['gamma_only'] # bool
    #ik = f.attrs['ik'] # int k-point index
    #ispin = f.attrs['ispin'] # int
    #ngw = f.attrs['ngw'] # int
    #scale_factor = f.attrs['scale_factor'] #float
    #xk = f.attrs['xk'] # 3 components array in Bohr^-1?

    miller_ids = np.array(f['MillerIndices']) # (3 x 3)
    #print("\nMiller indices are saved in a text file")
    #rec_latt = np.zeros((3,3))
    #rec_latt[0,:] = np.array(f['MillerIndices'].attrs['bg1'])
    #rec_latt[1,:] = np.array(f['MillerIndices'].attrs['bg2'])
    #rec_latt[2,:] = np.array(f['MillerIndices'].attrs['bg3'])

    evc = np.array(f['evc'])
    if npol == 2:
        print('Reading non-colinear spinor wavefunction')
        unkg_set = read_evc_non_colinear(evc, igwx, nbnd)
    else:
        print('Reading colinear wavefunction')
        unkg_set = read_evc(evc, igwx, nbnd)
    return unkg_set, miller_ids, npol


def read_evc(evc, igwx, nbnd):
    #print('converting the wavefunction coefficents to numpy format')
    psi_k_set = np.zeros((nbnd,igwx), dtype=np.complex128)
    for n, row in enumerate(evc):
        psi_k_set[n,:] = row[::2] + 1j * row[1::2]

    #print('converting a wavefunction file is done')

    return psi_k_set


def read_evc_non_colinear(evc, igwx, nbnd):
    #if npol == 2 the len of array will be doulbed
    #print('converting the wavefunction coefficents to numpy format')
    psi_k_set = np.zeros((nbnd,igwx*2), dtype=np.complex128)
    for n, row in enumerate(evc):
        psi_k_set[n,:] = row[::2] + 1j * row[1::2]

    #print('converting a wavefunction file is done')

    return psi_k_set


if __name__=='__main__':
    main()
