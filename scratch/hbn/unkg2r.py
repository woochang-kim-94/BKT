import sys
import numpy as np
from os.path import join as pjoin
sys.path.append('/pscratch/sd/w/wkim94/wigner/v.0.1/pywigner')
from structure import Lattice
from gen_wfc import read_inp
from fft_mod import put_FFTbox, ifft_g2r


def unkg2r():
    """
    Read Un(v,c)kg_k file and store the unkr in the fftbox.
    """
    print()
    print(" Read Un(v,c)kg_k file and store the unkr in the fftbox.  ")
    prefix, alat, A_uc, transMat, nk_sc, nv_sc, nc_sc, nF_sc, gen_val, gen_con, ecutwfc, noncolin = read_inp("pywigner.inp")

    fftgrid = np.array([20, 20, 192], dtype=np.int64)
    nfft = np.prod(fftgrid)

    if noncolin:
        nspin = 2
    else:
        nspin = 1
    n1, n2, n3 = fftgrid
    print("Size of Unkr file", nv_sc*nspin*nfft*16/(2**30), " GB")


    # Set up the Lattice
    latt_uc = Lattice(avec=alat*A_uc, unit='bohr')
    print()
    print("Unit cell lattice vectors")
    print(latt_uc)
    latt_sc = latt_uc.make_supercell(transMat)
    print()
    print("Supercell lattice vectors")
    print(latt_sc)


    for ik in range(nk_sc):
        print()
        print(f"Reading Un(v,c)kg_k{ik+1} file")
        unkr_set = np.zeros((nv_sc, nspin, n1, n2, n3), dtype=np.complex128)
        unkg_set = np.load(pjoin(prefix+".save",f"./Unkg_k{ik+1}.npy"))
        gvecs = np.load(pjoin(prefix+".save",f"./Gvecs_k{ik+1}.npy"))
        for ibnd in range(nv_sc):
            unkg_FFTbox = put_FFTbox(unkg_set[ibnd, :], gvecs, fftgrid, noncolin) 
            unkr_set[ibnd,:,:,:,:] = nfft*(1/latt_sc.vol**0.5)*ifft_g2r(unkg_FFTbox)
            # Check the normalization
            print(f"integral |unkr|**2 ibnd={ibnd}: ", np.sum(np.abs(unkr_set[ibnd,:,:,:,:])**2)*latt_sc.vol/nfft)
        # Save the unkr_set
        np.save(pjoin(prefix+".save",f"./Unkr_k{ik+1}.npy"), unkr_set)


if __name__ == "__main__":
    unkg2r()
