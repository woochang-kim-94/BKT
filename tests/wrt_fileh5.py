import numpy as np
import h5py


# write a example hdf5 file which contains a complex 4d array
data = np.zeros((2, 3, 3, 3), dtype=np.complex128)

# fill the array with some values
for i in range(2):
    for j in range(3):
        for k in range(3):
            for l in range(3):
            ## put some random values
                data[i, j, k, l] = np.random.rand()+1j*np.random.rand()


# print the couple of values
print("data[0,0,0,0] =", data[0, 0, 0, 0])
print("data[1,2,2,2] =", data[1, 2, 2, 2])
print("data[1,1,1,1] =", data[1, 1, 1, 1])
print("data[0,1,2,1] =", data[0, 1, 2, 1])
print("data[1,0,1,2] =", data[1, 0, 1, 2])


# write the array to a hdf5 file
# hdf5 does not support complex numbers natively.
# so we will store it in a (2, 3, 3, 3, 2) array instead
# where the last dimension is the real and imaginary part
with h5py.File("example.h5", "w") as f:
    # create a dataset with the shape (2, 3, 3, 3, 2)
    dset = f.create_dataset("complex_data", (2, 3, 3, 3, 2), dtype=np.float64)
    # fill the dataset with the real and imaginary parts
    dset[:, :, :, :, 0] = data.real
    dset[:, :, :, :, 1] = data.imag
