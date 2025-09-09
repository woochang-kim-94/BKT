import numpy as np
import h5py

data = np.zeros((2, 3, 3, 3), dtype=np.complex128)
with h5py.File("example.h5", "r") as f:
    # create a dataset with the shape (2, 3, 3, 3, 2)
    # fill the dataset with the real and imaginary parts
    _data = f["complex_data"][:]
    data[:, :, :, :] += _data[:, :, :, :, 0]
    data[:, :, :, :] += 1j * _data[:, :, :, :, 1]



# print the couple of values
print("data[0,0,0,0] =", data[0, 0, 0, 0])
print("data[1,2,2,2] =", data[1, 2, 2, 2])
print("data[1,1,1,1] =", data[1, 1, 1, 1])
print("data[0,1,2,1] =", data[0, 1, 2, 1])
print("data[1,0,1,2] =", data[1, 0, 1, 2])
