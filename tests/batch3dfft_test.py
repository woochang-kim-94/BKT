"""
Testing the 2D FFT implementation using numpy and FFTW

Note, the normalization convetion used by numpy is different from FFTW, especially for the inverse FFT. Numpy does not normalize the forward FFT, but normalizes the inverse FFT by 1/N, where N is the total number of elements. FFTW does not normalize either transform by default.

"""
import numpy as np
import numpy.fft as fft
import h5py as h5

np.random.seed(42)
nbnd, nr1, nr2, nr3 = 2, 4, 4, 4

test_array = np.zeros((2, 4, 4, 4), dtype=np.complex128)
test_array = np.random.rand(nbnd, nr1, nr2, nr3) + 1j * np.random.rand(nbnd, nr1, nr2, nr3)

print("Input array:")
print(test_array)

# Perform 3D batch inverse fft. the 1st index is the band index
# Note we multiply by (nr1*nr2*nr3) to account for numpy's normalization convention of ifft
ifft_array = (nr1 * nr2 * nr3 ) * fft.ifftn(test_array, axes=(1, 2, 3))
print("After ifftn:")
print(ifft_array)

# Save the input and output arrays to an HDF5 file for comparison with FFTW results
# We save the real and imaginary parts separately in the last dimension
with h5.File("batch3dfft_test_data.h5", "w") as f:
    f.create_dataset("input", shape=(nbnd, nr1, nr2, nr3, 2), dtype=np.float64)
    f.create_dataset("ifft_output", shape=(nbnd, nr1, nr2, nr3, 2), dtype=np.float64)
    f["input"][:, :, :, :, 0] = test_array.real
    f["input"][:, :, :, :, 1] = test_array.imag
    f["ifft_output"][:, :, :, :, 0] = ifft_array.real
    f["ifft_output"][:, :, :, :, 1] = ifft_array.imag
