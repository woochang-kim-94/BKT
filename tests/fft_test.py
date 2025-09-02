"""
Testing the 2D FFT implementation using numpy and FFTW

Note, the normalization convetion used by numpy is different from FFTW, especially for the inverse FFT. Numpy does not normalize the forward FFT, but normalizes the inverse FFT by 1/N, where N is the total number of elements. FFTW does not normalize either transform by default.

"""
import numpy as np
import numpy.fft as fft


test_array = np.zeros((4, 4), dtype=np.complex128)
for i in range(4):
    for j in range(4):
        test_array[i, j] = complex(i, j)

print("Input array:")
print(test_array)

# Perform 2D fft
fft_result = fft.fft2(test_array)
print("\n2D FFT result:")
print(fft_result)



