#include <cuda/std/mdspan>
#include <iostream>
int main() {
    double buf[6];
    cuda::std::mdspan<double, cuda::std::extents<size_t, 2, 3>> A(buf);
    A(1,2) = 42.0;
    std::cout << A(1,2) << std::endl;
    return (A(1,2) == 42.0) ? 0 : 1;
}
