#pragma once
#include <cstdlib>

namespace blochtools {
namespace utils {

template<typename T>
class AlignedAllocator {
public:
  static T* allocate(std::size_t n, std::size_t alignment = 64) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, n * sizeof(T)) != 0) {
      throw std::bad_alloc();
    }
      return reinterpret_cast<T*>(ptr);
  }

  static void deallocate(T* ptr) {
    free(ptr);
  }
};

} // namespace utils
} // namespace blochtools