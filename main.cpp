#include <ctime>
#include <iomanip>
#include <format>
#include <algorithm>
//#include <execution>
#include <fftw3.h>
#include <H5Cpp.h>
using namespace H5;
#include "bkt/common.hpp"
#include "bkt/input.hpp"
#include "bkt/lattice.hpp"
#include "bkt/mdspan.hpp"

#ifndef GIT_COMMIT_HASH
#define GIT_COMMIT_HASH "unknown"
#endif

/**
 * @brief Compute the norm of a band in the FFT box in real space
 * @param fftbox pointer to the FFT box  (nr1, nr2, nr3)
 * @param b The band index
 * @param dvol The volume element in real space
 * @return The norm of the band
 */
double band_rnorm(cplx* fftbox, size_t nfft, std::size_t ibnd, double dvol) 
{
  // Parallel + vectorized:
  double sum = std::transform_reduce( // parallel + vectorized
                                     fftbox, fftbox + nfft, 0.0,
                                     std::plus<>{},
                                     [](auto z) noexcept { return std::norm(z); });

  return sum * dvol;
}

/**
 * @brief Batched 3D inverse FFT from G-space to R-space using FFTW_BACKWARD
 * @param data_in pointer to input data in G-space (complex). we assume the input is already in the right fftw layout 
 * @param data_out pointer to output data in R-space (complex). likewise, we assume the output is already in a contiguous layout
 * @param nbnd number of bands (howmany)
 * @param nr1 number of grid points in the first dimension
 * @param nr2 number of grid points in the second dimension
 * @param nr3 number of grid points in the third dimension
 * @param scale scaling factor to normalize the output
 * @param nthreads number of threads to use (default is 1)
 */
void batched_ifft3_g2r(cplx* data_in,
                       cplx* data_out,
  int nbnd, int nr1, int nr2, int nr3,
  double scale = 1.0,
  int nthreads = 1)
{
if (nthreads > 1) { fftw_init_threads(); fftw_plan_with_nthreads(nthreads); }

int n[3] = { nr1, nr2, nr3 };
int howmany = nbnd;
int inembed[3] = { nr1, nr2, nr3 }; // physical dimensions of the input array. without padding it is the same as n
int onembed[3] = { nr1, nr2, nr3 }; // physical dimensions of the output array. without padding it is the same as n
int istride = 1, ostride = 1; // step between consecutive points within a single transform
int idist = nr1 * nr2 * nr3; // jump between bands
int odist = nr1 * nr2 * nr3; // jump between bands

// Note, the unk(G) to unk(r) fft plan is always the same regardless of k-point
// so we can reuse it throughout the ik loop in the IO part. Later we should seperate this part
// to the outside of the ik loop.
fftw_plan plan = fftw_plan_many_dft(
/*rank*/3, n, howmany,
reinterpret_cast<fftw_complex*>(data_in), inembed, 
istride, idist,
reinterpret_cast<fftw_complex*>(data_out), onembed, 
ostride, odist,
FFTW_BACKWARD, FFTW_ESTIMATE);

fftw_execute(plan);
fftw_destroy_plan(plan);

// normalize to your convention:
const size_t total = size_t(nbnd * nr1 * nr2 * nr3);

std::transform(data_out, data_out + total, data_out,
  [scale](auto x){ return x * scale; });

if (nthreads > 1) fftw_cleanup_threads();
}



/**  
* Function to put unkg into fftbox
* @param gvecs g-vectors in Miller indices (ng, 3)
* @param unkg wavefunctions in G-space (nbnd, ng)
* @param nbnd number of bands
* @param ng number of g-vectors
* @param fftbox output fftbox (nbnd , nr1, nr2, nr3); should be zero-initialized
*/
void put_FFTbox(
  bkt::mdspan<int, bkt::dyn, bkt::dyn> gvecs,   
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn> unkg,
  size_t nbnd, size_t ng,
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn> fftbox)  
{
  size_t nr1 = fftbox.extent(1);
  size_t nr2 = fftbox.extent(2);
  size_t nr3 = fftbox.extent(3);

  auto wrap_index = [](int g, size_t N) {
      int m = g % static_cast<int>(N); // now m is in (-N+1, N-1)
      if (m < 0) m += static_cast<int>(N); // now m is in (0, N-1)
      return static_cast<size_t>(m);
  };

  for (size_t ibnd = 0; ibnd < nbnd; ++ibnd) {
      for (size_t ig = 0; ig < ng; ++ig) {
          auto h = gvecs(ig, 0);
          auto k = gvecs(ig, 1);
          auto l = gvecs(ig, 2);
          auto ix = wrap_index(h, nr1);
          auto iy = wrap_index(k, nr2);
          auto iz = wrap_index(l, nr3);
          fftbox(ibnd, ix, iy, iz) = unkg(ibnd, ig);  // or += if accumulate
      }
  }
}


int main(int argc, char** argv) {
  std::time_t now = std::time(nullptr);
  std::cout << "     Starts on: " << std::asctime(std::localtime(&now));
  std::cout <<
  R"( 
        ____   _  __ _______ 
       |  _ \ | |/ /|__   __|
       | |_) || ' /    | |   
       |  _ < |  <     | |   
       | |_) || . \    | |   
       |____/ |_|\_\   |_|   
  )" << "\n";

  std::cout << "     Git commit: " << GIT_COMMIT_HASH << "\n\n";

  std::cout << "     Woochang Kim (2025) \n";
  std::cout << "     woochang_kim@berkeley.edu \n\n";

  std::cout << "\n\n\n";


  // 1. Read input file
  std::string input_file = (argc > 1) ? argv[1] : "exx.inp";
  std::cout << "     Reading input from: " << input_file << "\n";

  // 1.1 Call parser (just echo for now)
  bkt::Config cfg = bkt::parse_input(input_file);

  std::cout << "     prefix: " << cfg.prefix << "\n";
  std::cout << "     carrier_type: " << cfg.carrier_type << "\n";
  std::cout << "     noncolin: " << std::boolalpha << cfg.noncolin << "\n";
  std::cout << "     FFT grid: " << cfg.FFTgrid[0] << " " << cfg.FFTgrid[1] << " " << cfg.FFTgrid[2] << "\n";
  std::cout << "     screening_parameter: " << cfg.screening_parameter << "\n";
  std::cout << "     use_saveKexx: " << cfg.use_saveKexx << "\n";
  std::cout << "     debug: " << cfg.debug << "\n";
  std::cout << "     algo: " << cfg.algo << "\n";
  std::cout << "     celldm(1): " << cfg.celldm1 << " (Bohr)\n\n";


  // 2. (TODO) Set up data structures
  size_t nr1 = cfg.FFTgrid[0], nr2 = cfg.FFTgrid[1], nr3 = cfg.FFTgrid[2];
  size_t nfft = nr1 * nr2 * nr3;
  bkt::Lattice latt = bkt::Lattice(cfg.avec);
  // print the lattice vectors
  std::cout << "     CELL_PARAMETERS (Bohr):\n";
  std::cout << std::setprecision(NUM_DIGITS);
  for (int r = 0; r < 3; ++r) {
    std::cout << "     "
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][0]
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][1]
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][2]
    << "\n";
  }
  std::cout << "\n";
  
  std::cout << "     CELL_PARAMETERS (Angstrom):\n";
  std::cout << std::setprecision(NUM_DIGITS);
  for (int r = 0; r < 3; ++r) {
    std::cout << "     "
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][0] * bkt::phys::BOHR2ANG
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][1] * bkt::phys::BOHR2ANG
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.avec[r][2] * bkt::phys::BOHR2ANG
    << "\n";
  }
  std::cout << "\n";

  std::cout << "     RECIPROCAL LATTICE VECTORS (2pi/alat):\n";
  std::cout << std::setprecision(NUM_DIGITS);
  for (int r = 0; r < 3; ++r) {
    std::cout << "     "
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << latt.bvec[r][0] * (latt.alat * 0.5 / bkt::phys::PI)
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << latt.bvec[r][1] * (latt.alat * 0.5 / bkt::phys::PI)
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << latt.bvec[r][2] * (latt.alat * 0.5 / bkt::phys::PI)
    << "\n";
  }
  std::cout << "\n";

  // TODO: more printouts
  // 2.2 k & q grids
  std::cout << "     K_POINTS (crystal coords):\n";
  for (size_t ik = 0; ik < cfg.nk; ik++) {
    std::cout << "     "
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.kpts_crys[ik][0]
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.kpts_crys[ik][1]
    << std::setw(14) << std::fixed << std::setprecision(NUM_DIGITS) << std::showpos
    << cfg.kpts_crys[ik][2]
    << "\n";
  }
  std::cout << "\n";
  
  // 3. Main calculation
  // 3.1 Read wavefunctions
  // define gvecs container
  size_t nbnd = 4; // HARD-CODED !!!!
  auto unkr_fftbox_raw = bkt::AlignedAllocator<cplx>::allocate(cfg.nk * nbnd * nr1 * nr2 * nr3);
  bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn> unkr_fftbox(unkr_fftbox_raw, cfg.nk, nbnd, nr1, nr2, nr3);
  for (size_t ik = 0; ik < cfg.nk; ik++) {
    std::cout << "\n";
    std::cout << "     K-point #" << ik+1 << "\n";
    std::cout << "     ------------\n";
    // read wavefunctions at k-point ik
    // 3.1.1 open the file
    // WK: we assume the wfc file is in cfg.prefix + ".save/wfc1.hdf5"
    // WK: we assume the dataset name is "evc"
    // WK: we assume the shape of evc is (nbnd, 2*ng) where ng is the number of g-vectors
    // WK: we assume the data type of evc is double (real and imaginary parts interleaved)
    std::string wfc_file = cfg.prefix + std::format(".save/wfc{}.hdf5", ik+1);
    H5File file(wfc_file, H5F_ACC_RDONLY);
    DataSet evc_DataSet = file.openDataSet("evc");
    DataSpace evc_DataSpace = evc_DataSet.getSpace();
  
  
    // Get shape
  
    // Get shape
    hsize_t dims[2];
    int ndims = evc_DataSpace.getSimpleExtentDims(dims);

    if (ndims != 2) {
        std::cerr << "Expected shape evc is 2D tensor, got something else\n";
        return 1;
    }

    // Below we do some implicit conversions, so we need to be careful
    size_t nbnd = dims[0], _ng2 = dims[1]; 
    size_t ng = (size_t) _ng2 / 2; // ng is the number of G-vectors
    // currently coeff is like (re im re im re im ...) so the dims[1] is actually 2 * ng
    std::cout << "nbnd = " << nbnd << ", ng = " << ng << std::endl;

    // Allocate aligned memory
    auto raw_in = bkt::AlignedAllocator<cplx>::allocate(nbnd * ng);
    evc_DataSet.read(raw_in, PredType::NATIVE_DOUBLE);
    // WK: raw_in is a complex array and the dataset is stored as double array with last dimension of size 2. Thus we read directly into the complex array.
    // This works because std::complex is guaranteed (?) to be stored as two consecutive doubles.

    // Wrap with mdspan (row-major)
    //bkt::md::mdspan<bkt::cplx, bkt::md::extents<size_t, cuda::std::dynamic_extent, cuda::std::dynamic_extent>> tensor_in(raw_in, nr1, nr2);
    bkt::mdspan<cplx, bkt::dyn, bkt::dyn> unkg(raw_in, nbnd, ng);
    // 3.2.1 FFT to R-space
    // 3.2.2 free the G-space wf
    double _norm = 0.0;
    for (size_t ibnd = 0; ibnd < nbnd; ibnd++) {
      std::cout << "nbnd = " << ibnd << ", ng = 0:5" << std::endl;
      for (size_t ig = 0; ig < 5; ig++) {
        std::cout << unkg(ibnd,ig) << " ";
      }
      std::cout << "\n";
      _norm = 0.0;
      for (size_t ig = 0; ig < ng; ig++) {
        _norm += std::norm(unkg(ibnd,ig)); // WK: std::norm gives |z|^2
      }
      std::cout << "  norm = " << _norm << "\n\n";
      assert( std::abs(_norm - 1.0) < bkt::phys::TOL6 );

      std::cout << std::endl;
    }

    DataSet gvecs_DataSet = file.openDataSet("MillerIndices");
    DataSpace gvecs_DataSpace = gvecs_DataSet.getSpace();

    auto gvecs_raw = bkt::AlignedAllocator<int>::allocate(ng * 3); // Miller indices
    hsize_t gvecs_dims[2];
    int gvecs_ndims = gvecs_DataSpace.getSimpleExtentDims(gvecs_dims);

    if (gvecs_ndims != 2 || gvecs_dims[0] != (hsize_t)ng || gvecs_dims[1] != 3) {
        std::cerr << "Expected shape Miller_indices is 2D tensor, got something else\n";
        return 1;
    }
    gvecs_DataSet.read(gvecs_raw, PredType::NATIVE_INT);
    bkt::mdspan<int, bkt::dyn, bkt::dyn> gvecs(gvecs_raw, ng, 3);

    // print first 10 gvecs
    //std::cout << "     First 10 G-vectors (Miller indices):\n";
    //for (size_t ig = 0; ig < 10; ig++) {
    //  std::cout << "     " << gvecs(ig,0) << "  "
    //                       << gvecs(ig,1) << "  "
    //                       << gvecs(ig,2) << "\n";
    //}

    // put to the FFTbox for fft

    auto unkg_fftbox_raw = bkt::AlignedAllocator<cplx>::allocate(nbnd * nr1 * nr2 * nr3);
    bkt::mdspan<cplx, bkt::dyn, bkt::dyn, bkt::dyn, bkt::dyn> unkg_fftbox(unkg_fftbox_raw, nbnd, nr1, nr2, nr3);
    put_FFTbox(gvecs, unkg, nbnd, ng, unkg_fftbox);

    // do inplace ifft from G to r (we don't need unk(G) anymore) 
    double scale = 1.0 / std::sqrt(latt.vol); // we normalze the unk(r) such that int |unk(r)|^2 dr = 1
    batched_ifft3_g2r(unkg_fftbox.data_handle(), &unkr_fftbox(ik,0,0,0,0), nbnd, nr1, nr2, nr3, scale);

    // check the norm after ifft
    double r_norm = 0.0;
    double dvol= latt.vol / (nr1 * nr2 * nr3);
    for (size_t ibnd = 0; ibnd < nbnd; ibnd++) {
      r_norm = 0.0;
      r_norm = band_rnorm(&unkr_fftbox(ik,ibnd,0,0,0), nfft, ibnd, dvol);
      std::cout << std::scientific << std::setprecision(17)
      << "After ifft, nbnd = " << ibnd << ", norm = " << r_norm << "\n";
      double error = std::abs(r_norm - 1.0);
      //std::cout << "std::abs(r_norm - 1.0) = " << error << "\n\n";
      assert(error < bkt::phys::TOL6);
    }
    // Clean up for this k-point
    free(raw_in);
    free(gvecs_raw);
    free(unkg_fftbox_raw);
  }// end of ik loop
  free(unkr_fftbox_raw);


  std::cout << "\n\n\n";
  now = std::time(nullptr);
  std::cout << "     This run was termiated on: " << std::asctime(std::localtime(&now)) << "\n";

  std::cout << "=------------------------------------------------------------------------------=\n";
  std::cout << "   JOB DONE. \n";
  std::cout << "=------------------------------------------------------------------------------=\n";
  return 0;
}
