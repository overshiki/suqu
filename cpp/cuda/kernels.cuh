#pragma once

#include <complex>
#include <string>
#include <vector>

namespace suqu::cuda {

using Complex = std::complex<double>;

struct KetCaseInput {
  const Complex* h0 = nullptr;          // d x d, column-major
  std::vector<const Complex*> drives;   // K matrices, each d x d column-major
  std::vector<const Complex*> samples;  // K rows, each num_times values
  const double* time_points = nullptr;  // num_times values
  const Complex* initial_state = nullptr;  // d values
  int num_times = 0;
};

enum class CollapseKind : int { Dense = 0, Diagonal = 1, SingleEntry = 2 };

struct LindbladStructure {
  int h0_diagonal = 0;                  // static_hamiltonian is diagonal
  std::vector<int> drive_diagonal;      // K entries: 1 if drive op k is diagonal
  std::vector<int> collapse_kind;       // C entries: CollapseKind as int
  std::vector<int> collapse_p;          // C entries: row of single entry
  std::vector<int> collapse_q;          // C entries: col of single entry
  std::vector<double> collapse_w;       // C entries: |L[p,q]|^2 for single entry
  std::vector<Complex> diag_coeff;      // C * d * d: l_r*conj(l_c) - 0.5*(d_r + d_c) for diagonal L
};

struct DensityCaseInput {
  const Complex* h0 = nullptr;
  std::vector<const Complex*> drives;
  std::vector<const Complex*> samples;
  std::vector<const Complex*> collapse;      // C matrices, each d x d column-major
  std::vector<const Complex*> collapse_ldl;  // C matrices L^H L, each d x d column-major
  const double* time_points = nullptr;
  const Complex* initial_state = nullptr;
  int num_times = 0;
  LindbladStructure structure;
};

struct DeviceInfo {
  bool available = false;
  std::string name;
  int sm_count = 0;
  std::size_t total_memory_bytes = 0;
  std::size_t memory_budget_bytes = 24ULL * 1000 * 1000 * 1000;
};

DeviceInfo query_device_info();

// Releases all cached device buffers in the current thread's buffer pool.
void clear_device_pool();

int device_count();

// Case indices sorted by descending trajectory length (LPT schedule; used by
// the multi-GPU driver to shard a batch across devices).
std::vector<int> descending_work_order(const std::vector<int>& lengths);

bool select_device(int ordinal, std::string& error);

// Maximum Hilbert-space dimension supported by the Lindblad block kernel.
int max_density_dimension();

bool launch_ket_batch(int d, const std::vector<KetCaseInput>& cases,
                      bool renormalize, bool store_all_times,
                      std::vector<Complex>& output, std::string& error);

bool launch_density_batch(int d, const std::vector<DensityCaseInput>& cases,
                          std::vector<Complex>& output, std::string& error,
                          int* structured_cases = nullptr);

bool launch_diagonalize(int d, const Complex* matrix, double* eigenvalues,
                        Complex* eigenvectors, std::string& error);

// Batched small-matrix complex Hermitian eigensolver (cyclic Jacobi) for
// d <= 32. Inputs are B column-major d x d matrices (already symmetrized).
// Outputs B ascending eigenvalue arrays (B * d) and column-major eigenvector
// matrices (B * d * d). converged[b] is set to 0 if a matrix did not converge
// within the sweep budget so the caller can fall back to CPU Eigen.
bool launch_jacobi_batch(int d, int B, const Complex* matrices,
                         double* eigenvalues, Complex* eigenvectors,
                         std::vector<int>& converged, std::string& error);

int sm_count();

} // namespace suqu::cuda
