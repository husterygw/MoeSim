// CuTe SM100 MMA/TMA protocol adapted from gemm-sim's fixed BF16 template
// and the CUTLASS Blackwell tutorials (BSD-3-Clause, see third_party).
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_profiler_api.h>
#include <cutlass/bfloat16.h>
#include <cutlass/arch/barrier.h>
#include <cute/tensor.hpp>
#include <cute/arch/tmem_allocator_sm100.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace cute;

#define CHECK(call) do { auto result = (call); if (result != cudaSuccess) \
  throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(result)); } while (0)

using BF = cutlass::bfloat16_t;
constexpr int BM = 128, BN = 64, BK = 64, STAGES = 2, THREADS = 128;
enum Mode { full, mma_only, copy_only, lookup_only, output_only, idle };
struct Expert { int rows, first, output, weight; };
struct TaskTile { int expert, m, n; };
struct Witness { int expert, m, n, worker, sm; unsigned long long start, end; };

template<class T> struct Device {
  T* ptr = nullptr;
  explicit Device(size_t size) { CHECK(cudaMalloc(&ptr, std::max(size, size_t(1)) * sizeof(T))); }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  void upload(const std::vector<T>& x) {
    if (!x.empty()) CHECK(cudaMemcpy(ptr, x.data(), x.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
};
template<class LA, class LB> struct Shared {
  alignas(128) ArrayEngine<BF, cosize_v<LA>> a;
  alignas(128) ArrayEngine<BF, cosize_v<LB>> b;
  alignas(16) uint64_t tma[STAGES];
  alignas(16) uint64_t done;
  uint32_t accumulator;
};

__device__ unsigned long long timestamp() {
  unsigned long long value;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
  return value;
}
__host__ __device__ float input_value(size_t index, int seed) {
  return (int((index * 17 + seed) % 19) - 9) / 32.f;
}
__global__ void init(BF* data, size_t count, int seed) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    data[i] = BF(input_value(i, seed));
}
__global__ void evict(const uint4* buffer, size_t count, uint32_t* sink) {
  uint32_t value = 0;
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    value += buffer[i].x;
  sink[blockIdx.x * blockDim.x + threadIdx.x] = value;
}

template<class TA, class TB, class MA, class LA, class LB>
__global__ __launch_bounds__(THREADS) void grouped(
    CUTE_GRID_CONSTANT TA const a_atom, CUTE_GRID_CONSTANT TB const b_atom,
    MA mma, LA, LB, const TmaDescriptor* a_maps, const TmaDescriptor* b_maps,
    const Expert* experts, int expert_count, const TaskTile* indexed, BF* output,
    Witness* witness, float* checksum, int tasks, int n, int k, int m_max, int bank,
    int mode, bool preindexed, bool one_round) {
  extern __shared__ char memory[];
  auto& sh = *reinterpret_cast<Shared<LA,LB>*>(memory);
  bool warp0 = threadIdx.x < 32;
  bool elected = elect_one_sync();
  const auto shape = make_shape(_128{}, _64{}, _64{});
  auto sa = make_tensor(make_smem_ptr(sh.a.begin()), LA{});
  auto sb = make_tensor(make_smem_ptr(sh.b.begin()), LB{});
  auto cta = mma.get_slice(_0{});
  auto ra = cta.make_fragment_A(sa);
  auto rb = cta.make_fragment_B(sb);
  auto ids = cta.partition_C(make_identity_tensor(select<0,1>(shape)));
  auto acc = cta.make_fragment_C(ids);
  const bool tensor = mode == full || mode == mma_only;
  const bool loading = mode == full || mode == copy_only;
  TMEM::Allocator1Sm allocator;
  if (tensor && warp0) allocator.allocate(BN, &sh.accumulator);
  if (warp0 && elected) {
    if (tensor) initialize_barrier(sh.done, 1);
    if (loading) for (int i = 0; i < STAGES; ++i) initialize_barrier(sh.tma[i], 1);
  }
  if (mode == mma_only) {
    for (int i = threadIdx.x; i < cosize_v<LA>; i += THREADS) sh.a.begin()[i] = BF(.125f);
    for (int i = threadIdx.x; i < cosize_v<LB>; i += THREADS) sh.b.begin()[i] = BF(.125f);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  if (tensor) acc.data() = sh.accumulator;
  int phase[STAGES] = {0, 0};
  int mma_phase = 0;
  int nt = (n + BN - 1) / BN;
  for (int t = blockIdx.x; t < tasks; t += one_round ? tasks : gridDim.x) {
    unsigned long long start = witness && threadIdx.x == 0 ? timestamp() : 0;
    TaskTile tile = indexed[t];
    if (!preindexed && mode != idle) {
      int lo = 0, hi = expert_count;
      while (lo + 1 < hi) {
        int mid = (lo + hi) / 2;
        if (experts[mid].first <= t) lo = mid;
        else hi = mid;
      }
      int local = t - experts[lo].first;
      tile = {lo, local / nt, local % nt};
    }
    Expert expert = experts[tile.expert];
    if (tensor || loading) {
      auto at = a_atom.get_tma_tensor(make_shape(m_max, k));
      auto bt = b_atom.get_tma_tensor(make_shape(n, k));
      auto a = local_tile(at, shape, make_coord(tile.m, tile.n, _), Step<_1, X, _1>{});
      auto b = local_tile(bt, shape, make_coord(tile.m, tile.n, _), Step<X, _1, _1>{});
      auto [ga, da] = tma_partition(a_atom, _0{}, make_layout(_1{}),
          group_modes<0,3>(sa), group_modes<0,3>(cta.partition_A(a)));
      auto [gb, db] = tma_partition(b_atom, _0{}, make_layout(_1{}),
          group_modes<0,3>(sb), group_modes<0,3>(cta.partition_B(b)));
      auto load = [&](int step) {
        int slot = step % STAGES;
        if (warp0 && elected) {
          set_barrier_transaction_bytes(sh.tma[slot], (BM + BN) * BK * sizeof(BF));
          copy(a_atom.with(a_maps + tile.expert, sh.tma[slot]), ga(_,step), da(_,slot));
          copy(b_atom.with(b_maps + bank * expert_count + expert.weight, sh.tma[slot]), gb(_,step), db(_,slot));
        }
      };
      int steps = (k + BK - 1) / BK;
      if (loading) for (int s = 0; s < min(STAGES, steps); ++s) load(s);
      mma.accumulate_ = UMMA::ScaleOut::Zero;
      for (int step = 0; step < steps; ++step) {
        int slot = step % STAGES;
        if (loading) {
          wait_barrier(sh.tma[slot], phase[slot]);
          phase[slot] ^= 1;
        }
        if (tensor) {
          if (warp0) {
            for (int i = 0; i < BK / 16; ++i) {
              gemm(mma, ra(_,_,i,slot), rb(_,_,i,slot), acc);
              mma.accumulate_ = UMMA::ScaleOut::One;
            }
            cutlass::arch::umma_arrive(&sh.done);
          }
          wait_barrier(sh.done, mma_phase);
          mma_phase ^= 1;
        }
        __syncthreads();
        if (loading && step + STAGES < steps) load(step + STAGES);
      }
      if (tensor) {
        auto t2r = make_tmem_copy(SM100_TMEM_LOAD_16dp256b2x{}, acc);
        auto thread_copy = t2r.get_slice(threadIdx.x);
        auto coords = thread_copy.partition_D(ids);
        auto registers = make_tensor<float>(cute::shape(coords));
        copy(t2r, thread_copy.partition_S(acc), registers);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        if (mode == full) {
          for (int i = 0; i < size(registers); ++i) {
            int row = tile.m * BM + get<0>(coords(i));
            int col = tile.n * BN + get<1>(coords(i));
            if (row < expert.rows && col < n) output[size_t(expert.output + row) * n + col] = BF(registers(i));
          }
        } else if (threadIdx.x == 0) {
          checksum[t] = registers(0);
        }
      } else if (threadIdx.x == 0) {
        checksum[t] = float(sh.a.begin()[0]);
      }
    } else if (mode == output_only) {
      for (int i = threadIdx.x; i < BM * BN; i += THREADS) {
        int row = tile.m * BM + i / BN;
        int col = tile.n * BN + i % BN;
        if (row < expert.rows && col < n) output[size_t(expert.output + row) * n + col] = BF(float(i & 31));
      }
    } else if (threadIdx.x == 0) {
      checksum[t] = mode == idle ? float(t) : float(tile.expert + tile.m + tile.n);
    }
    __syncthreads();
    if (witness && threadIdx.x == 0) {
      int sm;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
      witness[t] = {tile.expert, tile.m, tile.n, int(blockIdx.x), sm, start, timestamp()};
    }
  }
  __syncthreads();
  if (tensor && warp0) {
    allocator.release_allocation_lock();
    allocator.free(sh.accumulator, BN);
  }
}

int run_case(const std::map<std::string,std::string>& args) {
  try {
    auto get = [&](const char* key, const char* normal) { return args.count(key) ? args.at(key) : std::string(normal); };
    int n = std::stoi(get("--n", "768")), k = std::stoi(get("--k", "2048"));
    int workers = std::stoi(get("--workers", "0")), samples = std::stoi(get("--samples", "30"));
    int banks = std::stoi(get("--banks", "1"));
    std::string cache = get("--cache", "hot");
    bool trace = get("--trace", "0") == "1", counter = get("--counter", "0") == "1";
    bool alias = get("--shared-weight", "0") == "1", preindexed = get("--mapping", "lookup") == "indexed";
    int mode = std::map<std::string,int>{{"full",full},{"mma",mma_only},{"copy",copy_only},{"lookup",lookup_only},{"output",output_only},{"idle",idle}}.at(get("--mode", "full"));
    auto hist = get("--hist", "16,128,129");
    std::vector<int> rows;
    std::stringstream input(hist);
    std::string item;
    while (std::getline(input, item, ',')) rows.push_back(std::stoi(item));
    if (n < 8 || k < 8 || k % 8 || n % 8 || workers < 0 || banks < 1 || samples < 1 ||
        rows.empty() || *std::min_element(rows.begin(),rows.end()) < 0 || (cache != "hot" && cache != "cold" && cache != "rotating"))
      throw std::runtime_error("invalid aligned geometry or timing option");
    cudaDeviceProp device;
    CHECK(cudaGetDeviceProperties(&device, 0));
    if (device.major != 10 || device.minor != 0) throw std::runtime_error("requires SM100 B200");
    std::vector<Expert> groups;
    std::vector<TaskTile> tiles;
    int m_total = 0, m_max = *std::max_element(rows.begin(),rows.end());
    for (size_t e = 0; e < rows.size(); ++e) {
      groups.push_back({rows[e], int(tiles.size()), m_total, alias ? 0 : int(e)});
      m_total += rows[e];
      for (int m = 0; m < (rows[e] + BM - 1) / BM; ++m)
        for (int j = 0; j < (n + BN - 1) / BN; ++j) tiles.push_back({int(e), m, j});
    }
    if (tiles.empty()) {
      std::cout << "{\"correct\":true,\"tiles\":0,\"samples_us\":[0]}\n";
      return 0;
    }
    int grid = workers ? std::min(workers, int(tiles.size())) : int(tiles.size());
    size_t a_count = size_t(m_total) * k;
    size_t b_count = size_t(n) * k * (alias ? 1 : rows.size()) * banks;
    if ((a_count + b_count + size_t(m_total) * n) * sizeof(BF) > device.totalGlobalMem / 2)
      throw std::runtime_error("fixture exceeds safe device allocation envelope");
    Device<BF> a(a_count), b(b_count), output(size_t(m_total)*n);
    Device<Expert> meta(groups.size());
    Device<TaskTile> task_map(tiles.size());
    Device<Witness> witnesses(trace ? tiles.size() : 0);
    Device<float> sums(tiles.size());
    Device<TmaDescriptor> a_maps(groups.size()), b_maps(groups.size()*banks);
    meta.upload(groups);
    task_map.upload(tiles);
    init<<<256,256>>>(a.ptr,a_count,11);
    init<<<256,256>>>(b.ptr,b_count,29);
    CHECK(cudaDeviceSynchronize());
    auto mma = make_tiled_mma(SM100_MMA_F16BF16_SS<BF,BF,float,BM,BN,UMMA::Major::K,UMMA::Major::K>{});
    auto shape = make_shape(_128{}, _64{}, _64{});
    auto la = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<BF>{}, append(partition_shape_A(mma,select<0,2>(shape)),Int<STAGES>{}));
    auto lb = UMMA::tile_to_mma_shape(UMMA::Layout_K_SW128_Atom<BF>{}, append(partition_shape_B(mma,select<1,2>(shape)),Int<STAGES>{}));
    auto atom_a = [&](const BF* ptr,int m) {
      auto t = make_tensor(make_gmem_ptr(ptr), make_layout(make_shape(m,k),make_stride(k,_1{})));
      return make_tma_atom(SM90_TMA_LOAD{},t,la(_,_,_,_0{}),select<0,2>(shape));
    };
    auto atom_b = [&](const BF* ptr) {
      auto t = make_tensor(make_gmem_ptr(ptr), make_layout(make_shape(n,k),make_stride(k,_1{})));
      return make_tma_atom(SM90_TMA_LOAD{},t,lb(_,_,_,_0{}),select<1,2>(shape));
    };
    auto ta = atom_a(a.ptr,m_max);
    auto tb = atom_b(b.ptr);
    std::vector<TmaDescriptor> maps_a, maps_b;
    for (auto e : groups) {
      auto desc = atom_a(e.rows ? a.ptr + size_t(e.output)*k : a.ptr,std::max(1,e.rows));
      maps_a.push_back(*desc.get_tma_descriptor());
    }
    for (int bank=0;bank<banks;++bank) for (size_t e=0;e<groups.size();++e) {
      size_t w=alias ? bank : size_t(bank)*groups.size()+e;
      auto desc=atom_b(b.ptr+w*n*k);
      maps_b.push_back(*desc.get_tma_descriptor());
    }
    a_maps.upload(maps_a);
    b_maps.upload(maps_b);
    auto kernel=grouped<decltype(ta),decltype(tb),decltype(mma),decltype(la),decltype(lb)>;
    int shared_bytes=sizeof(Shared<decltype(la),decltype(lb)>);
    CHECK(cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
    int occupancy=0;
    CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,kernel,THREADS,shared_bytes));
    cudaFuncAttributes info;
    CHECK(cudaFuncGetAttributes(&info,kernel));
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    auto launch=[&](int bank) {
      kernel<<<grid,THREADS,shared_bytes,stream>>>(ta,tb,mma,la,lb,a_maps.ptr,b_maps.ptr,meta.ptr,groups.size(),
        task_map.ptr,output.ptr,trace ? witnesses.ptr : nullptr,sums.ptr,tiles.size(),
        n,k,m_max,bank,mode,preindexed,!workers);
      CHECK(cudaGetLastError());
    };
    bool cold = cache == "cold";
    size_t eviction_count = cold ? size_t(device.l2CacheSize)*3/sizeof(uint4) : 0;
    Device<uint4> evict_buffer(eviction_count);
    Device<uint32_t> evict_sink(cold ? 2048*256 : 0);
    if(cold) CHECK(cudaMemset(evict_buffer.ptr,13,eviction_count*sizeof(uint4)));
    auto prepare=[&] { if(cold) evict<<<2048,256,0,stream>>>(evict_buffer.ptr,eviction_count,evict_sink.ptr); };
    for(int i=0;i<5;++i) { prepare(); launch(0); }
    CHECK(cudaStreamSynchronize(stream));
    std::vector<double> times;
    if (counter) {
      prepare();
      CHECK(cudaStreamSynchronize(stream));
      CHECK(cudaProfilerStart());
      launch(0);
      CHECK(cudaStreamSynchronize(stream));
      CHECK(cudaProfilerStop());
    } else {
      cudaEvent_t start, stop;
      CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
      int repeats = cold ? 1 : cache=="rotating" ? banks : 8;
      cudaGraph_t graph; cudaGraphExec_t executable;
      CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
      prepare();
      CHECK(cudaEventRecordWithFlags(start,stream,cudaEventRecordExternal));
      for(int j=0;j<repeats;++j) launch(cache=="rotating" ? j : 0);
      CHECK(cudaEventRecordWithFlags(stop,stream,cudaEventRecordExternal));
      CHECK(cudaStreamEndCapture(stream,&graph));
      CHECK(cudaGraphInstantiate(&executable,graph,0));
      for(int round=0;round<3;++round) {
        CHECK(cudaGraphLaunch(executable,stream)); CHECK(cudaStreamSynchronize(stream));
        for(int i=0;i<(samples+2)/3;++i) {
          CHECK(cudaGraphLaunch(executable,stream)); CHECK(cudaStreamSynchronize(stream));
          float ms; CHECK(cudaEventElapsedTime(&ms,start,stop));
          times.push_back(double(ms)*1000/repeats);
        }
      }
      CHECK(cudaGraphExecDestroy(executable)); CHECK(cudaGraphDestroy(graph));
      CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    }
    bool correct=true;
    if(mode==full) {
      launch(0); CHECK(cudaStreamSynchronize(stream));
      for(size_t i=0;i<groups.size();++i) {
        auto e=groups[i];
        if(!e.rows) continue;
        for(int row : {0,e.rows/2,e.rows-1}) for(int col : {0,n-1}) {
          float expected=0;
          for(int p=0;p<k;++p)
            expected+=input_value(size_t(e.output+row)*k+p,11)*input_value((size_t(e.weight)*n+col)*k+p,29);
          BF actual;
          CHECK(cudaMemcpy(&actual,output.ptr+size_t(e.output+row)*n+col,sizeof(BF),cudaMemcpyDeviceToHost));
          if (std::abs(float(actual)-float(BF(expected)))>.002f*(1+std::abs(expected))) correct=false;
        }
      }
    }
    std::cout << "{\"correct\":"<<(correct?"true":"false")<<",\"tiles\":"<<tiles.size()
      <<",\"workers\":"<<grid<<",\"sm_count\":"<<device.multiProcessorCount<<",\"l2_bytes\":"<<device.l2CacheSize
      <<",\"smem_bytes\":"<<shared_bytes<<",\"registers\":"<<info.numRegs<<",\"resident_ctas\":"<<occupancy<<",\"samples_us\":[";
    for(size_t i=0;i<times.size();++i) std::cout<<(i?",":"")<<times[i];
    std::cout<<"]";
    if(trace) {
      std::vector<Witness> events(tiles.size());
      CHECK(cudaMemcpy(events.data(),witnesses.ptr,events.size()*sizeof(Witness),cudaMemcpyDeviceToHost));
      std::cout<<",\"witness\":[";
      for(size_t i=0;i<events.size();++i) {
        auto w=events[i]; std::cout<<(i?",":"")<<"["<<w.expert<<","<<w.m<<","<<w.n<<","<<w.worker<<","<<w.sm<<","<<w.start<<","<<w.end<<"]";
      }
      std::cout<<"]";
    }
    std::cout<<"}\n";
    CHECK(cudaStreamDestroy(stream));
    return correct ? 0 : 3;
  } catch (const std::exception& e) {
    std::cerr<<e.what()<<"\n";
    return 2;
  }
}

int main(int argc, char** argv) {
  std::map<std::string,std::string> args;
  if (argc == 2 && std::string(argv[1]) == "--batch") {
    std::string line;
    while (std::getline(std::cin, line)) {
      args.clear();
      std::istringstream input(line);
      std::string key, value;
      while (input >> key >> value) args[key] = value;
      int status = run_case(args);
      std::cout << std::flush;
      if (status) return status;
    }
    return 0;
  }
  if (argc % 2 != 1) return 2;
  for (int i = 1; i + 1 < argc; i += 2) args[argv[i]] = argv[i+1];
  return run_case(args);
}
