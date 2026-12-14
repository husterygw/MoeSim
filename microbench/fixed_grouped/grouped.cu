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
enum Mode { full, mma_only, copy_only, lookup_only, output_only, idle,
            ring_only, alloc_only, mma_burst, single_credit, convert_only, scatter_store, linear_store, packed_store };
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
#ifdef RESOURCE_PROBES
  const bool tensor = mode == full || mode == mma_only || mode == mma_burst ||
                      mode == ring_only || mode == single_credit;
  const bool loading = mode == full || mode == copy_only || mode == ring_only || mode == single_credit;
  const bool allocate = tensor || mode == alloc_only;
  const int credits = mode == single_credit ? 1 : STAGES;
  const int repeats = mode == mma_burst ? 4 : 1;
#else
#ifdef STORE_PROBES
  const bool tensor = true;
#else
  const bool tensor = mode == full || mode == mma_only;
#endif
  const bool loading = mode == full || mode == copy_only;
  const bool allocate = tensor;
  constexpr int credits = STAGES, repeats = 1;
#endif
  TMEM::Allocator1Sm allocator;
  if (allocate && warp0) allocator.allocate(BN, &sh.accumulator);
  if (warp0 && elected) {
    if (tensor) initialize_barrier(sh.done, 1);
    if (loading) for (int i = 0; i < STAGES; ++i) initialize_barrier(sh.tma[i], 1);
  }
#ifdef STORE_PROBES
  {
#else
  if (mode == mma_only || repeats > 1) {
#endif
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
        int slot = step % credits;
        if (warp0 && elected) {
          set_barrier_transaction_bytes(sh.tma[slot], (BM + BN) * BK * sizeof(BF));
          copy(a_atom.with(a_maps + tile.expert, sh.tma[slot]), ga(_,step), da(_,slot));
          copy(b_atom.with(b_maps + bank * expert_count + expert.weight, sh.tma[slot]), gb(_,step), db(_,slot));
        }
      };
      int steps = (k + BK - 1) / BK;
      if (loading) for (int s = 0; s < min(credits, steps); ++s) load(s);
      mma.accumulate_ = UMMA::ScaleOut::Zero;
      for (int step = 0; step < steps; ++step) {
        int slot = step % credits;
        if (loading) {
          wait_barrier(sh.tma[slot], phase[slot]);
          phase[slot] ^= 1;
        }
        if (tensor) {
          if (warp0) {
            for (int burst = 0; burst < repeats; ++burst)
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
        if (loading && step + credits < steps) load(step + credits);
      }
      if (tensor) {
        auto t2r = make_tmem_copy(SM100_TMEM_LOAD_16dp256b2x{}, acc);
        auto thread_copy = t2r.get_slice(threadIdx.x);
        auto coords = thread_copy.partition_D(ids);
        auto registers = make_tensor<float>(cute::shape(coords));
        copy(t2r, thread_copy.partition_S(acc), registers);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#ifdef STORE_PROBES
        if (mode == convert_only) {
          // Retain every conversion without adding a global array store.
          for (int i=0; i<size(registers); ++i) {
            BF x(registers(i));
            asm volatile("" :: "h"(x.raw()));
          }
          if (threadIdx.x==0) checksum[t]=float(BF(registers(0)));
        } else if (mode == packed_store || mode == linear_store) {
          // Reuse the consumed A stage. Both paths pay the same transpose.
          auto tmp = reinterpret_cast<BF*>(memory) + BM*BK;
          for (int i=0; i<size(registers); ++i)
            tmp[get<0>(coords(i))*BN+get<1>(coords(i))]=BF(registers(i));
          __syncthreads();
          int width = mode==packed_store ? 8 : 1;
          for (int i=threadIdx.x*width; i<BM*BN; i+=THREADS*width) {
            int row=tile.m*BM+i/BN, col=tile.n*BN+i%BN;
            if (row<expert.rows && col<n) {
              auto ptr=output+size_t(expert.output+row)*n+col;
              if (width==8) *reinterpret_cast<uint4*>(ptr)=*reinterpret_cast<uint4*>(tmp+i);
              else *ptr=tmp[i];
            }
          }
        } else if (mode == scatter_store) {
#else
        if (mode == full) {
#endif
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
  if (allocate && warp0) {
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
    int mode = std::map<std::string,int>{{"full",full},{"mma",mma_only},{"copy",copy_only},{"lookup",lookup_only},{"output",output_only},{"idle",idle}
#ifdef RESOURCE_PROBES
        ,{"ring",ring_only},{"alloc",alloc_only},{"burst",mma_burst},{"serial",single_credit}
#endif
#ifdef STORE_PROBES
        ,{"convert",convert_only},{"scatter",scatter_store},{"linear",linear_store},{"packed",packed_store}
#endif
    }.at(get("--mode", "full"));
#ifdef STORE_PROBES
    // Packed/linear transpose uses a consumed A stage as temporary storage.
    if (k % BK != 0 || (mode != mma_only && mode < convert_only) ||
        (k != BK && (mode == packed_store || mode == linear_store)))
      throw std::runtime_error("invalid store probe");
#endif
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
    if (get("--order","expert") == "interleaved") {
      if (!preindexed) throw std::runtime_error("interleaving requires indexed mapping");
      std::stable_sort(tiles.begin(), tiles.end(), [](TaskTile a, TaskTile b) {
        return a.m != b.m ? a.m < b.m : a.n < b.n;
      });
    }
    if (tiles.empty()) {
    std::cout << "{\"correct\":true,\"tiles\":0,\"samples_us\":[0]}\n";
      return 0;
    }
    const bool sequence_probe=args.count("--sequence");
    const int warmup=std::stoi(get("--warmup-cycles","0"));
    const int repeats=sequence_probe ? std::stoi(get("--repeats","1"))
                                     : (cache=="cold" ? 1 : cache=="rotating" ? banks : 8);
    const int activation_banks=get("--reuse-activation","1")=="1" ? 1 : repeats;
    std::vector<int> sequence;
    if(sequence_probe) {
      std::stringstream stream_ids(get("--sequence",""));
      while(std::getline(stream_ids,item,',')) {
        int bank=std::stoi(item);
        if(bank<0 || bank>=banks) throw std::runtime_error("invalid bank");
        sequence.push_back(bank);
      }
      if(sequence.empty() || repeats<1 || repeats%sequence.size() || warmup<0 ||
         (cache=="cold" && (warmup || repeats!=1)))
        throw std::runtime_error("invalid execution sequence");
    } else {
      for(int bank=0;bank<banks;++bank) sequence.push_back(bank);
    }
    int grid = workers ? std::min(workers, int(tiles.size())) : int(tiles.size());
    size_t a_count = size_t(m_total) * k * activation_banks;
    size_t b_count = size_t(n) * k * (alias ? 1 : rows.size()) * banks;
    if ((a_count + b_count + size_t(m_total) * n) * sizeof(BF) > device.totalGlobalMem / 2)
      throw std::runtime_error("fixture exceeds safe device allocation envelope");
    Device<BF> a(a_count), b(b_count), output(size_t(m_total)*n);
    Device<Expert> meta(groups.size());
    Device<TaskTile> task_map(tiles.size());
    Device<Witness> witnesses(trace ? tiles.size() : 0);
    Device<float> sums(tiles.size());
    Device<TmaDescriptor> a_maps(groups.size()*activation_banks), b_maps(groups.size()*banks);
    // Keep the fixed SASS, actual task list and A descriptors. Mask only
    // the output predicates for an isolated dependent K-step sweep.
    bool mask_output = get("--mask-output","0") == "1";
    if (mask_output) {
      if (mode != full) throw std::runtime_error("output control requires full mode");
      auto masked = groups;
      for (auto& e : masked) e.rows = 0;
      meta.upload(masked);
      CHECK(cudaMemset(output.ptr,0,size_t(m_total)*n*sizeof(BF)));
    } else {
      meta.upload(groups);
    }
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
#ifdef STORE_PROBES
    if (get("--layout","0")=="1") {
      auto ids=mma.get_slice(_0{}).partition_C(make_identity_tensor(make_shape(_128{},_64{})));
      auto t2r=make_tmem_copy(SM100_TMEM_LOAD_16dp256b2x{},mma.make_fragment_C(ids));
      for (int lane=0; lane<THREADS; ++lane) {
        auto coords=t2r.get_slice(lane).partition_D(ids);
        for (int i=0;i<size(coords);++i) std::cout<<cute::get<0>(coords(i))*BN+cute::get<1>(coords(i))<<" ";
        std::cout<<"\n";
      }
      return 0;
    }
#endif
    // Probe only. Share physical input rows without changing output indexing or SASS.
    const bool share_a = get("--shared-activation","0") == "1";
    const int streams = std::stoi(get("--activation-groups",share_a ? "1" : "0"));
    if (streams < 0 || streams > int(groups.size()) || (share_a && streams != 1))
      throw std::runtime_error("invalid activation group count");
    if (streams && *std::min_element(rows.begin(),rows.end()) != m_max)
      throw std::runtime_error("shared activation requires equal row counts");
    auto activation_offset = [&](size_t index) {
      if (!streams) return groups[index].output;
      const size_t src = get("--order","expert") == "interleaved"
          ? index % streams : index * streams / groups.size();
      return groups[src].output;
    };
    auto ta = atom_a(a.ptr,m_max);
    auto tb = atom_b(b.ptr);
    std::vector<TmaDescriptor> maps_a, maps_b;
    for(int ab=0;ab<activation_banks;++ab) for (size_t i=0;i<groups.size();++i) {
      auto e = groups[i];
      auto desc = atom_a(e.rows ? a.ptr + (size_t(ab)*m_total+activation_offset(i))*k : a.ptr,std::max(1,e.rows));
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
    auto launch=[&](int index) {
      int bank=sequence[index%sequence.size()];
      kernel<<<grid,THREADS,shared_bytes,stream>>>(ta,tb,mma,la,lb,a_maps.ptr+(index%activation_banks)*groups.size(),b_maps.ptr,meta.ptr,groups.size(),
        task_map.ptr,output.ptr,trace ? witnesses.ptr : nullptr,sums.ptr,tiles.size(),
        n,k,m_max,bank,mode,preindexed,!workers);
      CHECK(cudaGetLastError());
    };
    bool cold = cache == "cold" || (sequence_probe && !warmup);
    size_t eviction_count = cold ? size_t(device.l2CacheSize)*3/sizeof(uint4) : 0;
    Device<uint4> evict_buffer(eviction_count);
    Device<uint32_t> evict_sink(cold ? 2048*256 : 0);
    if(cold) CHECK(cudaMemset(evict_buffer.ptr,13,eviction_count*sizeof(uint4)));
    auto prepare=[&] { if(cold) evict<<<2048,256,0,stream>>>(evict_buffer.ptr,eviction_count,evict_sink.ptr); };
    auto prelude=[&] {
      prepare();
      for(int i=0;i<warmup*repeats;++i) launch(i%repeats);
    };
    for(int i=0;i<5;++i) { prepare(); launch(0); }
    CHECK(cudaStreamSynchronize(stream));
    std::vector<double> times;
    if (counter) {
      // Rebuild the uninstrumented prefix before profiling each node. A replay
      // of a profiled kernel must not determine the next node's cache state.
      const int nodes = get("--all-nodes", "0") == "1" ? repeats : 1;
      for (int node=0; node<nodes; ++node) {
        prelude();
        for (int j=0; j<node; ++j) launch(j);
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaProfilerStart());
        launch(node);
        CHECK(cudaStreamSynchronize(stream));
        CHECK(cudaProfilerStop());
      }
    } else {
      cudaEvent_t start, stop;
      CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
      cudaGraph_t graph; cudaGraphExec_t executable;
      CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
      prelude();
      CHECK(cudaEventRecordWithFlags(start,stream,cudaEventRecordExternal));
      for(int j=0;j<repeats;++j) launch(j);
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
    // Verification launches below would overwrite the timed graph's final visit.
    std::vector<Witness> events(trace ? tiles.size() : 0);
    if (trace)
      CHECK(cudaMemcpy(events.data(), witnesses.ptr, events.size()*sizeof(Witness), cudaMemcpyDeviceToHost));
    bool correct=true;
#ifdef STORE_PROBES
    if (mode>=scatter_store) {
      std::vector<BF> host(size_t(m_total)*n);
      CHECK(cudaMemcpy(host.data(),output.ptr,host.size()*sizeof(BF),cudaMemcpyDeviceToHost));
      for (auto x:host) if (float(x)!=(k+BK-1)/BK) correct=false;
    } else {
      std::vector<float> host(tiles.size());
      CHECK(cudaMemcpy(host.data(),sums.ptr,host.size()*sizeof(float),cudaMemcpyDeviceToHost));
      for (auto x:host) if (x!=(k+BK-1)/BK) correct=false;
    }
#endif
    if (mask_output) {
      std::vector<BF> host(size_t(m_total)*n);
      CHECK(cudaMemcpy(host.data(),output.ptr,host.size()*sizeof(BF),cudaMemcpyDeviceToHost));
      for (auto x : host) if (float(x) != 0) correct = false;
    }
    if(mode==full && !mask_output) for(int j=0;j<(sequence_probe ? repeats : 1);++j) {
      launch(j); CHECK(cudaStreamSynchronize(stream));
      for(size_t i=0;i<groups.size();++i) {
        auto e=groups[i];
        if(!e.rows) continue;
        for(int row : {0,e.rows/2,e.rows-1}) for(int col : {0,n-1}) {
          float expected=0;
          for(int p=0;p<k;++p)
            expected+=input_value((size_t(j%activation_banks)*m_total+activation_offset(i)+row)*k+p,11)
                     *input_value(((size_t(sequence[j%sequence.size()])*(alias ? 1 : groups.size())+e.weight)*n+col)*k+p,29);
          BF actual;
          CHECK(cudaMemcpy(&actual,output.ptr+size_t(e.output+row)*n+col,sizeof(BF),cudaMemcpyDeviceToHost));
          if (std::abs(float(actual)-float(BF(expected)))>.002f*(1+std::abs(expected))) correct=false;
        }
      }
    }
#ifdef RESOURCE_PROBES
    if (mode == mma_only || mode == mma_burst) {
      float actual;
      CHECK(cudaMemcpy(&actual,sums.ptr,sizeof(float),cudaMemcpyDeviceToHost));
      correct = actual == ((k+BK-1)/BK) * (mode == mma_burst ? 4 : 1);
    }
#endif
    std::cout << "{\"correct\":"<<(correct?"true":"false")<<",\"tiles\":"<<tiles.size()
      <<",\"workers\":"<<grid<<",\"sm_count\":"<<device.multiProcessorCount<<",\"l2_bytes\":"<<device.l2CacheSize
      <<",\"smem_bytes\":"<<shared_bytes<<",\"registers\":"<<info.numRegs<<",\"resident_ctas\":"<<occupancy<<",\"samples_us\":[";
    for(size_t i=0;i<times.size();++i) std::cout<<(i?",":"")<<times[i];
    std::cout<<"]";
    if(trace) {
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
