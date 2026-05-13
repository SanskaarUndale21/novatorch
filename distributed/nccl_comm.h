#pragma once
/*
 * Multi-GPU distributed training via NCCL.
 * Requires NCCL to be installed and TITANCORE_NCCL defined.
 */
#include <vector>
#include <memory>
#include <stdexcept>
#include <string>
#include "../core/tensor.h"
#include "../core/device.h"

#ifdef TITANCORE_NCCL
#include <nccl.h>

#define NCCL_CHECK(call)                                                        \
    do {                                                                         \
        ncclResult_t r = (call);                                                 \
        if (r != ncclSuccess)                                                    \
            throw std::runtime_error(std::string("NCCL error: ")                \
                + ncclGetErrorString(r));                                        \
    } while(0)

#endif

namespace titancore {
namespace distributed {

struct DistConfig {
    int world_size = 1;
    int rank       = 0;
    std::string backend = "nccl";
};

// -----------------------------------------------------------------------
// Process Group (wraps NCCL communicator)
// -----------------------------------------------------------------------
class ProcessGroup {
public:
    ProcessGroup(int world_size, int rank, int device_id)
        : world_size_(world_size), rank_(rank), device_id_(device_id)
    {
#ifdef TITANCORE_NCCL
        CUDA_CHECK(cudaSetDevice(device_id));

        // Generate unique ID on rank 0, broadcast to all
        if (rank == 0) {
            NCCL_CHECK(ncclGetUniqueId(&id_));
        }
        // In practice, the unique ID is broadcast via MPI or socket
        // Here we assume single-machine multi-GPU (shared memory)

        NCCL_CHECK(ncclCommInitRank(&comm_, world_size, id_, rank));
#else
        if (world_size > 1)
            throw std::runtime_error("Built without NCCL - multi-GPU not supported");
#endif
    }

    ~ProcessGroup() {
#ifdef TITANCORE_NCCL
        if (comm_) ncclCommDestroy(comm_);
#endif
    }

    // All-reduce: sum gradients across all GPUs
    void all_reduce(Tensor& tensor, const std::string& op = "sum",
                    cudaStream_t stream = 0) {
#ifdef TITANCORE_NCCL
        CUDA_CHECK(cudaSetDevice(device_id_));
        size_t count = tensor.numel();
        ncclDataType_t dtype = ncclFloat;
        if (tensor.dtype() == DType::Float16) dtype = ncclHalf;
        else if (tensor.dtype() == DType::Int32) dtype = ncclInt;

        ncclRedOp_t reduce_op = ncclSum;
        if (op == "max") reduce_op = ncclMax;
        if (op == "min") reduce_op = ncclMin;

        NCCL_CHECK(ncclAllReduce(
            tensor.data_ptr(), tensor.data_ptr(),
            count, dtype, reduce_op, comm_, stream));
#endif
    }

    // Broadcast: send tensor from root to all GPUs
    void broadcast(Tensor& tensor, int root = 0, cudaStream_t stream = 0) {
#ifdef TITANCORE_NCCL
        CUDA_CHECK(cudaSetDevice(device_id_));
        NCCL_CHECK(ncclBcast(
            tensor.data_ptr(), tensor.numel(), ncclFloat,
            root, comm_, stream));
#endif
    }

    // All-gather: gather tensors from all GPUs
    Tensor all_gather(const Tensor& local, cudaStream_t stream = 0) {
#ifdef TITANCORE_NCCL
        auto out = Tensor::empty({world_size_ * local.numel()},
                                  local.dtype(), local.device());
        NCCL_CHECK(ncclAllGather(
            local.data_ptr(), out.data_ptr(), local.numel(),
            ncclFloat, comm_, stream));
        return out;
#else
        return local;
#endif
    }

    // Reduce-scatter
    Tensor reduce_scatter(const Tensor& input, cudaStream_t stream = 0) {
#ifdef TITANCORE_NCCL
        int64_t out_n = input.numel() / world_size_;
        auto out = Tensor::empty({out_n}, input.dtype(), input.device());
        NCCL_CHECK(ncclReduceScatter(
            input.data_ptr(), out.data_ptr(), out_n,
            ncclFloat, ncclSum, comm_, stream));
        return out;
#else
        return input;
#endif
    }

    // Synchronize all GPUs
    void barrier() {
#ifdef TITANCORE_NCCL
        // Use an all-reduce of a dummy tensor as barrier
        auto dummy = Tensor::zeros({1}, DType::Float32, Device::cuda(device_id_));
        all_reduce(dummy);
        CUDA_CHECK(cudaStreamSynchronize(0));
#endif
    }

    int world_size() const { return world_size_; }
    int rank()       const { return rank_; }
    int device()     const { return device_id_; }

private:
    int world_size_, rank_, device_id_;
#ifdef TITANCORE_NCCL
    ncclUniqueId id_{};
    ncclComm_t   comm_ = nullptr;
#endif
};

// -----------------------------------------------------------------------
// Data Parallel Wrapper
// Replicates model across GPUs, averages gradients after each step.
// -----------------------------------------------------------------------
class DataParallel {
public:
    DataParallel(nn::Module& module, std::vector<int> device_ids)
        : module_(module), device_ids_(device_ids)
    {
        if (device_ids.empty()) throw std::runtime_error("No devices specified");

        // Create process groups for each GPU
        for (int i = 0; i < (int)device_ids.size(); ++i) {
            groups_.push_back(std::make_unique<ProcessGroup>(
                device_ids.size(), i, device_ids[i]));
        }
    }

    // Forward pass: scatter input, run on each GPU, gather outputs
    Tensor forward(const Tensor& input) {
        int B = input.size(0);
        int n_gpus = static_cast<int>(device_ids_.size());

        // For single GPU, just run directly
        if (n_gpus == 1) return module_.forward(input);

        // Scatter input across GPUs
        int chunk = (B + n_gpus - 1) / n_gpus;
        std::vector<Tensor> outputs;

        for (int i = 0; i < n_gpus; ++i) {
            int start = i * chunk;
            int end   = std::min(start + chunk, B);
            if (start >= B) break;

            // Slice and move to GPU i
            auto chunk_input = input.slice(0, start, end)
                                    .to(Device::cuda(device_ids_[i]));
            outputs.push_back(module_.forward(chunk_input));
        }

        // Gather outputs to GPU 0
        for (auto& o : outputs)
            if (o.device().index != 0)
                o = o.to(Device::cuda(0));

        return Tensor::cat(outputs, 0);
    }

    // Average gradients across all GPUs
    void sync_gradients() {
        auto params = module_.parameters();
        for (auto& p_ref : params) {
            auto& p = p_ref.get();
            if (!p.has_grad()) continue;
            auto& g = *p.impl()->grad;
            for (auto& grp : groups_) {
                grp->all_reduce(g, "sum");
            }
            // Average
            g *= (1.f / groups_.size());
        }
    }

private:
    nn::Module& module_;
    std::vector<int> device_ids_;
    std::vector<std::unique_ptr<ProcessGroup>> groups_;
};

} // namespace distributed
} // namespace titancore
