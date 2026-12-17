/* Copyright 2026 The xLLM Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://github.com/jd-opensource/xllm/blob/main/LICENSE
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <cstdint>
#include <limits>

#include "operation_factory.h"
#include "triton_ops_api.h"

namespace xllm::kernel::npu {
namespace {

// The tile width is baked into the AOT binary by dense_block_table.py.
constexpr int32_t kTile = 1024;
constexpr int64_t kGatherElements = 32768;
constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

void validate_tensor(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.defined(), name, " must be defined");
  TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
              name,
              " must be on NPU");
  TORCH_CHECK(tensor.scalar_type() == torch::kInt32, name, " must be int32");
  TORCH_CHECK(tensor.layout() == torch::kStrided && tensor.is_contiguous(),
              name,
              " must be contiguous");
  TORCH_CHECK(at_npu::native::get_npu_format(tensor) == ACL_FORMAT_ND,
              name,
              " must use ND storage");
  TORCH_CHECK(tensor.numel() <= kInt32Max, name, " exceeds int32 indexing");
}

}  // namespace

torch::Tensor npu_dense_block_table(const torch::Tensor& x,
                                    const torch::Tensor& mapping) {
  validate_tensor(x, "X");
  validate_tensor(mapping, "M");
  TORCH_CHECK(x.device() == mapping.device(), "X and M must share an NPU");
  TORCH_CHECK(x.dim() == 2, "X must have shape [R, C]");
  TORCH_CHECK((mapping.dim() == 1 || mapping.dim() == 2) && mapping.numel() > 0,
              "M must have shape [B] or [L, B] with positive dimensions");

  const int64_t layers = mapping.dim() == 1 ? 1 : mapping.size(0);
  const int64_t blocks = mapping.size(-1);
  const int64_t numel = x.numel();
  TORCH_CHECK(numel * layers <= kInt32Max, "output exceeds int32 indexing");
  auto shape = x.sizes().vec();
  if (mapping.dim() == 2) {
    shape.insert(shape.begin(), layers);
  }

  c10_npu::NPUGuard guard(x.device());
  if (numel == 0) {
    return torch::empty(shape, x.options());
  }
  if (numel * layers >= kGatherElements) {
    // Bound gather indices on device without a host synchronization.
    const auto flat = x.reshape({-1});
    const auto valid = (flat >= 0) & (flat < blocks);
    const auto indices = torch::where(valid, flat, 0).to(torch::kInt64);
    auto output = mapping.reshape({layers, blocks}).index_select(1, indices);
    output.masked_fill_(valid.logical_not().reshape({1, -1}), -1);
    return output.reshape(shape);
  }

  auto output = torch::empty(shape, x.options());
  auto& op = OperationFactory::instance().dense_block_table();
  const rtStream_t stream = c10_npu::getCurrentNPUStream().stream();
  const int32_t tiles = static_cast<int32_t>((numel + kTile - 1) / kTile);
  const rtError_t status = op.execute(
      stream, tiles, static_cast<int32_t>(layers), 1, [&](ArgsBuilder& args) {
        args.constructArgs(x.data_ptr(),
                           mapping.data_ptr(),
                           output.data_ptr(),
                           static_cast<int32_t>(numel),
                           static_cast<int32_t>(blocks));
      });
  TORCH_CHECK(status == RT_ERROR_NONE,
              "dense_block_table_kernel launch failed: ",
              status);
  return output;
}

}  // namespace xllm::kernel::npu
