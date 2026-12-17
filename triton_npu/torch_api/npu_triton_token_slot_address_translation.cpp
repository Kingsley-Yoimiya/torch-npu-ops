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

#include "operation_factory.h"
#include "triton_ops_api.h"

#include <torch_npu/csrc/core/npu/NPUFormat.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <limits>
#include <vector>

namespace xllm::kernel::npu {
namespace {

constexpr int64_t kBlock = 1024;
constexpr int64_t kLargeElements = 32768;
constexpr int64_t kInt32Max = std::numeric_limits<int32_t>::max();

void validate_tensor(const torch::Tensor& tensor, const char* name) {
  TORCH_CHECK(tensor.defined(), name, " must be defined");
  TORCH_CHECK(tensor.device().type() == c10::DeviceType::PrivateUse1,
              name,
              " must be on NPU");
  TORCH_CHECK(tensor.scalar_type() == torch::kInt32, name, " must be int32");
  TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
  const aclFormat format =
      static_cast<aclFormat>(at_npu::native::get_npu_format(tensor));
  TORCH_CHECK(format == ACL_FORMAT_ND, name, " must use ND storage format");
}

int32_t cdiv(int64_t a, int64_t b) {
  return static_cast<int32_t>((a + b - 1) / b);
}

int32_t log2_of(int64_t value) {
  int32_t shift = 0;
  while ((int64_t{1} << shift) < value) {
    ++shift;
  }
  return shift;
}

}  // namespace

torch::Tensor npu_token_slot_address_translation(const torch::Tensor& slots,
                                                 const torch::Tensor& mapping,
                                                 int64_t block_size) {
  validate_tensor(slots, "slots");
  validate_tensor(mapping, "mapping");
  TORCH_CHECK(slots.device() == mapping.device(),
              "slots and mapping must share a device");
  TORCH_CHECK(slots.dim() == 1, "slots must be 1-D");
  TORCH_CHECK(mapping.dim() == 1 || mapping.dim() == 2,
              "mapping must be [B] or [L, B]");
  TORCH_CHECK(block_size >= 1 && block_size <= kInt32Max,
              "block_size must be in [1, INT32_MAX]");

  const int64_t blocks = mapping.size(-1);
  TORCH_CHECK(blocks >= 1, "mapping must have at least one block");
  const int64_t layers = mapping.dim() == 1 ? 1 : mapping.size(0);
  TORCH_CHECK(layers >= 1, "layer count must be at least 1");
  const int64_t tokens = slots.numel();
  TORCH_CHECK(tokens <= kInt32Max, "slots must be int32-indexable");
  TORCH_CHECK(mapping.numel() <= kInt32Max, "mapping must be int32-indexable");
  TORCH_CHECK(tokens * layers <= kInt32Max, "output must be int32-indexable");

  const bool single = mapping.dim() == 1;
  const bool power_of_two = (block_size & (block_size - 1)) == 0;
  const auto table = mapping.reshape({layers, blocks});

  c10_npu::NPUGuard guard(slots.device());
  rtStream_t stream =
      static_cast<rtStream_t>(c10_npu::getCurrentNPUStream().stream());

  if (!power_of_two) {
    // Exact path for every size: INT64 division and remainder.
    const auto flat = slots.to(torch::kInt64);
    const auto safe = flat.clamp_min(0);
    auto output = table.index_select(1, safe / block_size) * block_size;
    output = output + (safe % block_size).reshape({1, -1});
    output = torch::where(flat.reshape({1, -1}) < 0, -1, output).to(torch::kInt32);
    return single ? output.reshape({tokens}) : output;
  }

  const int32_t shift = log2_of(block_size);
  if (tokens * layers >= kLargeElements) {
    auto indices = torch::empty({tokens}, slots.options().dtype(torch::kInt64));
    auto& op = OperationFactory::instance().token_slot_indices();
    auto ret = op.execute(
        stream, cdiv(tokens, kBlock), 1, 1, [&](ArgsBuilder& ab) {
          ab.constructArgs(slots.data_ptr(),
                           indices.data_ptr(),
                           static_cast<int32_t>(tokens),
                           shift);
        });
    TORCH_CHECK(ret == RT_ERROR_NONE, "token_slot_indices_kernel launch failed");
    auto output = table.index_select(1, indices);
    output.mul_(block_size).add_(
        torch::bitwise_and(slots, block_size - 1).reshape({1, -1}));
    output.masked_fill_(slots.reshape({1, -1}) < 0, -1);
    return single ? output.reshape({tokens}) : output;
  }

  auto output = torch::empty(
      single ? std::vector<int64_t>{tokens} : std::vector<int64_t>{layers, tokens},
      slots.options());
  auto& op = OperationFactory::instance().token_slot_translate();
  auto ret = op.execute(
      stream, cdiv(tokens, kBlock), layers, 1, [&](ArgsBuilder& ab) {
        ab.constructArgs(slots.data_ptr(),
                         mapping.data_ptr(),
                         output.data_ptr(),
                         static_cast<int32_t>(tokens),
                         static_cast<int32_t>(blocks),
                         static_cast<int32_t>(block_size),
                         shift);
      });
  TORCH_CHECK(ret == RT_ERROR_NONE, "token_slot_translate_kernel launch failed");
  return output;
}

}  // namespace xllm::kernel::npu