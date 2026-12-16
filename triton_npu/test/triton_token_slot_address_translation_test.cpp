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

#include <glog/logging.h>
#include <gtest/gtest.h>
#include <torch/torch.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

#include <tuple>
#include <vector>

#include "kernel_registry.h"
#include "test/test_utils.h"
#include "tests/npu_test_environment.h"
#include "torch_api/triton_ops_api.h"

namespace xllm::kernel::npu {

namespace {

constexpr int32_t kDeviceId = 0;

torch::Tensor reference(const torch::Tensor& slots,
                        const torch::Tensor& mapping,
                        int64_t block_size) {
  const int64_t blocks = mapping.size(-1);
  const int64_t layers = mapping.dim() == 1 ? 1 : mapping.size(0);
  const auto table = mapping.reshape({layers, blocks});
  const auto flat = slots.reshape({-1});
  const auto logical = torch::where(flat < 0,
                                    torch::zeros_like(flat),
                                    flat / block_size);
  auto out = table.index_select(1, logical.to(torch::kInt64));
  out = out * block_size + (torch::where(flat < 0, torch::zeros_like(flat), flat) % block_size)
                                   .reshape({1, -1});
  out.masked_fill_(flat.reshape({1, -1}) < 0, -1);
  return mapping.dim() == 1 ? out.reshape({slots.numel()}) : out;
}

}  // namespace

class TritonTokenSlotTest : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, int64_t>> {
 protected:
  static bool npu_initialized_;

  static void SetUpTestSuite() {
    try {
      torch::zeros({1}, torch::TensorOptions().device("npu:0"));
      auto& reg = KernelRegistry::get_instance();
      npu_initialized_ =
          reg.register_kernel("token_slot_translate_kernel",
                              GetKernelBinaryPath("token_slot_translate_kernel.npubin")) &&
          reg.register_kernel("token_slot_indices_kernel",
                              GetKernelBinaryPath("token_slot_indices_kernel.npubin"));
    } catch (...) {
      npu_initialized_ = false;
    }
  }

  static void TearDownTestSuite() {
    if (npu_initialized_) {
      KernelRegistry::get_instance().cleanup();
    }
  }
};

bool TritonTokenSlotTest::npu_initialized_ = false;

TEST_P(TritonTokenSlotTest, MatchesCpuReference) {
  if (!npu_initialized_) {
    GTEST_SKIP() << "NPU device not available";
  }
  const auto [tokens, layers, block_size] = GetParam();
  const auto device = at::Device("npu:" + std::to_string(kDeviceId));
  const int64_t blocks = 64;

  auto slot_cpu = (torch::randint(-3, blocks, {tokens},
                                  torch::TensorOptions().dtype(torch::kInt32)) % blocks).to(torch::kInt32);
  auto mapping_cpu = torch::randint(0, blocks, {layers, blocks},
                                    torch::TensorOptions().dtype(torch::kInt32));
  auto expected = reference(slot_cpu, mapping_cpu, block_size);

  auto slots = slot_cpu.to(device).contiguous();
  auto mapping = mapping_cpu.to(device).contiguous();
  auto actual = npu_token_slot_address_translation(slots, mapping, block_size);

  auto npu_stream = c10_npu::getCurrentNPUStream(kDeviceId);
  aclrtSynchronizeStream(npu_stream.stream());

  EXPECT_TRUE(torch::equal(actual.cpu(), expected));
}

INSTANTIATE_TEST_SUITE_P(
    TokenSlotCases,
    TritonTokenSlotTest,
    ::testing::Values(std::make_tuple(64, 1, 4),
                      std::make_tuple(64, 2, 16),
                      std::make_tuple(1024, 4, 32),
                      std::make_tuple(257, 3, 17)));

}  // namespace xllm::kernel::npu

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  xllm::testing::init_npu_test_runtime();

  bool npu_available = false;
  const std::string device_str = "npu:" + std::to_string(xllm::kernel::npu::kDeviceId);
  try {
    auto test_tensor = torch::zeros({1}, torch::TensorOptions().device(device_str));
    (void)test_tensor;
    npu_available = true;
  } catch (...) {
    npu_available = false;
  }
  if (!npu_available) {
    LOG(WARNING) << "NPU device not available, skipping all tests.";
    return 0;
  }
  return RUN_ALL_TESTS();
}
