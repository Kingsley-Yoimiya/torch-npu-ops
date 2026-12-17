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

#include <gtest/gtest.h>
#include <torch/torch.h>

#include <cstdint>
#include <limits>
#include <tuple>

#include "kernel_registry.h"
#include "test/test_utils.h"
#include "tests/npu_test_environment.h"
#include "torch_api/triton_ops_api.h"

namespace xllm::kernel::npu {
namespace {

torch::Tensor offset_copy(const torch::Tensor& cpu, int64_t offset) {
  auto storage =
      torch::empty({cpu.numel() + offset}, cpu.options().device("npu"));
  auto view = storage.narrow(0, offset, cpu.numel()).view(cpu.sizes());
  view.copy_(cpu);
  return view;
}

// A zero layer parameter denotes a vector mapping, distinct from [1, B].
using Shape = std::tuple<int64_t, int64_t, int64_t, int64_t>;
class DenseBlockTableTest : public ::testing::TestWithParam<Shape> {};

TEST_P(DenseBlockTableTest, MatchesCpuWithOffsetViews) {
  const auto [rows, columns, layers, blocks] = GetParam();
  const auto options = torch::TensorOptions().dtype(torch::kInt32);
  auto logical =
      torch::arange(rows * columns, options).reshape({rows, columns});
  logical = logical.remainder(blocks);
  if (logical.numel() > 0) {
    logical[0][0] = std::numeric_limits<int32_t>::min();
    logical[rows - 1][columns - 1] = blocks - 1;
  }
  auto mapping = torch::arange((layers == 0 ? 1 : layers) * blocks, options);
  mapping[0] = std::numeric_limits<int32_t>::max();
  if (layers != 0) {
    mapping = mapping.view({layers, blocks});
  }
  const auto expected = mapping
                            .index({torch::indexing::Ellipsis,
                                    logical.clamp_min(0).to(torch::kInt64)})
                            .masked_fill(logical < 0, -1);
  auto x = offset_copy(logical, 1);
  auto m = offset_copy(mapping, 3);
  const auto first = npu_dense_block_table(x, m);
  EXPECT_EQ(first.device(), x.device());
  EXPECT_EQ(first.scalar_type(), torch::kInt32);
  EXPECT_TRUE(first.is_contiguous());
  EXPECT_TRUE(torch::equal(first.cpu(), expected));
  EXPECT_TRUE(torch::equal(x.cpu(), logical));
  EXPECT_TRUE(torch::equal(m.cpu(), mapping));
  if (first.numel() == 0) {
    return;
  }
  EXPECT_NE(first.data_ptr(), x.data_ptr());
  EXPECT_NE(first.data_ptr(), m.data_ptr());
  x.fill_(0);
  m.fill_(42);
  const auto second = npu_dense_block_table(x, m);
  EXPECT_NE(second.data_ptr(), first.data_ptr());
  EXPECT_TRUE(torch::equal(second.cpu(), torch::full_like(expected, 42)));
  EXPECT_TRUE(torch::equal(first.cpu(), expected));
}

INSTANTIATE_TEST_SUITE_P(DenseShapes,
                         DenseBlockTableTest,
                         ::testing::Values(Shape{0, 3, 2, 31},
                                           Shape{3, 0, 0, 31},
                                           Shape{1, 9, 0, 3},
                                           Shape{3, 257, 1, 257},
                                           Shape{7, 33, 3, 129},
                                           Shape{8, 64, 8, 1024},
                                           Shape{32, 255, 4, 1021},
                                           Shape{32, 256, 4, 1021},
                                           Shape{1, 32767, 0, 4096},
                                           Shape{1, 32768, 1, 4097},
                                           Shape{1, 32769, 0, 4097},
                                           Shape{64, 256, 32, 4096}));

TEST(DenseBlockTable, RegistersAotKernel) {
  ASSERT_TRUE(KernelBinaryExists("dense_block_table_kernel.npubin"));
  ASSERT_TRUE(KernelBinaryExists("dense_block_table_kernel.json"));
  const auto options =
      torch::TensorOptions().dtype(torch::kInt32).device("npu");
  const auto x = torch::zeros({1, 1}, options);
  const auto m = torch::full({1}, 17, options);
  EXPECT_EQ(npu_dense_block_table(x, m).item<int32_t>(), 17);
  EXPECT_TRUE(KernelRegistry::get_instance().is_kernel_registered(
      "dense_block_table_kernel"));
}

TEST(DenseBlockTable, RejectsInvalidMetadata) {
  const auto options =
      torch::TensorOptions().dtype(torch::kInt32).device("npu");
  const auto x = torch::zeros({2, 3}, options);
  const auto m = torch::ones({2, 4}, options);
  EXPECT_THROW(npu_dense_block_table(x.cpu(), m), c10::Error);
  EXPECT_THROW(npu_dense_block_table(x, m.to(torch::kInt64)), c10::Error);
  EXPECT_THROW(npu_dense_block_table(x.t(), m), c10::Error);
  EXPECT_THROW(npu_dense_block_table(x.flatten(), m), c10::Error);
  EXPECT_THROW(npu_dense_block_table(x, m.unsqueeze(0)), c10::Error);
  EXPECT_THROW(npu_dense_block_table(x, m.narrow(0, 0, 0)), c10::Error);
  EXPECT_THROW(npu_dense_block_table(x, m.narrow(1, 0, 0)), c10::Error);
}

}  // namespace
}  // namespace xllm::kernel::npu

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  xllm::testing::init_npu_test_runtime();
  const int result = RUN_ALL_TESTS();
  xllm::kernel::npu::KernelRegistry::get_instance().cleanup();
  return result;
}
