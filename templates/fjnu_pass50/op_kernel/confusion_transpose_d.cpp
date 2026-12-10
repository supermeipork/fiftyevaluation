/*!
 * \file confusion_transpose_d.cpp
 * \brief ConfusionTransposeD 算子 kernel 入口
 *
 * 纯搬运算子：dtype 只影响元素字节数，tiling 里已给出 elemSize，
 * 核内按 elemSize 选择 1/2/4/8 字节的无符号整型作为搬运单元，
 * 这样同一个 kernel 二进制可以覆盖 def.cpp 声明的全部 11 种 dtype。
 */

#include "confusion_transpose_d.h"

enum class ConfusionTransposeDTilingKey : uint32_t
{
    TILING_KEY_CONFUSIONTRANSPOSED_MODE_0 = 0,
    TILING_KEY_CONFUSIONTRANSPOSED_MODE_1 = 1,
};

namespace NsConfusionTransposeD {

template <typename T>
__aicore__ inline void RunConfusionTransposeD(GM_ADDR x, GM_ADDR y,
                                             const ConfusionTransposeDTilingData* tilingData)
{
    ConfusionTransposeD<T> op;
    op.Init(x, y, tilingData);
    op.Process();
}

__aicore__ inline void DispatchConfusionTransposeD(GM_ADDR x, GM_ADDR y,
                                                   const ConfusionTransposeDTilingData* tilingData)
{
    const int64_t elemSize = tilingData->elemSize;
    if (elemSize == 2) {
        RunConfusionTransposeD<uint16_t>(x, y, tilingData);
    } else if (elemSize == 4) {
        RunConfusionTransposeD<uint32_t>(x, y, tilingData);
    } else if (elemSize == 8) {
        RunConfusionTransposeD<uint64_t>(x, y, tilingData);
    } else {
        RunConfusionTransposeD<uint8_t>(x, y, tilingData);
    }
}

} // namespace NsConfusionTransposeD

template <uint32_t schMode>
__global__ __aicore__ void confusion_transpose_d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ConfusionTransposeDTilingData);
    GET_TILING_DATA_WITH_STRUCT(ConfusionTransposeDTilingData, tilingData, tiling);
    if constexpr (schMode == static_cast<uint32_t>(ConfusionTransposeDTilingKey::TILING_KEY_CONFUSIONTRANSPOSED_MODE_0) ||
                  schMode == static_cast<uint32_t>(ConfusionTransposeDTilingKey::TILING_KEY_CONFUSIONTRANSPOSED_MODE_1)) {
        NsConfusionTransposeD::DispatchConfusionTransposeD(x, y, &tilingData);
    }
    (void)workspace;
}
