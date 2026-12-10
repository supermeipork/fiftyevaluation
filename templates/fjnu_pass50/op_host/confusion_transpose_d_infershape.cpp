/*!
 * \file confusion_transpose_d_infershape.cpp
 * \brief ConfusionTransposeD 算子形状推导实现
 *
 * 语义（与 samples/reference.py 等价）：
 *   transpose_first == true  : y = reshape(permute(x, perm), shape)
 *   transpose_first == false : y = permute(reshape(x, shape), perm)
 * 因此：
 *   transpose_first == true  -> y.shape = shape 属性（支持 -1）
 *   transpose_first == false -> y.shape = shape 属性按 perm 置换（y[t] = shape[perm[t]]）
 */

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

#if defined(__has_include)
#if __has_include("exe_graph/runtime/continuous_vector.h")
#include "exe_graph/runtime/continuous_vector.h"
#endif
#endif

using namespace ge;

namespace ops {

namespace {

constexpr size_t INFER_MAX_RANK_NUM = 8U;
constexpr int64_t INFER_ATTR_IDX_PERM = 0;
constexpr int64_t INFER_ATTR_IDX_SHAPE = 1;
constexpr int64_t INFER_ATTR_IDX_TRANSPOSE_FIRST = 2;

// ListInt 属性在 runtime 下以 ContinuousVector 形式存储，元素为 int64_t。
inline const int64_t* GetListIntData(const gert::ContinuousVector* vec)
{
    if (vec == nullptr) {
        return nullptr;
    }
    gert::ContinuousVector* v = const_cast<gert::ContinuousVector*>(vec);
    return reinterpret_cast<const int64_t*>(v->GetData());
}

} // namespace

static ge::graphStatus InferShapeConfusionTransposeD(gert::InferShapeContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    gert::RuntimeAttrs* attrs = const_cast<gert::RuntimeAttrs*>(context->GetAttrs());
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::ContinuousVector* permVec = attrs->GetAttrPointer<gert::ContinuousVector>(INFER_ATTR_IDX_PERM);
    const gert::ContinuousVector* shapeVec = attrs->GetAttrPointer<gert::ContinuousVector>(INFER_ATTR_IDX_SHAPE);
    if (permVec == nullptr || shapeVec == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const int64_t* permData = GetListIntData(permVec);
    const int64_t* shapeData = GetListIntData(shapeVec);
    if (permData == nullptr || shapeData == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const bool* transposeFirstPtr = attrs->GetAttrPointer<bool>(INFER_ATTR_IDX_TRANSPOSE_FIRST);
    const bool transposeFirst = (transposeFirstPtr == nullptr) ? true : (*transposeFirstPtr);

    const int64_t permRank = static_cast<int64_t>(permVec->GetSize());
    const int64_t shapeRank = static_cast<int64_t>(shapeVec->GetSize());
    if (permRank < 1 || permRank > static_cast<int64_t>(INFER_MAX_RANK_NUM) ||
        shapeRank < 0 || shapeRank > static_cast<int64_t>(INFER_MAX_RANK_NUM)) {
        return ge::GRAPH_FAILED;
    }

    const int64_t inRank = static_cast<int64_t>(inputShape->GetDimNum());
    if (inRank > static_cast<int64_t>(INFER_MAX_RANK_NUM)) {
        return ge::GRAPH_FAILED;
    }

    // 输入元素总数，用于解析 shape 属性里的 -1。
    int64_t inputNum = 1;
    for (int64_t i = 0; i < inRank; ++i) {
        const int64_t d = inputShape->GetDim(static_cast<size_t>(i));
        if (d < 0) {
            return ge::GRAPH_FAILED; // 不支持动态 shape
        }
        inputNum *= d;
    }

    // 解析 shape 属性（reshape 目标），-1 表示由元素总数反推。
    int64_t targetDim[INFER_MAX_RANK_NUM];
    for (int64_t i = 0; i < shapeRank; ++i) {
        targetDim[i] = shapeData[i];
    }
    int64_t minusIndex = -1;
    int64_t knownProd = 1;
    for (int64_t i = 0; i < shapeRank; ++i) {
        if (targetDim[i] < 0) {
            if (targetDim[i] != -1 || minusIndex >= 0) {
                return ge::GRAPH_FAILED;
            }
            minusIndex = i;
        } else {
            knownProd *= targetDim[i];
        }
    }
    if (minusIndex >= 0) {
        if (knownProd <= 0 || inputNum % knownProd != 0) {
            return ge::GRAPH_FAILED;
        }
        targetDim[minusIndex] = inputNum / knownProd;
    }

    int64_t outDim[INFER_MAX_RANK_NUM];
    int64_t outRank = 0;

    if (transposeFirst) {
        // reshape(permute(x, perm), shape) 的输出就是 shape 属性。
        if (shapeRank < 1 || permRank != inRank) {
            return ge::GRAPH_FAILED;
        }
        outRank = shapeRank;
        for (int64_t i = 0; i < outRank; ++i) {
            outDim[i] = targetDim[i];
        }
    } else {
        // permute(reshape(x, shape), perm) 的输出：out[t] = shape[perm[t]]，perm 可含负数。
        if (permRank != shapeRank) {
            return ge::GRAPH_FAILED;
        }
        outRank = permRank;
        for (int64_t t = 0; t < permRank; ++t) {
            int64_t p = permData[t];
            if (p < 0) {
                p += permRank;
            }
            if (p < 0 || p >= permRank) {
                return ge::GRAPH_FAILED;
            }
            outDim[t] = targetDim[p];
        }
    }

    if (outRank < 1 || outRank > static_cast<int64_t>(INFER_MAX_RANK_NUM)) {
        return ge::GRAPH_FAILED;
    }
    int64_t outNum = 1;
    for (int64_t i = 0; i < outRank; ++i) {
        if (outDim[i] < 0) {
            return ge::GRAPH_FAILED;
        }
        outNum *= outDim[i];
    }
    if (outNum != inputNum) {
        return ge::GRAPH_FAILED;
    }

    outputShape->SetDimNum(static_cast<size_t>(outRank));
    for (int64_t i = 0; i < outRank; ++i) {
        outputShape->SetDim(static_cast<size_t>(i), outDim[i]);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ConfusionTransposeD).InferShape(InferShapeConfusionTransposeD);

} // namespace ops
