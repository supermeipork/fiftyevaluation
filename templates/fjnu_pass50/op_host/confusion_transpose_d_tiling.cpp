/*!
 * \file confusion_transpose_d_tiling.cpp
 * \brief ConfusionTransposeD 算子 Tiling 实现
 *
 * 语义（与 samples/reference.py 等价）：
 *   transpose_first == true :  y = reshape(permute(x, perm), shape)
 *   transpose_first == false:  y = permute(reshape(x, shape), perm)
 *
 * 统一映射：输出按 C 序展开，输出第 t 维来自源张量第 perm[t] 维，
 * 即 outDim[t] = S[perm[t]]、outSrcStride[t] = stride_S(perm[t])，
 * 其中 transpose_first 时 S = 输入 shape，否则 S = shape 属性（先 reshape）。
 *
 * 核内只需要 "最内层等步长段" + 外层各层的 (len, step)，因此 host 侧
 * 把相邻且输入步长首尾相接的输出维折叠成若干层，最多 MAX_LEVEL_NUM 层：
 *   levelLen[0]/levelStep[0] 是最内层（= innerLen/innerStep，输出连续、
 *   输入步长恒定，可用 DataCopyPad 整块搬），其余层描述行间跳变。
 *
 * 性能：innerStep == 1 时，第 1 层一组（levelLen[1] 行）的源地址等步长、
 * 输出行连续，kernel 用「1 次多块 DataCopyPad 进 + 1 次多块 DataCopyPad 出」
 * 整组搬完（batchFast）；因此 host 按「组」切核（一组 = groupSpan 个输出元素）。
 */

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "../op_kernel/confusion_transpose_d_tiling_data.h"
#include "../op_kernel/confusion_transpose_d_tiling_key.h"

#if defined(__has_include)
#if __has_include("exe_graph/runtime/continuous_vector.h")
#include "exe_graph/runtime/continuous_vector.h"
#endif
#endif

namespace optiling {

using Ops::Base::CeilDiv;
using Ops::Base::CeilAlign;
using Ops::Base::FloorDiv;
using Ops::Base::FloorAlign;
using Ops::Base::GetUbBlockSize;

constexpr uint32_t WS_SYS_SIZE = 0U;
constexpr int64_t MAX_RANK_NUM = 8;
constexpr int64_t ATTR_IDX_PERM = 0;
constexpr int64_t ATTR_IDX_SHAPE = 1;
constexpr int64_t ATTR_IDX_TRANSPOSE_FIRST = 2;
constexpr int64_t INPUT_IDX_X = 0;
constexpr uint32_t UB_ALIGN_BYTES = 32U;
// 单块 UB 中转 buffer 占 UB 的比例：1/4（后续若要开双 buffer 可用两份）
constexpr uint32_t UB_BUDGET_DIVISOR = 4U;
// 单次搬运字节上限（保守，避免 DataCopyPad blockLen 过大）
constexpr int64_t MAX_CHUNK_BYTES = 32768;
// ---- 性能相关阈值（必须与 op_kernel/confusion_transpose_d.h 里的 SMALL_* 常量一致）----
// 小规模快路：整张量能一次搬进 UB 时，kernel 只做 2 次 DMA + UB 内标量重排，且固定 1 个核。
// 对百元素量级的用例，多核启动/初始化 + "每行一次 DMA + 同步" 的固定开销才是主要耗时。
constexpr int64_t SMALL_TENSOR_BYTES = 32768;
constexpr int64_t SMALL_MAX_ELEMS = 4096;
constexpr int64_t SMALL_MAX_INNER_LEN = 32;
// 非快路时每个核至少承担的字节数：按字节量摊核，避免小张量开满 64 核
constexpr int64_t MIN_BYTES_PER_CORE = 8192;
// 批量快路的单次 DataCopyPad 块数上限（910B/Atlas A2 的 DataCopyExtParams.blockCount 上限 4095）
constexpr int64_t MAX_BLOCK_COUNT = 4095;
// ---- tile 快路（innerStep > 1 且第一层源步长为 1）----
// 第 1 层源步长为 1 时，一个输出行内相邻 rows 个源元素在源侧连续，故「innerLen 个输出行」
// 可用 1 次多块 DataCopyPad 搬入 UB（blockCount = innerLen，每块 = rows 个连续源元素），
// UB 内标量转置后再 1 次连续 DataCopyPad 搬出。该路径需要独立的 UB 预算：
// 输入 tile（innerLen 个 32B 对齐槽）+ 输出 tile 的 2 份队列缓冲。
// 这两个常量必须与 op_kernel/confusion_transpose_d.h 里的 TILE_* 注释描述一致（kernel 只由
// ubFactor * elemSize 还原预算，不重复这些常量）。
constexpr int64_t TILE_UB_DIVISOR = 2;
constexpr int64_t TILE_MAX_BUDGET_BYTES = 98304;
// tile 快路 vs 小规模快路的取舍（必须与 op_kernel/confusion_transpose_d.h 里的同名常量一致）：
// 小规模快路只能在 1 个核上做标量重排；若源步长恰是 128B 的整数倍，32 个 4B bank 会全部落到
// 同一个 bank 上，每次标量读都要 32 路串行（910B 实测 ~13ns/元素，无冲突时 ~1.8ns/元素）。
// 所以「张量够大」或「步长有 bank 冲突 + 张量中等」时改走 tile 快路：按输出行切核后每核只
// 处理少量元素，冲突代价被核数摊薄。三个阈值都是元素个数 / 字节数。
constexpr int64_t TILE_MIN_ELEMS = 512;
constexpr int64_t TILE_CONFLICT_MIN_ELEMS = 256;
constexpr int64_t CONFLICT_BYTES = 128;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, int64_t& coreNum)
{
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "coreNum is 0"), return ge::GRAPH_FAILED);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context, "ubSize is 0"), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus GetWorkspaceSize(gert::TilingContext* context)
{
    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = WS_SYS_SIZE;
    return ge::GRAPH_SUCCESS;
}

static int64_t GetDtypeSize(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT16:
        case ge::DT_BF16:
        case ge::DT_INT16:
        case ge::DT_UINT16:
            return 2;
        case ge::DT_FLOAT:
        case ge::DT_INT32:
        case ge::DT_UINT32:
            return 4;
        case ge::DT_INT64:
        case ge::DT_UINT64:
            return 8;
        case ge::DT_INT8:
        case ge::DT_UINT8:
        case ge::DT_BOOL:
            return 1;
        default:
            return -1;
    }
}

// ListInt 属性在 runtime 下以 ContinuousVector 形式存储，元素为 int64_t。
static const int64_t* GetListIntData(const gert::ContinuousVector* vec)
{
    if (vec == nullptr) {
        return nullptr;
    }
    gert::ContinuousVector* v = const_cast<gert::ContinuousVector*>(vec);
    return reinterpret_cast<const int64_t*>(v->GetData());
}

static ge::graphStatus ConfusionTransposeDTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0U;
    int64_t coreNum = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, coreNum) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetPlatformInfo error"),
        return ge::GRAPH_FAILED);

    OP_CHECK_IF(
        GetWorkspaceSize(context) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "GetWorkspaceSize error"),
        return ge::GRAPH_FAILED);

    ConfusionTransposeDTilingData* tiling = context->GetTilingData<ConfusionTransposeDTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    // ---------- 1. 属性 ----------
    const gert::RuntimeAttrs* constAttrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, constAttrs);
    gert::RuntimeAttrs* attrs = const_cast<gert::RuntimeAttrs*>(constAttrs);
    const gert::ContinuousVector* permVec = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_IDX_PERM);
    const gert::ContinuousVector* shapeVec = attrs->GetAttrPointer<gert::ContinuousVector>(ATTR_IDX_SHAPE);
    OP_CHECK_NULL_WITH_CONTEXT(context, permVec);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeVec);
    const bool* transposeFirstPtr = attrs->GetAttrPointer<bool>(ATTR_IDX_TRANSPOSE_FIRST);
    const bool transposeFirst = (transposeFirstPtr == nullptr) ? true : (*transposeFirstPtr);

    const int64_t* permData = GetListIntData(permVec);
    const int64_t* shapeData = GetListIntData(shapeVec);
    OP_CHECK_NULL_WITH_CONTEXT(context, permData);
    OP_CHECK_NULL_WITH_CONTEXT(context, shapeData);
    const int64_t permRank = static_cast<int64_t>(permVec->GetSize());
    const int64_t shapeRank = static_cast<int64_t>(shapeVec->GetSize());
    OP_CHECK_IF(
        permRank < 1 || permRank > MAX_RANK_NUM || shapeRank < 0 || shapeRank > MAX_RANK_NUM,
        OP_LOGE(context, "invalid perm/shape rank, permRank=%ld, shapeRank=%ld", permRank, shapeRank),
        return ge::GRAPH_FAILED);

    // ---------- 2. 输入 shape / 步长 ----------
    const gert::StorageShape* inputStorageShape = context->GetInputShape(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStorageShape);
    const gert::Shape& inputShape = inputStorageShape->GetStorageShape();
    const int64_t inRank = static_cast<int64_t>(inputShape.GetDimNum());
    OP_CHECK_IF(inRank > MAX_RANK_NUM, OP_LOGE(context, "input rank is too large"), return ge::GRAPH_FAILED);

    int64_t inputDim[MAX_RANK_NUM];
    int64_t inputStride[MAX_RANK_NUM];
    int64_t inputNum = 1;
    for (int64_t i = 0; i < MAX_RANK_NUM; ++i) {
        inputDim[i] = 1;
        inputStride[i] = 1;
    }
    for (int64_t i = 0; i < inRank; ++i) {
        inputDim[i] = inputShape.GetDim(static_cast<size_t>(i));
        OP_CHECK_IF(inputDim[i] < 0, OP_LOGE(context, "dynamic shape is not supported"), return ge::GRAPH_FAILED);
        inputNum *= inputDim[i];
    }
    int64_t acc = 1;
    for (int64_t i = inRank - 1; i >= 0; --i) {
        inputStride[i] = acc;
        acc *= inputDim[i];
    }

    // ---------- 3. shape 属性（reshape 目标），解析 -1 ----------
    int64_t targetDim[MAX_RANK_NUM];
    for (int64_t i = 0; i < MAX_RANK_NUM; ++i) {
        targetDim[i] = 1;
    }
    for (int64_t i = 0; i < shapeRank; ++i) {
        targetDim[i] = shapeData[i];
    }
    int64_t minusIndex = -1;
    int64_t knownProd = 1;
    for (int64_t i = 0; i < shapeRank; ++i) {
        if (targetDim[i] < 0) {
            OP_CHECK_IF(
                targetDim[i] != -1 || minusIndex >= 0,
                OP_LOGE(context, "invalid -1 in shape attr"),
                return ge::GRAPH_FAILED);
            minusIndex = i;
        } else {
            knownProd *= targetDim[i];
        }
    }
    if (minusIndex >= 0) {
        OP_CHECK_IF(
            knownProd <= 0 || inputNum % knownProd != 0,
            OP_LOGE(context, "cannot resolve -1 in shape attr"),
            return ge::GRAPH_FAILED);
        targetDim[minusIndex] = inputNum / knownProd;
    }

    // ---------- 4. 源张量 S（决定输入步长） ----------
    int64_t srcDim[MAX_RANK_NUM];
    int64_t srcStride[MAX_RANK_NUM];
    int64_t srcRank = 0;
    for (int64_t i = 0; i < MAX_RANK_NUM; ++i) {
        srcDim[i] = 1;
        srcStride[i] = 1;
    }
    if (transposeFirst) {
        // permute 直接作用在输入上：S = 输入 shape
        srcRank = inRank;
        for (int64_t i = 0; i < srcRank; ++i) {
            srcDim[i] = inputDim[i];
            srcStride[i] = inputStride[i];
        }
    } else {
        // 先 reshape 到 shape 属性再 permute：S = shape 属性（C 序）
        srcRank = shapeRank;
        int64_t prod = 1;
        for (int64_t i = srcRank - 1; i >= 0; --i) {
            srcStride[i] = prod;
            prod *= targetDim[i];
        }
        OP_CHECK_IF(
            prod != inputNum,
            OP_LOGE(context, "reshape numel mismatch, target=%ld, input=%ld", prod, inputNum),
            return ge::GRAPH_FAILED);
        for (int64_t i = 0; i < srcRank; ++i) {
            srcDim[i] = targetDim[i];
        }
    }

    // ---------- 5. perm 规范化 ----------
    OP_CHECK_IF(
        permRank != srcRank,
        OP_LOGE(context, "perm rank mismatch, permRank=%ld, srcRank=%ld", permRank, srcRank),
        return ge::GRAPH_FAILED);
    int64_t permIdx[MAX_RANK_NUM];
    for (int64_t t = 0; t < MAX_RANK_NUM; ++t) {
        permIdx[t] = t;
    }
    bool permUsed[MAX_RANK_NUM];
    for (int64_t t = 0; t < MAX_RANK_NUM; ++t) {
        permUsed[t] = false;
    }
    for (int64_t t = 0; t < permRank; ++t) {
        int64_t p = permData[t];
        if (p < 0) {
            p += permRank;
        }
        OP_CHECK_IF(
            p < 0 || p >= permRank,
            OP_LOGE(context, "perm index out of range, perm[%ld]=%ld", t, permData[t]),
            return ge::GRAPH_FAILED);
        permIdx[t] = p;
        permUsed[p] = true;
    }
    for (int64_t t = 0; t < permRank; ++t) {
        OP_CHECK_IF(!permUsed[t], OP_LOGE(context, "perm is not a permutation"), return ge::GRAPH_FAILED);
    }

    // ---------- 6. 输出维度 / 输入步长 / 折叠成层 ----------
    int64_t outDim[MAX_RANK_NUM];
    int64_t outSrcStride[MAX_RANK_NUM];
    for (int64_t t = 0; t < MAX_RANK_NUM; ++t) {
        outDim[t] = 1;
        outSrcStride[t] = 1;
    }
    int64_t totalNum = 1;
    for (int64_t t = 0; t < permRank; ++t) {
        outDim[t] = srcDim[permIdx[t]];
        outSrcStride[t] = srcStride[permIdx[t]];
        totalNum *= outDim[t];
    }
    OP_CHECK_IF(
        totalNum != inputNum,
        OP_LOGE(context, "numel mismatch after permute, out=%ld, in=%ld", totalNum, inputNum),
        return ge::GRAPH_FAILED);

    int64_t levelLen[MAX_RANK_NUM];
    int64_t levelStep[MAX_RANK_NUM];
    for (int64_t j = 0; j < MAX_RANK_NUM; ++j) {
        levelLen[j] = 1;
        levelStep[j] = 0;
    }
    int64_t levelNum = 1;
    int64_t innerLen = 1;
    int64_t innerStep = 1;
    if (totalNum > 1) {
        levelNum = 0;
        int64_t curLen = 1;
        int64_t curStep = 1;
        bool started = false;
        for (int64_t t = permRank - 1; t >= 0; --t) {
            if (outDim[t] == 1) {
                continue; // 长度为 1 的维可以整体丢弃
            }
            if (!started) {
                curLen = outDim[t];
                curStep = outSrcStride[t];
                started = true;
                continue;
            }
            if (outSrcStride[t] == curStep * curLen) {
                // 与已折叠段首尾相接，可以合并成更长的连续步长段
                curLen *= outDim[t];
                continue;
            }
            levelLen[levelNum] = curLen;
            levelStep[levelNum] = curStep;
            ++levelNum;
            curLen = outDim[t];
            curStep = outSrcStride[t];
        }
        levelLen[levelNum] = curLen;
        levelStep[levelNum] = curStep;
        ++levelNum;
        innerLen = levelLen[0];
        innerStep = levelStep[0];
    }

    // ---------- 7. dtype / elemSize / UB 分块 ----------
    auto inputDesc = context->GetInputDesc(INPUT_IDX_X);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    const ge::DataType dtype = inputDesc->GetDataType();
    const int64_t elemSize = GetDtypeSize(dtype);
    OP_CHECK_IF(elemSize <= 0, OP_LOGE(context, "unsupported input dtype"), return ge::GRAPH_FAILED);

    const int64_t totalBytes = totalNum * elemSize;
    const int64_t rowCount = (innerLen > 0) ? (totalNum / innerLen) : 0;

    // tile 快路的 UB 预算（kernel 通过 ubFactor * elemSize 得到同一数值）：
    // 需要同时装下输入 tile（innerLen 个 32B 对齐槽）与输出 tile 的 2 份队列缓冲。
    int64_t tileBudgetBytes = static_cast<int64_t>(ubSize) / TILE_UB_DIVISOR;
    tileBudgetBytes = tileBudgetBytes / static_cast<int64_t>(UB_ALIGN_BYTES) * static_cast<int64_t>(UB_ALIGN_BYTES);
    if (tileBudgetBytes > TILE_MAX_BUDGET_BYTES) {
        tileBudgetBytes = TILE_MAX_BUDGET_BYTES;
    }
    if (tileBudgetBytes < static_cast<int64_t>(UB_ALIGN_BYTES)) {
        tileBudgetBytes = static_cast<int64_t>(UB_ALIGN_BYTES);
    }

    // tile 快路几何：求 UB 能装下的最大 rows（kernel Init 里用完全相同的算式重算）。
    // 条件只依赖 tiling 字段，host / kernel 两侧必须一致。
    int64_t tileRowsCap = 0;
    if ((totalNum > 0) && (innerStep > 1) && (levelNum >= 2) && (levelStep[1] == 1) && (innerLen >= 1) &&
        (innerLen <= MAX_BLOCK_COUNT)) {
        int64_t rows = (innerStep < levelLen[1]) ? innerStep : levelLen[1];
        if (rows > MAX_BLOCK_COUNT) {
            rows = MAX_BLOCK_COUNT;
        }
        while (rows >= 1) {
            const int64_t slotBytes = ((rows * elemSize + static_cast<int64_t>(UB_ALIGN_BYTES) - 1) /
                                       static_cast<int64_t>(UB_ALIGN_BYTES)) * static_cast<int64_t>(UB_ALIGN_BYTES);
            const int64_t tileBytes = innerLen * slotBytes;
            const int64_t outBytes = ((rows * innerLen * elemSize + static_cast<int64_t>(UB_ALIGN_BYTES) - 1) /
                                      static_cast<int64_t>(UB_ALIGN_BYTES)) * static_cast<int64_t>(UB_ALIGN_BYTES);
            if (tileBytes + 2 * outBytes <= tileBudgetBytes) {
                tileRowsCap = rows;
                break;
            }
            rows -= 1;
        }
    }
    const bool tileFast = (tileRowsCap >= 1) && (rowCount > 0);

    int64_t chunkBytes = static_cast<int64_t>(ubSize) / static_cast<int64_t>(UB_BUDGET_DIVISOR);
    chunkBytes = chunkBytes / static_cast<int64_t>(UB_ALIGN_BYTES) * static_cast<int64_t>(UB_ALIGN_BYTES);
    // 单次 DataCopyPad 搬运字节上限保守取 32KB，同时保证 UB 占用远小于 UB 容量
    if (chunkBytes > MAX_CHUNK_BYTES) {
        chunkBytes = MAX_CHUNK_BYTES;
    }
    if (chunkBytes < static_cast<int64_t>(UB_ALIGN_BYTES)) {
        chunkBytes = static_cast<int64_t>(UB_ALIGN_BYTES);
    }
    int64_t ubFactor = chunkBytes / elemSize;
    if (ubFactor < 1) {
        ubFactor = 1;
    }
    if (ubFactor > totalNum && totalNum > 0) {
        ubFactor = totalNum;
    }
    if (ubFactor < 1) {
        ubFactor = 1;
    }
    // ---------- 8. 多核切分 ----------

    // 批量快路（kernel 内由同一组 tiling 字段重算完全相同的条件）：
    //   innerStep == 1 => 第 1 层一组内的 levelLen[1] 行在源侧等步长（levelStep[1] > innerLen，
    //   故每行之间是正间隔）、在输出侧连续，可用两个多块 DataCopyPad 整组搬完。
    const int64_t batchRows = (levelNum >= 2) ? levelLen[1] : 1;
    const int64_t groupSpan = innerLen * batchRows;
    // kernel 侧同条件按字节判定：一行在 UB 里占 32B 对齐槽，UB 分块预算必须装得下一行
    const int64_t rowBytes = innerLen * elemSize;
    const int64_t rowSlotBytes = (rowBytes + static_cast<int64_t>(UB_ALIGN_BYTES) - 1) /
                                 static_cast<int64_t>(UB_ALIGN_BYTES) * static_cast<int64_t>(UB_ALIGN_BYTES);
    const int64_t ubBytes = ubFactor * elemSize;
    const bool batchFast = (totalNum > 0) && (innerStep == 1) && (levelNum >= 2) && (batchRows >= 2) &&
                           (levelStep[1] > innerLen) && (groupSpan > 0) && (totalNum % groupSpan == 0) &&
                           (rowSlotBytes <= ubBytes);

    // 小规模快路（kernel 内同条件判定）：整张量一次 DMA 进出 UB + UB 内标量重排，只能 1 个核做。
    // 仅 innerStep != 1 需要（innerStep == 1 时上面两条路径都更快）。
    const bool smallFast = (innerStep != 1) && (totalBytes > 0) && (totalBytes <= SMALL_TENSOR_BYTES) &&
                           (totalNum <= SMALL_MAX_ELEMS) && (innerLen <= SMALL_MAX_INNER_LEN) && (rowCount >= 2);

    // tile 快路是否「抢走」小规模快路的用例（kernel 用同一规则重算，必须逐字一致）。
    // 小规模快路只能在 1 个核上做标量重排：张量越大、源步长越接近 128B 整数倍，标量读的
    // UB bank 冲突惩罚越重；tile 快路按输出行切核，可把标量工作量摊到多核上。
    const bool strideConflict = ((innerStep * elemSize) % CONFLICT_BYTES == 0);
    const bool preferTile = tileFast && ((totalNum >= TILE_MIN_ELEMS) ||
                                         ((totalNum >= TILE_CONFLICT_MIN_ELEMS) && strideConflict));

    // tile 快路使用独立的 UB 预算（kernel 由该 ubFactor 还原 tileBudgetBytes）。
    // batch 路径本来就是 1 次读 + 1 次写，不需要 tile；batch 不走的 tile 用例才覆盖预算。
    if (tileFast && !batchFast && preferTile) {
        ubFactor = (tileBudgetBytes > 0) ? (tileBudgetBytes / elemSize) : ubFactor;
        if (ubFactor < 1) {
            ubFactor = 1;
        }
    }

    int64_t blockNum = 1;
    int64_t blockFactor = 1;
    if (batchFast) {
        // 按「组」切核：一组的输出区间连续，组与组之间互不重叠。
        const int64_t groupCount = totalNum / groupSpan;
        blockNum = (groupCount < coreNum) ? groupCount : coreNum;
        if (blockNum < 1) {
            blockNum = 1;
        }
        const int64_t groupsPerCore = CeilDiv(groupCount, blockNum);
        blockFactor = groupsPerCore * groupSpan;
        blockNum = CeilDiv(groupCount, groupsPerCore);
    } else if (tileFast && preferTile) {
        // tile 先于 small：把 rowCount 个输出行尽量均摊到 coreNum 个核上，每核只处理
        // rowsPerCore 行（= rowsPerCore * innerLen 个元素的 UB 内标量转置），把 bank
        // 冲突代价摊薄；rowsPerCore <= tileRowsCap 时每核 1 个 tile 即可搬完（DMA 最少）。
        int64_t rowsPerCore = CeilDiv(rowCount, coreNum);
        if (rowsPerCore < 1) {
            rowsPerCore = 1;
        }
        blockFactor = rowsPerCore * innerLen;
        blockNum = CeilDiv(rowCount, rowsPerCore);
    } else if (smallFast) {
        // 小规模快路：1 核 + 2 次 DMA，固定开销最小（只用于 tile 未被优先的小张量）
        blockNum = 1;
        blockFactor = totalNum;
    } else {
        blockNum = CeilDiv(totalBytes, MIN_BYTES_PER_CORE);
        if (blockNum > coreNum) {
            blockNum = coreNum;
        }
        if (blockNum > totalNum && totalNum > 0) {
            blockNum = totalNum;
        }
        if (blockNum < 1) {
            blockNum = 1;
        }
        blockFactor = CeilDiv(totalNum, blockNum);
        blockNum = CeilDiv(totalNum, blockFactor);
    }
    if (blockFactor < 1) {
        blockFactor = 1;
    }
    if (blockNum < 1) {
        blockNum = 1;
    }

    // ---------- 9. 写回 tiling data ----------
    tiling->totalNum = totalNum;
    tiling->blockFactor = blockFactor;
    tiling->ubFactor = ubFactor;
    tiling->elemSize = elemSize;
    tiling->innerLen = (innerLen < 1) ? 1 : innerLen;
    tiling->innerStep = innerStep;
    tiling->levelNum = (levelNum < 1) ? 1 : levelNum;
    for (int64_t j = 0; j < MAX_RANK_NUM; ++j) {
        tiling->levelLen[j] = (levelLen[j] < 1) ? 1 : levelLen[j];
        tiling->levelStep[j] = levelStep[j];
    }

    // 必须显式声明 tiling data 的实际长度：框架按 GetDataSize() 下发 tiling，
    // 不设置会导致下发 0 字节，kernel 里 GET_TILING_DATA 读到全 0（输出全零）。
    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    rawTilingData->SetDataSize(sizeof(ConfusionTransposeDTilingData));

    context->SetBlockDim(static_cast<uint32_t>(blockNum));

    // schMode 只用于给 ACLNN 框架分流；语义与搬运单元无关，fp16/bf16 走 MODE_0，其余走 MODE_1。
    uint64_t tilingKey = GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_1);
    if (dtype == ge::DT_FLOAT16 || dtype == ge::DT_BF16) {
        tilingKey = GET_TPL_TILING_KEY(CONFUSIONTRANSPOSED_TPL_SCH_MODE_0);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForConfusionTransposeD([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ConfusionTransposeDCompileInfo {};

IMPL_OP_OPTILING(ConfusionTransposeD).Tiling(ConfusionTransposeDTilingFunc).TilingParse<ConfusionTransposeDCompileInfo>(TilingParseForConfusionTransposeD);

} // namespace optiling
