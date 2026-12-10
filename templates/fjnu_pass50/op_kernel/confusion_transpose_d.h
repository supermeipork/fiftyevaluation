/*!
 * \file confusion_transpose_d.h
 * \brief ConfusionTransposeD 算子 kernel 类定义
 *
 * 纯数据搬运算子。tiling 已把任意维 permute(+reshape) 折叠成：
 *   最内层 (innerLen, innerStep) + 外层若干层 (levelLen[j], levelStep[j]) (j = 1 .. levelNum-1)
 * 输出扁平下标按 "外层各层为混合进制、最内层为最低位" 的顺序展开，
 * 每行进一次 AdvanceRow 更新输入基址 baseOffset_。
 *
 * 执行路径（优先级固定，条件只依赖 tiling 字段，host 用同一组条件决定 blockDim）：
 *   0. batchFast  : innerStep == 1 且第 1 层有多行 -> 一组的 levelLen[1] 行在源侧等步长、
 *                   在输出侧连续，1 次多块 DataCopyPad 进 + 1 次多块 DataCopyPad 出整组搬完。
 *   1. smallFast  : innerStep != 1 且整张量能装进 UB -> 1 次搬入 + UB 内标量重排 + 1 次搬出。
 *   1.5 tileFast  : innerStep > 1 且 levelStep[1] == 1 -> 一行内相邻 rows 个源元素在源侧连续，
 *                   1 次多块 DataCopyPad 搬入 innerLen 个行块 + UB 内标量转置 + 1 次连续搬出；
 *                   host 按完整输出行切核，多核并行。
 *   2. 通用逐行   : 行内连续走 1D 连续搬运；行内等步长走 UB 中转 + 标量 gather
 *                   （禁止 GM 标量直写：910B3 上会丢写）。
 */

#ifndef CONFUSIONTRANSPOSED_H
#define CONFUSIONTRANSPOSED_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "confusion_transpose_d_tiling_data.h"
#include "confusion_transpose_d_tiling_key.h"

namespace NsConfusionTransposeD {

using namespace AscendC;

constexpr int64_t MAX_LEVEL_NUM = CONFUSION_TRANSPOSE_D_MAX_LEVEL_NUM;
constexpr int64_t UB_ALIGN_BYTES = 32;

// ---- 小规模快路（必须与 op_host/confusion_transpose_d_tiling.cpp 里的 SMALL_* 常量一致）----
// 整张量能一次搬进 UB 时：1 次 DMA 搬入 + UB 内标量重排 + 1 次 DMA 搬出，
// 彻底去掉 "每行一次 DMA + 同步" 的固定开销（小张量下这是主要耗时），host 也会把核数锁成 1。
constexpr int64_t SMALL_UB_BYTES = 32768;
constexpr int64_t SMALL_MAX_ELEMS = 4096;
constexpr int64_t SMALL_MAX_INNER_LEN = 32;

// 单次 DataCopyPad 的块数上限（910B/Atlas A2 的 DataCopyExtParams.blockCount 上限 4095）
constexpr int64_t MAX_BLOCK_COUNT = 4095;

// ---- tile 快路（innerStep > 1 且 levelStep[1] == 1，与 host 的 TILE_* 预算对应）----
// host 用 ubFactor = tileBudgetBytes / elemSize 把 UB 预算下发下来（默认 98KB 上限），
// 这里只根据 ubFactor * sizeof(T) 求「UB 能装下的最大 rows」，不重复 host 的常量。
// 通用路径的常规搬运预算（UB 中转 buffer 大小），仅用于防御性 clamp。
constexpr int64_t GENERIC_MAX_CHUNK_BYTES = 32768;

// ---- tile 快路 vs 小规模快路的取舍（必须与 op_host/confusion_transpose_d_tiling.cpp 同名常量一致）----
// 小规模快路只在 1 个核上做标量重排；源步长为 128B 整数倍时 32 个 4B bank 全落同一个 bank，
// 标量读退化成 32 路串行（910B 实测 ~13ns/元素 vs 无冲突 ~1.8ns/元素）。张量够大或有冲突
// 时改走 tile 快路，按输出行切核把标量工作量摊到多核。
constexpr int64_t TILE_MIN_ELEMS = 512;
constexpr int64_t TILE_CONFLICT_MIN_ELEMS = 256;
constexpr int64_t CONFLICT_BYTES = 128;

template <typename T>
class ConfusionTransposeD {
public:
    __aicore__ inline ConfusionTransposeD() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ConfusionTransposeDTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInChunk(const LocalTensor<T>& buf, int64_t srcOffset, int64_t count);
    __aicore__ inline void CopyOutChunk(int64_t dstOffset, const LocalTensor<T>& buf, int64_t count);
    __aicore__ inline void CopyContiguous(int64_t dstOffset, int64_t srcOffset, int64_t count);
    __aicore__ inline void CopyStrided(int64_t dstOffset, int64_t srcOffset, int64_t count);
    __aicore__ inline void ProcessSmall();
    __aicore__ inline void ProcessBatch(int64_t start, int64_t end);
    __aicore__ inline void ProcessTile(int64_t start, int64_t end);
    __aicore__ inline void AdvanceRow();
    __aicore__ inline void AdvanceGroup();

private:
    TPipe pipe_;
    TBuf<TPosition::VECCALC> stageBuf_;
    // 小规模快路的整块输入 buffer（只在小规模快路时分配）
    TBuf<TPosition::VECCALC> inBuf_;
    // 批量快路的多块中转 buffer（只在批量快路时分配）
    TBuf<TPosition::VECCALC> batchBuf_;
    // tile 快路的输入 tile buffer（只在 tile 快路时分配；输出 tile 复用 stageQue_）
    TBuf<TPosition::VECCALC> tileBuf_;
    // 行内等步长 gather 的 UB 中转队列（depth 2：相邻块交替缓冲，MTE3 与标量写不互相踩）
    TQue<TPosition::VECOUT, 2> stageQue_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;

    int64_t totalNum_ = 0;
    int64_t blockFactor_ = 1;
    int64_t ubFactor_ = 1;
    int64_t innerLen_ = 1;
    int64_t innerStep_ = 1;
    int64_t levelNum_ = 1;
    int64_t levelLen_[MAX_LEVEL_NUM] = {0};
    int64_t levelStep_[MAX_LEVEL_NUM] = {0};
    int64_t levelIdx_[MAX_LEVEL_NUM] = {0};
    int64_t baseOffset_ = 0;
    int64_t rowCount_ = 0;
    bool smallFast_ = false;
    bool batchFast_ = false;
    bool tileFast_ = false;
    bool useTile_ = false;      // tileFast_ 且 host 的 preferTile 规则成立（= 真正走 tile 路径）
    int64_t tileRows_ = 1;      // tile 快路一次搬入的行数（<= min(innerStep, levelLen[1])）
    int64_t batchRows_ = 1;     // 第 1 层一组包含的行数（= levelLen[1]）
    int64_t groupSpan_ = 1;     // 一组覆盖的输出元素数（= innerLen * batchRows）
    int64_t ubRows_ = 1;        // UB 一次能容纳的行数（<= batchRows_）
    int64_t rowBytes_ = 0;      // 一行输出的字节数（= innerLen * sizeof(T)）
    int64_t rowSlotBytes_ = 0;  // 一行在 UB 里占的字节数（32B 对齐后的槽位）
};

template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::Init(GM_ADDR x, GM_ADDR y,
                                                    const ConfusionTransposeDTilingData* tilingData)
{
    totalNum_ = tilingData->totalNum;
    blockFactor_ = tilingData->blockFactor;
    ubFactor_ = tilingData->ubFactor;
    innerLen_ = tilingData->innerLen;
    innerStep_ = tilingData->innerStep;
    levelNum_ = tilingData->levelNum;

    if (totalNum_ < 0) {
        totalNum_ = 0;
    }
    if (blockFactor_ < 1) {
        blockFactor_ = 1;
    }
    if (ubFactor_ < 1) {
        ubFactor_ = 1;
    }
    if (innerLen_ < 1) {
        innerLen_ = 1;
    }
    if (innerStep_ < 1) {
        innerStep_ = 1;
    }
    if (levelNum_ < 1) {
        levelNum_ = 1;
    }
    if (levelNum_ > MAX_LEVEL_NUM) {
        levelNum_ = MAX_LEVEL_NUM;
    }
    for (int64_t j = 0; j < MAX_LEVEL_NUM; ++j) {
        levelLen_[j] = tilingData->levelLen[j];
        levelStep_[j] = tilingData->levelStep[j];
        if (levelLen_[j] < 1) {
            levelLen_[j] = 1;
        }
        levelIdx_[j] = 0;
    }

    // ---- 执行路径选择（host 侧用同一组条件决定 blockDim / blockFactor）----
    rowCount_ = (innerLen_ > 0) ? (totalNum_ / innerLen_) : 0;
    const int64_t elemBytes = static_cast<int64_t>(sizeof(T));
    const int64_t totalBytes = totalNum_ * elemBytes;
    int64_t ubBytes = ubFactor_ * elemBytes;

    // 批量快路：innerStep == 1 时第 1 层一组（batchRows_ 行）源地址等步长、输出连续。
    // levelStep_[1] > innerLen_ 保证行间是正间隔；totalNum_ 能被 groupSpan_ 整除保证按组切分无残余。
    rowBytes_ = innerLen_ * elemBytes;
    rowSlotBytes_ = (rowBytes_ + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES;
    batchRows_ = (levelNum_ >= 2) ? levelLen_[1] : 1;
    groupSpan_ = innerLen_ * batchRows_;
    batchFast_ = (totalNum_ > 0) && (innerStep_ == 1) && (levelNum_ >= 2) && (batchRows_ >= 2) &&
                 (levelStep_[1] > innerLen_) && (groupSpan_ > 0) && (totalNum_ % groupSpan_ == 0) &&
                 (blockFactor_ % groupSpan_ == 0) && (rowSlotBytes_ <= ubBytes);
    // 小规模快路：只用于 innerStep != 1（innerStep == 1 时前两条路径都更快）
    smallFast_ = (innerStep_ != 1) && (totalBytes > 0) && (totalBytes <= SMALL_UB_BYTES) &&
                 (totalNum_ <= SMALL_MAX_ELEMS) && (innerLen_ <= SMALL_MAX_INNER_LEN) && (rowCount_ >= 2) &&
                 (blockFactor_ >= totalNum_);

    // tile 快路：levelStep_[1] == 1 时一个输出行内相邻 rows 个源元素在源侧连续，
    // innerLen_ 个输出行可用 1 次多块 DataCopyPad 搬入 UB（每块 = rows 个连续源元素），
    // UB 内标量转置（out[i][p] = tile[p][i]）后 1 次连续 DataCopyPad 搬出。
    // host 用同一算式求 tileRowsCap 并据此切核，条件只依赖 tiling 字段。
    tileFast_ = false;
    tileRows_ = 1;
    if ((totalNum_ > 0) && (innerStep_ > 1) && (levelNum_ >= 2) && (levelStep_[1] == 1) && (innerLen_ >= 1) &&
        (innerLen_ <= MAX_BLOCK_COUNT) && (blockFactor_ % innerLen_ == 0) && (rowCount_ > 0)) {
        int64_t rows = (innerStep_ < levelLen_[1]) ? innerStep_ : levelLen_[1];
        if (rows > MAX_BLOCK_COUNT) {
            rows = MAX_BLOCK_COUNT;
        }
        while (rows >= 1) {
            const int64_t slotBytes = ((rows * elemBytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES) * UB_ALIGN_BYTES;
            const int64_t tileBytes = innerLen_ * slotBytes;
            const int64_t outBytes = ((rows * innerLen_ * elemBytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES) *
                                     UB_ALIGN_BYTES;
            if (tileBytes + 2 * outBytes <= ubBytes) {
                tileRows_ = rows;
                tileFast_ = true;
                break;
            }
            rows -= 1;
        }
    }

    // 与 host 的 preferTile 逐字一致：张量够大、或「有 bank 冲突的源步长 + 中等张量」时，
    // tile 快路优先于小规模快路（把标量重排摊到多核）。tile 未被优先时 host 也不会给
    // tile 的 UB 预算，这时按 host 的切核结果走 small / 通用路径。
    const bool strideConflict = ((innerStep_ * static_cast<int64_t>(sizeof(T))) % CONFLICT_BYTES == 0);
    useTile_ = tileFast_ && ((totalNum_ >= TILE_MIN_ELEMS) ||
                             ((totalNum_ >= TILE_CONFLICT_MIN_ELEMS) && strideConflict));

    // 防御：ubFactor_ 可能被 host 按 tile 预算抬高；若 kernel 最终没走 tile，
    // 批量/通用路径的 UB 缓冲必须回落到常规预算，避免 InitBuffer 超出 UB。
    if (!useTile_ && !smallFast_) {
        const int64_t maxChunkElems = GENERIC_MAX_CHUNK_BYTES / elemBytes;
        if (ubFactor_ > maxChunkElems) {
            ubFactor_ = maxChunkElems;
        }
        ubBytes = ubFactor_ * elemBytes;
    }

    // UB 中转 buffer：只分配本次真正用到的那个（少一次 UB 分配 = 少一份固定开销）
    if (batchFast_) {
        ubRows_ = (rowSlotBytes_ > 0) ? (ubBytes / rowSlotBytes_) : 0;
        if (ubRows_ > batchRows_) {
            ubRows_ = batchRows_;
        }
        if (ubRows_ > MAX_BLOCK_COUNT) {
            ubRows_ = MAX_BLOCK_COUNT;
        }
        if (ubRows_ < 1) {
            ubRows_ = 1;
        }
        pipe_.InitBuffer(batchBuf_, static_cast<uint32_t>(ubRows_ * rowSlotBytes_));
    } else if (useTile_) {
        const int64_t slotBytes = ((tileRows_ * elemBytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES) * UB_ALIGN_BYTES;
        const int64_t tileBytes = innerLen_ * slotBytes;
        const int64_t outBytes = ((tileRows_ * innerLen_ * elemBytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES) *
                                 UB_ALIGN_BYTES;
        pipe_.InitBuffer(tileBuf_, static_cast<uint32_t>(tileBytes));
        pipe_.InitBuffer(stageQue_, 2, static_cast<uint32_t>(outBytes));
    } else if (smallFast_) {
        int64_t smallBytes = (totalBytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES;
        pipe_.InitBuffer(inBuf_, static_cast<uint32_t>(smallBytes));
        pipe_.InitBuffer(stageQue_, 2, static_cast<uint32_t>(smallBytes));
    } else {
        int64_t bufBytes = ubFactor_ * static_cast<int64_t>(sizeof(T));
        bufBytes = (bufBytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES;
        if (innerStep_ == 1) {
            pipe_.InitBuffer(stageBuf_, static_cast<uint32_t>(bufBytes));
        } else {
            pipe_.InitBuffer(stageQue_, 2, static_cast<uint32_t>(bufBytes));
        }
    }

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), static_cast<uint32_t>(totalNum_));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), static_cast<uint32_t>(totalNum_));
}

template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::CopyInChunk(const LocalTensor<T>& buf, int64_t srcOffset,
                                                           int64_t count)
{
    DataCopyExtParams inParams;
    inParams.blockCount = 1;
    inParams.blockLen = static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T)));
    inParams.srcStride = 0;
    inParams.dstStride = 0;
    DataCopyPadExtParams<T> padParams;
    padParams.isPad = false;
    padParams.leftPadding = 0;
    padParams.rightPadding = 0;
    padParams.paddingValue = static_cast<T>(0);
    DataCopyPad(buf, xGm_[static_cast<int32_t>(srcOffset)], inParams, padParams);
}

template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::CopyOutChunk(int64_t dstOffset, const LocalTensor<T>& buf,
                                                            int64_t count)
{
    DataCopyExtParams outParams;
    outParams.blockCount = 1;
    outParams.blockLen = static_cast<uint32_t>(count * static_cast<int64_t>(sizeof(T)));
    outParams.srcStride = 0;
    outParams.dstStride = 0;
    DataCopyPad(yGm_[static_cast<int32_t>(dstOffset)], buf, outParams);
}

// 行内输入连续：GM -> UB -> GM，按 ubFactor_ 分块，MTE2/MTE3 显式同步
template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::CopyContiguous(int64_t dstOffset, int64_t srcOffset,
                                                              int64_t count)
{
    if (count <= 0) {
        return;
    }
    LocalTensor<T> buf = stageBuf_.Get<T>();
    int64_t done = 0;
    while (done < count) {
        int64_t currentNum = count - done;
        if (currentNum > ubFactor_) {
            currentNum = ubFactor_;
        }
        CopyInChunk(buf, srcOffset + done, currentNum);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        CopyOutChunk(dstOffset + done, buf, currentNum);
        SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        done += currentNum;
    }
}

// 行内输入等步长：标量 gather 到 UB（GM 标量读可靠），再 DataCopyPad 批量搬出到 GM。
// 注意：GlobalTensor::SetValue 直写 GM 在 910B3 上会丢写（平台实测），故出口一律走 UB + MTE3。
// UB 写见的做法：标量写 LocalTensor 后做一次 in-place 向量操作（int16 视图，位保持、全 dtype 通用），
// 再经 VECOUT 队列 EnQue/DeQue 交给 MTE3；这与已 PASS 的 pad_v3_grad 中标量写 UB 的套路一致。
template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::CopyStrided(int64_t dstOffset, int64_t srcOffset, int64_t count)
{
    if (count <= 0) {
        return;
    }
    const int64_t elemBytes = static_cast<int64_t>(sizeof(T));
    const int64_t srcStep = innerStep_;
    int64_t done = 0;
    while (done < count) {
        int64_t currentNum = count - done;
        if (currentNum > ubFactor_) {
            currentNum = ubFactor_;
        }
        const int64_t blockBytes = currentNum * elemBytes;
        int64_t padBytes = (blockBytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES;

        LocalTensor<T> buf = stageQue_.AllocTensor<T>();
        int64_t src = srcOffset + done * srcStep;
        for (int64_t i = 0; i < currentNum; ++i) {
            buf.SetValue(static_cast<int32_t>(i), xGm_.GetValue(static_cast<uint32_t>(src)));
            src += srcStep;
        }
        // 标量写 -> 向量：显式 S_V 同步后做一次 in-place Adds(0)，使结果对后续 MTE3 可见
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Adds(buf.template ReinterpretCast<int16_t>(), buf.template ReinterpretCast<int16_t>(),
             static_cast<int16_t>(0), static_cast<int32_t>(padBytes / 2));

        DataCopyExtParams outParams;
        outParams.blockCount = 1;
        outParams.blockLen = static_cast<uint32_t>(blockBytes);
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        stageQue_.EnQue(buf);
        LocalTensor<T> outL = stageQue_.DeQue<T>();
        DataCopyPad(yGm_[static_cast<int32_t>(dstOffset + done)], outL, outParams);
        stageQue_.FreeTensor(outL);
        done += currentNum;
    }
}

// 行指针 +1（外层各层为混合进制，levelIdx_[1] 为最低位）
template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::AdvanceRow()
{
    int64_t j = 1;
    while (j < levelNum_) {
        levelIdx_[j] += 1;
        baseOffset_ += levelStep_[j];
        if (levelIdx_[j] < levelLen_[j]) {
            return;
        }
        baseOffset_ -= levelStep_[j] * levelLen_[j];
        levelIdx_[j] = 0;
        ++j;
    }
}

// 组指针 +1：一组 == 第 1 层的一个完整周期（batchRows_ 行 == levelLen_[1] 行），
// 第 1 层走满一圈后净位移为 0，只需把进位加到第 2 层及以上。
template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::AdvanceGroup()
{
    int64_t j = 2;
    while (j < levelNum_) {
        levelIdx_[j] += 1;
        baseOffset_ += levelStep_[j];
        if (levelIdx_[j] < levelLen_[j]) {
            return;
        }
        baseOffset_ -= levelStep_[j] * levelLen_[j];
        levelIdx_[j] = 0;
        ++j;
    }
}

// 批量快路：一次处理若干「组」（一组 = levelLen[1] 行 = groupSpan_ 个输出元素）。
// 组内各行在源侧等步长（相邻行间隔 levelStep_[1] 个元素）、在输出侧连续，
// 因此一次多块 DataCopyPad 把整组搬进 UB（每行占一个 32B 对齐槽），再一次多块搬出。
// 参数语义（官方文档）：blockLen 单位为字节；srcStride 单位随源地址空间，GM 侧为字节、
// UB 侧为 32B(dataBlock)；gap = 前一块结束地址与后一块起始地址之差。故 UB 侧槽位紧贴时传 0。
template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::ProcessBatch(int64_t start, int64_t end)
{
    if (start >= end) {
        return;
    }
    const int64_t elemBytes = static_cast<int64_t>(sizeof(T));

    // 由起始输出下标解出组号及各外层层指针，得到该组首行的输入基址
    int64_t group = start / groupSpan_;
    baseOffset_ = 0;
    for (int64_t j = 2; j < levelNum_; ++j) {
        const int64_t len = levelLen_[j];
        const int64_t idx = group % len;
        group /= len;
        levelIdx_[j] = idx;
        baseOffset_ += idx * levelStep_[j];
    }

    // GM 侧相邻两行的间隔（字节）
    const int64_t srcRowGapBytes = (levelStep_[1] - innerLen_) * elemBytes;
    LocalTensor<T> buf = batchBuf_.Get<T>();

    int64_t outOffset = start;
    int64_t rowStart = 0;       // 当前组内已搬的行数
    bool waitPrevOut = false;   // 上一轮的搬出尚未与本轮搬入做缓冲复用同步
    while (outOffset < end) {
        int64_t rows = batchRows_ - rowStart;
        const int64_t remaining = end - outOffset;
        if (rows * innerLen_ > remaining) {
            rows = remaining / innerLen_;
            if (rows < 1) {
                break;
            }
        }
        if (rows > ubRows_) {
            rows = ubRows_;
        }

        // 1) GM -> UB：多块搬入，每块 = 一个输出行
        if (waitPrevOut) {
            WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        DataCopyExtParams inParams;
        inParams.blockCount = static_cast<uint16_t>(rows);
        inParams.blockLen = static_cast<uint32_t>(rowBytes_);
        inParams.srcStride = static_cast<uint32_t>(srcRowGapBytes);
        inParams.dstStride = 0U;
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;
        padParams.paddingValue = static_cast<T>(0);
        DataCopyPad(buf, xGm_[static_cast<int32_t>(baseOffset_ + rowStart * levelStep_[1])], inParams, padParams);
        SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);

        // 2) UB -> GM：多块搬出，UB 侧槽位紧贴（srcStride = 0），输出连续（dstStride = 0 字节）
        DataCopyExtParams outParams;
        outParams.blockCount = static_cast<uint16_t>(rows);
        outParams.blockLen = static_cast<uint32_t>(rowBytes_);
        outParams.srcStride = 0U;
        outParams.dstStride = 0U;
        DataCopyPad(yGm_[static_cast<int32_t>(outOffset)], buf, outParams);

        outOffset += rows * innerLen_;
        rowStart += rows;
        waitPrevOut = (outOffset < end);
        if (waitPrevOut) {
            SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
        }
        if (rowStart >= batchRows_) {
            rowStart = 0;
            if (outOffset < end) {
                AdvanceGroup();
            }
        }
    }
}

// tile 快路：levelStep_[1] == 1 时，一个输出行内相邻 rows 个源元素在源侧连续，因此
// 「innerLen_ 个输出行」可用 1 次多块 DataCopyPad 搬入 UB：
//   blockCount = innerLen_，blockLen = rows * sizeof(T)，
//   srcStride = (innerStep_ - rows) * sizeof(T)  <- GM 侧 gap 单位是字节
//   dstStride = 0                                <- UB 侧每块紧贴 32B 对齐槽
// 随后 UB 内标量转置（tile 第 p 块的 i 号元素 = 输出第 i 行的第 p 个元素），
// 再一次连续 DataCopyPad 把 rows * innerLen_ 个元素搬出（输出侧整段连续）。
// 事件：MTE2_S 保证标量读到的 tile 数据已就绪；单份输入 buffer 复用前用 S_MTE2 等标量读完。
template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::ProcessTile(int64_t start, int64_t end)
{
    if (start >= end) {
        return;
    }
    const int64_t elemBytes = static_cast<int64_t>(sizeof(T));
    const int64_t coreRows = (end - start) / innerLen_;
    if (coreRows <= 0) {
        return;
    }

    // 定位起始行（blockFactor_ 是 innerLen_ 的整数倍）：第 1 层给组内行号 rowInGroup，
    // 第 2 层及以上给组基址（与 AdvanceGroup 的语义一致：baseOffset_ 只含 j >= 2 的贡献，
    // 第 1 层的行偏移在每次取源地址时临时加，这样组内翻滚不需要回退 baseOffset_）。
    const int64_t row = start / innerLen_;
    int64_t rowInGroup = row % levelLen_[1];
    int64_t rest = row / levelLen_[1];
    baseOffset_ = 0;
    for (int64_t j = 2; j < levelNum_; ++j) {
        const int64_t len = levelLen_[j];
        const int64_t idx = rest % len;
        rest /= len;
        levelIdx_[j] = idx;
        baseOffset_ += idx * levelStep_[j];
    }

    LocalTensor<T> tileL = tileBuf_.Get<T>();
    int64_t doneRows = 0;
    bool first = true;
    while (doneRows < coreRows) {
        int64_t rows = tileRows_;
        const int64_t leftInGroup = levelLen_[1] - rowInGroup;
        if (rows > leftInGroup) {
            rows = leftInGroup;
        }
        if (rows > coreRows - doneRows) {
            rows = coreRows - doneRows;
        }
        if (rows < 1) {
            break;
        }
        // 本轮实际的 32B 对齐槽位（可能与 tileRows_ 的槽位不同，标量下标必须按实际行数算）
        const int64_t curSlotElems = ((rows * elemBytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES);

        // 上一轮的标量读可能还没结束：搬入前必须等标量读完成（S -> MTE2）
        if (!first) {
            SetFlag<HardEvent::S_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::S_MTE2>(EVENT_ID0);
        }

        // 1) GM -> UB：多块搬入，每块 = 一个输出行内 rows 个连续源元素
        DataCopyExtParams inParams;
        inParams.blockCount = static_cast<uint16_t>(innerLen_);
        inParams.blockLen = static_cast<uint32_t>(rows * elemBytes);
        inParams.srcStride = static_cast<uint32_t>((innerStep_ - rows) * elemBytes);
        inParams.dstStride = 0U;
        DataCopyPadExtParams<T> padParams;
        padParams.isPad = false;
        padParams.leftPadding = 0;
        padParams.rightPadding = 0;
        padParams.paddingValue = static_cast<T>(0);
        DataCopyPad(tileL, xGm_[static_cast<int32_t>(baseOffset_ + rowInGroup * levelStep_[1])], inParams,
                    padParams);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

        // 2) UB 内标量转置：输出第 i 行的第 p 个元素 = tile 第 p 块的 i 号元素
        //    （UB 内每块占 curSlotElems 个元素；curSlotElems 以 32B 为单位，故直接用字节槽除以元素字节）
        const int64_t curSlotBytes = curSlotElems * UB_ALIGN_BYTES;
        const int64_t slotElems = curSlotBytes / elemBytes;
        LocalTensor<T> outL = stageQue_.AllocTensor<T>();
        for (int64_t i = 0; i < rows; ++i) {
            const int64_t dstBase = i * innerLen_;
            int64_t src = i;
            for (int64_t p = 0; p < innerLen_; ++p) {
                outL.SetValue(static_cast<int32_t>(dstBase + p), tileL.GetValue(static_cast<int32_t>(src)));
                src += slotElems;
            }
        }
        const int64_t outElems = rows * innerLen_;
        const int64_t outPadBytes = ((outElems * elemBytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES) * UB_ALIGN_BYTES;
        // 标量写 UB -> 向量：S_V 同步后做一次 in-place Adds(0)（int16 视图保证全 dtype 位不变）
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
        Adds(outL.template ReinterpretCast<int16_t>(), outL.template ReinterpretCast<int16_t>(),
             static_cast<int16_t>(0), static_cast<int32_t>(outPadBytes / 2));

        // 3) UB -> GM：整段连续搬出（V -> MTE3 的同步由 VECOUT 队列 EnQue/DeQue 完成）
        stageQue_.EnQue(outL);
        LocalTensor<T> resL = stageQue_.DeQue<T>();
        DataCopyExtParams outParams;
        outParams.blockCount = 1;
        outParams.blockLen = static_cast<uint32_t>(outElems * elemBytes);
        outParams.srcStride = 0;
        outParams.dstStride = 0;
        DataCopyPad(yGm_[static_cast<int32_t>(start + doneRows * innerLen_)], resL, outParams);
        stageQue_.FreeTensor(resL);

        doneRows += rows;
        rowInGroup += rows;
        if (rowInGroup >= levelLen_[1]) {
            rowInGroup = 0;
            AdvanceGroup();
        }
        first = false;
    }
}

// 小规模快路：1 次 DMA 搬入整张量 -> UB 内按折叠结构标量重排 -> 1 次 DMA 搬出整张量。
// 前置条件（Init 判定）：字节数 <= SMALL_UB_BYTES、行内元素 <= SMALL_MAX_INNER_LEN、行数 >= 2，
// 且单核覆盖全部元素（host 按同条件锁 blockDim = 1）。
// 输出大段连续，因此出口把所有元素拼在 UB 里一次搬出；行内步长非 1 时由标量 gather 完成。
template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::ProcessSmall()
{
    const int64_t elemBytes = static_cast<int64_t>(sizeof(T));
    const int64_t totalBytes = totalNum_ * elemBytes;
    const int64_t padBytes = (totalBytes + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES;

    // 1) 整张量搬入 UB（一次 DMA）
    LocalTensor<T> inL = inBuf_.Get<T>();
    CopyInChunk(inL, 0, totalNum_);
    // 标量读 UB 前必须等 MTE2 完成
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    // 2) UB 内按 (innerLen_, innerStep_) + AdvanceRow 重排（与逐行路径同一映射）
    LocalTensor<T> outL = stageQue_.AllocTensor<T>();
    baseOffset_ = 0;
    int64_t dst = 0;
    for (int64_t r = 0; r < rowCount_; ++r) {
        int64_t src = baseOffset_;
        for (int64_t j = 0; j < innerLen_; ++j) {
            outL.SetValue(static_cast<int32_t>(dst + j), inL.GetValue(static_cast<int32_t>(src)));
            src += innerStep_;
        }
        dst += innerLen_;
        if (r + 1 < rowCount_) {
            AdvanceRow();
        }
    }

    // 3) 标量写 UB -> 向量：S_V 同步后 in-place Adds(0)（int16 视图保证全 dtype 位不变）
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    Adds(outL.template ReinterpretCast<int16_t>(), outL.template ReinterpretCast<int16_t>(),
         static_cast<int16_t>(0), static_cast<int32_t>(padBytes / 2));

    // 4) 整张量搬出（一次 DMA），V -> MTE3 的同步由 VECOUT 队列的 EnQue/DeQue 完成
    stageQue_.EnQue(outL);
    LocalTensor<T> resL = stageQue_.DeQue<T>();
    CopyOutChunk(0, resL, totalNum_);
    stageQue_.FreeTensor(resL);
}

template <typename T>
__aicore__ inline void ConfusionTransposeD<T>::Process()
{
    if (totalNum_ <= 0) {
        return;
    }

    const int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
    int64_t start = blockIdx * blockFactor_;
    if (start >= totalNum_) {
        return;
    }
    int64_t end = start + blockFactor_;
    if (end > totalNum_) {
        end = totalNum_;
    }

    // 快路优先级：批量 DMA（innerStep == 1）> tile 转置（host 判 preferTile）> 小规模整块 > 通用逐行
    // （host 的切核分支用同一顺序：batch -> tile(preferTile) -> small -> generic）
    if (batchFast_) {
        ProcessBatch(start, end);
        return;
    }
    if (useTile_) {
        ProcessTile(start, end);
        return;
    }
    if (smallFast_) {
        ProcessSmall();
        return;
    }

    // 定位起始行：row = start / innerLen_，行内偏移 pos
    const int64_t row = start / innerLen_;
    int64_t pos = start - row * innerLen_;

    // 由 row 解出各外层层指针，得到起始行的输入基址
    baseOffset_ = 0;
    int64_t rest = row;
    for (int64_t j = 1; j < levelNum_; ++j) {
        const int64_t len = levelLen_[j];
        const int64_t idx = rest % len;
        rest /= len;
        levelIdx_[j] = idx;
        baseOffset_ += idx * levelStep_[j];
    }

    int64_t current = start;
    while (current < end) {
        int64_t currentNum = innerLen_ - pos;
        if (currentNum > end - current) {
            currentNum = end - current;
        }
        if (innerStep_ == 1) {
            CopyContiguous(current, baseOffset_ + pos, currentNum);
        } else {
            CopyStrided(current, baseOffset_ + pos * innerStep_, currentNum);
        }
        current += currentNum;
        pos = 0;
        if (current < end) {
            AdvanceRow();
        }
    }
}

} // namespace NsConfusionTransposeD
#endif // CONFUSIONTRANSPOSED_H
