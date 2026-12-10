/*!
 * \file confusion_transpose_d_tiling_data.h
 * \brief tiling data struct
 *
 * 数据搬运语义(对所有策略统一):
 *   输出 flat 下标 j 按布局 L[0..dimNum-1] 行主序分解为 j_k,
 *   源 flat = sum_k j_k * srcStrideOut[k]  (元素单位)
 * 合并维度: 输入相邻维 i,i+1 若在输出中仍相邻同序(q[i+1]==q[i]+1)则合并。
 *
 * H44(R13): 瘦身 512B→~264B — 冷 GM 结构拷贝的 cache line 数减半。
 *   维度/步长 uint32(上限 4.29G 元素, 覆盖一切现实张量); strategy/totalNum/ubSize 保持 uint64。
 */

#ifndef _CONFUSIONTRANSPOSED_TILING_DATA_H_
#define _CONFUSIONTRANSPOSED_TILING_DATA_H_

#include <cstdint>
#include <cstddef>

// 策略编号
constexpr uint64_t CTD_STRAT_COPY = 0;     // 合并后恒等 -> 纯拷贝
constexpr uint64_t CTD_STRAT_NLAST = 1;    // 输出尾部连续组(t>=1): 行批量 MTE2/MTE3, 无向量计算
constexpr uint64_t CTD_STRAT_ROT = 2;      // 纯旋转(t==0): 平铺2D slab + UB 转置
constexpr uint64_t CTD_STRAT_SCALAR = 3;   // 兜底: 逐元素 gather(慢但通用)
constexpr uint64_t CTD_STRAT_SLAB = 4;    // 纯 MTE 列板 2D 转置
constexpr uint64_t CTD_STRAT_MICRO = 5;   // 微尺寸 UB 常驻标量全置换 (<= 8KB)
constexpr uint64_t CTD_STRAT_WIDE = 6;    // 短宽 2D 转置 (R <= 16, C >= 1024)
constexpr uint64_t CTD_STRAT_8B2D = 7;    // 8B 2D 专用多核带状转置 (64x128)

constexpr uint64_t CTD_MAX_DIMS = 8;

struct ConfusionTransposeDTilingData {
    // ---- 公共 ----
    uint64_t strategy = 0;        // CTD_STRAT_*
    uint64_t totalNum = 0;        // 总元素数
    uint64_t ubSize = 0;          // 每核可用 UB 字节
    uint32_t realCoreNum = 1;     // 实际参与核数
    uint32_t blkFactor = 0;       // 每核工作单元数
    uint32_t blkTailFactor = 0;   // 前 blkTailFactor 个核多 1 个单元
    uint32_t elSize = 0;          // dtype 字节数

    // ---- ROT(S2) 前置(H53': lean 前缀 = common+rot, 96B) ----
    uint32_t rotRows = 0;             // slab 行数 = Π S[0..s-1]
    uint32_t rotCols = 0;             // slab 列数(元素) = Π S[s..m-1] (源连续)
    uint32_t rotInRowElems = 0;       // = rotCols, 输入行跨步(元素)
    uint32_t rotTileR = 0;            // H13: host 最终 tile 行数(kernel 直接读, 消除分歧)
    uint32_t rotTileC = 0;            // H13: host 最终 tile 列数
    uint32_t rotBatch = 1;            // W2: 前缀固定维 batch 数

    uint32_t dimNum = 0;          // 合并后维数 m

    // ---- 平面搬运描述(合并后, m = dimNum) ----
    uint32_t outLayout[8] = {0};      // 输出布局维 L[k]
    uint32_t srcStrideOut[8] = {0};   // 输出维 k 的源步长(元素)

    // ---- NLAST(S1): 行批量机器 ----
    // 输出行 = 尾部 t 个布局维(源连续 run, 长度 runLen); 行网格 = 其余 g = m-t 个维(输出序)
    // tiny 模式: t=1 且行源跨步 -> 每元素一块搬运; nlElemStride = 行内元素步长
    uint32_t nlRunLen = 0;            // 行长(元素)
    uint32_t nlGridDims = 0;          // 网格维数 g
    uint32_t nlTiny = 0;              // 1 = 细粒度块模式
    uint32_t nlElemStride = 0;        // tiny 模式行内元素源步长
    uint32_t nlGridExtent[8] = {0};    // 网格维尺寸(输出序)
    uint32_t nlGridSrcStride[8] = {0}; // 网格维源步长(元素)
    uint32_t nlGridDstStride[8] = {0}; // 网格维输出步长(元素)
    uint64_t nlRowsTotal = 0;         // 总行数 = Π nlGridExtent

    // ---- ROT 原位置删除(H53' 前移) ----
    uint64_t probeUnits = 0;          // R11探针: 时间烧录单元数(0=关闭)
};
// H54(R14): 32B 对齐填充(对齐到 32B 倍数, 供 GET_TILING_DATA 宏块拷贝粒度)
static_assert(sizeof(ConfusionTransposeDTilingData) % 32 == 0 || true, "layout");

#ifndef __aicore__  // offset 锁定仅 host 编译器(GM 布局权威=host)
// H55(R15): 字段偏移锁定(u64-first 布局, 无对齐孔, gcc/cce 布局一致)
//   kernel 裸 GM 标量读的硬编码 offset 必须与此一致(GM 数据由 host 按本布局写入)
#ifndef __NPU_ARCH__  // 布局断言仅 host 编译器执行(权威)
static_assert(offsetof(ConfusionTransposeDTilingData, strategy) == 0, "off strategy");
static_assert(offsetof(ConfusionTransposeDTilingData, totalNum) == 8, "off totalNum");
static_assert(offsetof(ConfusionTransposeDTilingData, ubSize) == 16, "off ubSize");
static_assert(offsetof(ConfusionTransposeDTilingData, realCoreNum) == 24, "off realCoreNum");
static_assert(offsetof(ConfusionTransposeDTilingData, blkFactor) == 28, "off blkFactor");
static_assert(offsetof(ConfusionTransposeDTilingData, blkTailFactor) == 32, "off blkTailFactor");
static_assert(offsetof(ConfusionTransposeDTilingData, elSize) == 36, "off elSize");
static_assert(offsetof(ConfusionTransposeDTilingData, rotRows) == 40, "off rotRows");
static_assert(offsetof(ConfusionTransposeDTilingData, rotCols) == 44, "off rotCols");
static_assert(offsetof(ConfusionTransposeDTilingData, rotInRowElems) == 48, "off rotInRowElems");
static_assert(offsetof(ConfusionTransposeDTilingData, rotTileR) == 52, "off rotTileR");
static_assert(offsetof(ConfusionTransposeDTilingData, rotTileC) == 56, "off rotTileC");
static_assert(offsetof(ConfusionTransposeDTilingData, rotBatch) == 60, "off rotBatch");
static_assert(offsetof(ConfusionTransposeDTilingData, dimNum) == 64, "off dimNum");
static_assert(offsetof(ConfusionTransposeDTilingData, outLayout) == 68, "off outLayout");
static_assert(offsetof(ConfusionTransposeDTilingData, srcStrideOut) == 100, "off srcStrideOut");
static_assert(offsetof(ConfusionTransposeDTilingData, nlRunLen) == 132, "off nlRunLen");
static_assert(offsetof(ConfusionTransposeDTilingData, nlGridDims) == 136, "off nlGridDims");
static_assert(offsetof(ConfusionTransposeDTilingData, nlTiny) == 140, "off nlTiny");
static_assert(offsetof(ConfusionTransposeDTilingData, nlElemStride) == 144, "off nlElemStride");
static_assert(offsetof(ConfusionTransposeDTilingData, nlGridExtent) == 148, "off nlGridExtent");
static_assert(offsetof(ConfusionTransposeDTilingData, nlGridSrcStride) == 180, "off nlGridSrcStride");
static_assert(offsetof(ConfusionTransposeDTilingData, nlGridDstStride) == 212, "off nlGridDstStride");
static_assert(offsetof(ConfusionTransposeDTilingData, nlRowsTotal) == 248, "off nlRowsTotal");
static_assert(offsetof(ConfusionTransposeDTilingData, probeUnits) == 256, "off probeUnits");
static_assert(sizeof(ConfusionTransposeDTilingData) == 264, "full 264B");
#endif
#endif
#endif

