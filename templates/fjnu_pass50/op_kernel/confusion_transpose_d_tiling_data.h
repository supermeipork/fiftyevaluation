/*!
 * \file confusion_transpose_d_tiling_data.h
 * \brief ConfusionTransposeD tiling data struct
 *
 * 算子语义（与 samples/reference.py 一致）：
 *   transpose_first == true :  y = reshape(permute(x, perm), shape)
 *   transpose_first == false:  y = permute(reshape(x, shape), perm)
 * 两种情形统一为同一个拷贝映射：
 *   输出按 C 序展开的扁平下标 k -> 输入扁平下标 src(k)
 *   输出维度 DSt[t] = S[perm[t]]，输入步长 srcStride[t] = stride_S(perm[t])
 *   其中 transpose_first 时 S = 输入 shape，否则 S = shape 属性（先 reshape）
 * 核内只需要 "最内层等步长段" + "外层各层的 (len, step)"。
 *
 * 注意：保持纯 POD（无 NSDMI / 无构造），kernel 侧由 GET_TILING_DATA_WITH_STRUCT
 * 直接从 GM tiling 缓冲区整体拷贝，host 侧 GetTilingData 只做指针重解释。
 */

#ifndef _CONFUSIONTRANSPOSED_TILING_DATA_H_
#define _CONFUSIONTRANSPOSED_TILING_DATA_H_

// 支持的最大 rank / 层数
#define CONFUSION_TRANSPOSE_D_MAX_LEVEL_NUM 8

struct ConfusionTransposeDTilingData {
    int64_t totalNum;      // 输出元素总数
    int64_t blockFactor;   // 每个核处理的输出元素数量（按输出扁平下标切分）
    int64_t ubFactor;      // 单次 UB 搬运的最大元素数量
    int64_t elemSize;      // 元素字节数（1/2/4/8），用于选择 kernel 的搬运单元类型
    int64_t innerLen;      // 最内层段的元素个数（输出连续、输入等步长）
    int64_t innerStep;     // 最内层段在输入中的步长（元素个数），1 表示完全连续
    int64_t levelNum;      // 层数（含最内层），levelLen[0] 与 innerLen 相同
    int64_t levelLen[CONFUSION_TRANSPOSE_D_MAX_LEVEL_NUM];   // 各层长度
    int64_t levelStep[CONFUSION_TRANSPOSE_D_MAX_LEVEL_NUM];  // 各层在输入中的偏移步长
};
#endif
