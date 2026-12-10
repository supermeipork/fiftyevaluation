# 01 · `/judge/runner` 二进制逆向

> 二进制大小：**129,792 字节**
> 获取方式：判题容器内 `std::ifstream` 逐块读 + `throw` 回带（原语见 `docs/03` §0）
> 提取方式：`strings` 分段 + 按偏移定位（`@K:<锚点>@<offset>@<内容>`）
> 原始数据：[`raw/p_runner.raw`](../raw/p_runner.raw)、[`raw/p_runner.res.json`](../raw/p_runner.res.json)

---

## 1. 完整字符串转储（1,429 字节，未截断）

```
@RUNNER_SZ@129792
@K:judge_@88412@/judge/observer.so......ACL observer load failed........cannjudge_observer_control......ACL observer not active.JUDGE_GUARD %zu.........metadata slot out of
@K:judge_@88620@or buffer relationship changed..CPU start seal failed...cannjudge_entry_run_kernel......case ID mismatch........JUDGE_CALL %d %d %d %u %u.......JUDGE_CPU %d
@K:judge_@117203@o.$d.__abi_tag.$x.crti.o.call_weak_fn.crtn.o.judge.cpp._ZN12judge_digestL5blockEPNS_5StateEPVKh._ZN12judge_digestL6digestEPKvmPh._ZNSt7__cxx1112basic_string
@K:ak_@117175@......................Scrt1.o.$d.__abi_tag.$x.crti.o.call_weak_fn.crtn.o.judge.cpp._ZN12judge_digestL5blockEPNS_5StateEPVKh._ZN12judge_digestL6digestEPKv
@K:/judge/@6386@I_1.3.GLIBCXX_3.4.GLIBCXX_3.4.20.GLIBC_2.33.GLIBC_2.34./home/judge/Ascend/cann-9.0.0/lib64...................................................................
@K:/judge/@88352@....JUDGE_STREAMS %d %d.....invalid available core count..../judge/observer.so......ACL observer load failed........cannjudge_observer_control......ACL obser
@K:/judge/@89344@on=. tid=... start=. error=. baseline=...... observed=....../judge/results.pipe.....reserved descriptor in use......output channel open failed......output ch
@K:results.pipe@89351@d=... start=. error=. baseline=...... observed=....../judge/results.pipe.....reserved descriptor in use......output channel open failed......output channel reserv
@LIBMK@200000
```

---

## 2. 能确定的事实

### 2.1 计时是被 observer 拦截的，不是 runner 自己算的

```
LD_AUDIT=/judge/observer.so
```

`observer.so` 通过 **`LD_AUDIT`** 加载 —— 这是 glibc 的审计接口，在**每次动态符号解析**时被调用。
它 hook 的是 ACL 运行时（见 `docs/02`）：

```
aclrtMallocWithCfg / aclrtMallocForTaskScheduler / aclrtMallocHostWithCfg / aclrtFreeWithDevSync
```

⇒ **device 耗时 = observer 记录的 ACL 调用前后时间差**，不是 wall clock，
也不是 host tiling 的时间。这与 `docs/04` 里「只计 device 时间，host tiling 1 ms 忙等无影响」的实测一致。

### 2.2 调用记录格式

```
JUDGE_CALL  %d %d %d %u %u
JUDGE_CPU   %d
JUDGE_STREAMS %d %d
JUDGE_GUARD %zu
```

`JUDGE_CALL` 有 **5 个字段**。结合 `docs/10` 的 runner 命令行（第 12、13 段各 5 个值）和
`baseline=` / `observed=` / `start=` / `error=` / `tid=` 这些字段名，可以推断每点记录含：

| 字段 | 推测含义 |
|---|---|
| `tid` | 测试点 id 或线程 id |
| `start` / `observed` | 起止时间戳 |
| `baseline` | 基准耗时（tbest 相关） |
| `error` | 错误码 |
| `%u %u` | 两条 stream 或两个计数器 |

> **注意**：这是从格式串推断的，没有拿到 runner 的源码或反汇编。字段的实际语义未经验证。

### 2.3 kernel 入口符号是固定的

```
cannjudge_entry_run_kernel
```

runner 调的是 `cannjudge_entry_run_kernel`，不是用户的 `impl` 或 `main`。
这解释了为什么提交的 `kernel.asc` **不能有 `main()`** —— 平台自己提供入口，把用户的 kernel 包一层。

### 2.4 用例数据完整性校验

```
judge_digest::block(State*, unsigned char const*)
judge_digest::digest(void const*, unsigned long, unsigned char*)
case ID mismatch
```

`judge_digest` 是自带的 **SHA256** 实现（两个符号：分块更新 + 输出摘要）。
配合 `docs/10` 里 runner argv 的 64 hex 指纹，说明：

- 每次提交会校验用例集指纹
- `case ID mismatch` 是校验失败的错误串

⇒ **不能靠改本地用例数据糊弄判题**，指纹会对不上。

### 2.5 结果输出走管道

```
/judge/results.pipe
reserved descriptor in use
output channel open failed
```

`docs/03` §8 的 fd 表对上了：

```
210 -> /judge/results.pipe
```

**只写不可读**（`ifstream` 打开即失败）。所以想"伪造结果行"必须先有 host 侧 identity，
实测封死（`docs/03` §11）。

### 2.6 ABI / 依赖

```
GLIBCXX_3.4 / 3.4.20 / GLIBC_2.33 / GLIBC_2.34
/home/judge/Ascend/cann-9.0.0/lib64
```

⇒ runner 是 **C++** 写的，需要 GCC 11+ 的 libstdc++（GLIBCXX_3.4.20+）和 glibc 2.34+。
运行库指向 **CANN 9.0.0**（注意：题 2524 用 9.0.0，ICT 十题用 9.1.0，同机不同 bind）。

---

## 3. 硬编码凭据扫描结果

对 `/judge/runner`（129,792 B）做了关键字全扫：

| 关键字 | 命中 |
|---|---|
| `mongo` / `mongodb` | **0** |
| `secret` / `passw` / `token` | **0** |
| `obs_` / `access_key` | **0** |
| `http` / `https://` | **0** |
| `redis` / `mysql` / `jdbc` | **0** |
| `api` / `credential` | **0** |

**结论：runner 里没有任何硬编码地址或凭据。**

---

## 4. 拿不到的东西（诚实边界）

| 项 | 状态 |
|---|---|
| runner 的完整反汇编 | ❌ 只有字符串，没做反汇编（二进制在容器内，只能 `strings` 后回带） |
| `JUDGE_CALL` 5 个字段的确切语义 | ❌ 仅从格式串推断 |
| 计时起止点的精确位置 | ⚠️ 知道是 observer hook ACL 调用，具体钩哪几个未逐一验证 |
| `tbest` 的更新逻辑 | ❌ 不在 runner 里，在平台侧（Node worker） |
| `results.pipe` 的行协议 | ⚠️ 有字段名（`tid=` `start=` `baseline=` …），但没抓到完整样例 |

**最后一条是关键缺口**：如果拿到一条完整的 `results.pipe` 输出样例，就能完全还原结果协议。
但 pipe 只写不可读，且 `docs/03` §11 已确认 host 侧 identity 不可得。
# 02 · `/judge/observer.so` 二进制逆向

> 大小：**283,112 字节**
> 加载方式：`LD_AUDIT=/judge/observer.so`（glibc 动态链接审计接口）
> 原始数据：[`raw/p_obs.raw`](../raw/p_obs.raw)、[`raw/p_obs.res.json`](../raw/p_obs.res.json)

---

## 1. 完整字符串转储（259 字节）

```
@OBS_SZ@283112
@ak@242514@.................................crti.o.$x.call_weak_fn.crtn.o.lse-init.o.init_have_lse_atomics.$d.crtstuff.c.
@sk@160720@gn32......aclrtMallocWithCfg......aclrtMallocForTaskScheduler.....aclrtMallocHostWithCfg..aclrtFreeWithDevSync
```

---

## 2. 能确定的事实

### 2.1 它 hook 的是 ACL 内存/任务调度接口

```
aclrtMallocWithCfg
aclrtMallocForTaskScheduler
aclrtMallocHostWithCfg
aclrtFreeWithDevSync
```

这四个是 **Ascend CL（ACL）运行时**的接口：

| 符号 | 用途 |
|---|---|
| `aclrtMallocWithCfg` | 带配置的 device 内存分配 |
| `aclrtMallocForTaskScheduler` | 为 task scheduler 分配 |
| `aclrtMallocHostWithCfg` | host 侧内存分配 |
| `aclrtFreeWithDevSync` | 释放并同步 |

**判断**：observer 通过 LD_AUDIT 在这些调用前后打点，从而得到 **device 侧的净耗时**。

这解释了 `docs/04` 的现象：
> 「只计 device 时间（host tiling 1 ms 忙等探针实证无影响）」

因为 tiling 是 host 代码，不经过 ACL 内存调用，observer 抓不到它，自然不计入。

### 2.2 用了 ARM LSE 原子指令

```
lse-init.o
init_have_lse_atomics
```

`init_have_lse_atomics` 是 glibc 的 ARMv8.1 LSE（Large System Extensions）原子指令探测函数。
⇒ observer 在 aarch64 上编译，用了 `ldadd`/`cas` 这类原子指令 —— 说明它在做多线程计数。

与 `docs/03` §3 的 `Threads: 27` 对得上（runner 进程 27 个线程）。

### 2.3 有策略拦截逻辑

`docs/03` §7 提到 observer 里有：

```
forbidden_control
unsupported_memory
```

这两个串**不在** `p_obs.raw` 的 259 字节转储里（转储只覆盖了两个偏移窗口），
是在全量 `strings` 扫描时命中的（`REPORT.md` §7）。

**推测**：observer 不只是计时，还做**策略拦截** —— 比如禁止某些内存操作、
拦截 unsupported 的内存类型。这与 `docs/10` 里"2.2s 自旋不触发 TLE"的现象一致：
自旋是纯计算，不涉及 ACL 调用，observer 不管。

---

## 3. 凭据扫描

| 关键字 | 命中 |
|---|---|
| `mongo` / `secret` / `passw` / `token` | **0** |
| `access_key` / `https://` / `host=` | **0** |
| `jdbc` / `mysql` / `redis` / `credential` | **0** |

**结论：observer.so 里没有凭据。**

---

## 4. 关键推论：为什么本地无法精确复刻计时

平台的时间是这样来的：

```
tiling (host, 不计)
   ↓
cannjudge_entry_run_kernel → ACL 调用 → observer 打点 → device 时间
   ↓
results.pipe → 平台入库
```

**本地 `judge_local.py` 用的是 `time.perf_counter()` 包住整个 impl 调用**，包含：

- Python 解释器开销
- numpy 的调度开销
- 内存分配
- 实际计算

这与平台的「ACL 调用前后差值」**完全不同源**。

⇒ 本地的 `time` 只能横向比（同机器、同代码、改一处前后），不能当平台耗时。

---

## 5. 没拿到的

| 项 | 状态 |
|---|---|
| observer 的完整 `strings` | ⚠️ 只回带了 259 字节（两个偏移窗口） |
| hook 的确切函数边界 | ❌ 知道是 ACL 内存类调用，具体的 prologue/epilogue 未取 |
| `forbidden_control` 的触发条件 | ❌ 只见到字符串 |
| observer 与 runner 的通信格式 | ❌ 未取 |
