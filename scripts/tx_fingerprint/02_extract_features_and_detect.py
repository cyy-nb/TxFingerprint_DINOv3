"""用一个冻结（不再训练）的 DINOv3 主干，检测发射机指纹"在不在"。

======================================================================
这个脚本到底在做什么？（先看这段，再往下读代码）
======================================================================

【科研问题】
我们有一台固定的发射机。它身上有 6 种"瑕疵"，也就是指纹：
    1. iq_amplitude        IQ 幅度不平衡
    2. iq_phase            IQ 相位不平衡
    3. dc_offset           DC 直流偏置
    4. cfo                 载波频率偏移
    5. phase_noise         相位噪声
    6. nonlinear_amplifier 功放非线性
每生成一条信号时，这些瑕疵可以"开"或"关"。

【任务不是分类，是检测】
不要理解成"这条信号来自哪台设备"（那是分类）。
这里是：给定一条信号，判断"某一种瑕疵到底存不存在"。
每种瑕疵单独做一次二分类：有 = 正样本（1），没有 = 负样本（0）。

【最关键的实验设计：配对比较】
同一条基础波形会被复制两次：
    - all_on                ：6 种瑕疵全开     -> 正样本
    - without_iq_amplitude  ：只关掉"幅度"这一种 -> 负样本
这两个版本除了那一种瑕疵之外，其他全部相同（同一段波形、同一个信道、
同一份噪声）。这样两者之间的差别只能归因于这一种瑕疵，检测结论才站得住。
6 种瑕疵 x 5 种信道 = 30 组这样的配对实验。

【5 种信道】
awgn（只有白噪声）、rayleigh（瑞利衰落）、rician_k0 / k6 / k12
（莱斯衰落，K 值越大直射路径越强）。每种信道单独训练、单独评估。

【信号怎么变成图】
一条信号是 2048 个复采样点（I + jQ）。DINOv3 是图像模型，只吃图。
所以先把 IQ 画成一张 3 通道图（见 tx_fp_images.py）：
    通道 0 = 星座密度图，通道 1 = 原始 I 波形，通道 2 = 原始 Q 波形
这张图送进 DINOv3，得到一串数字（特征向量），再在这个向量上训练一个
很简单的分类器（逻辑回归），这个简单分类器在文献里常叫 "probe / 探针"。

【三个评估指标，必须分清】
    AUC：把所有样本按"瑕疵存在的可能性"排序，排得越准越接近 1.0，
         0.5 等于瞎猜。它不依赖阈值，衡量的是"排序能力"。
    PD （检测率 / 召回）：真实有瑕疵的样本里，被判成"有"的比例。
    PFA（虚警率）      ：真实没瑕疵的样本里，被误判成"有"的比例。
PD 和 PFA 需要先定一个阈值。这里的做法是：在验证集上找阈值，让虚警率
大约等于 target_pfa（默认 5%），然后把这个阈值"冻结"，再拿到测试集上用。
注意：验证集和测试集的分布不会完全一样，所以测试集上的实际 PFA 通常
不等于 5%，会上下浮动，所以结果里两个值都要报。

【为什么要分两段：先提特征，再训练】
DINOv3 前向一次很慢（几个小时）。如果把特征存下来，之后调分类器、
画图、做对比都不用再跑一遍 GPU。所以脚本先"提特征"存成 .npz，
再"训练探针"。中途断了也能从已完成的分片继续，不用从头来。

【一条铁律】
主干和探针在训练/选阈值时，绝对不能看到测试集的标签。
测试集只在最后算一次指标。
"""

from __future__ import annotations

# ---- 标准库：管参数、读写文件、并发、计时用的 ----
import argparse
import concurrent.futures  # 线程池：让 CPU 一边准备图像，GPU 一边算
import hashlib
import json
import math
import os
import threading
import time
from queue import Queue
from pathlib import Path

# ---- 第三方库 ----
# h5py: 读 .h5 数据文件（里面存着 21000 条检测 IQ 和标签）
# numpy: 数组运算
# torch: 跑神经网络（这里只做推理，不反传梯度）
import h5py
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---- 本项目自己的模块 ----
# to_backbone_input: 按 ImageNet 的均值方差做标准化，DINOv3 训练时就是这么喂的
from txfpdinov3.data.spectrogram import to_backbone_input
# make_tx_fp_images: 把复 IQ 画成 3 通道图（星座密度 / 原始 I / 原始 Q）
from txfpdinov3.data.tx_fp_images import make_tx_fp_images
# DinoV3Embedder: 包好 DINOv3，输入图片、输出 CLS 和 patch 两组特征
from txfpdinov3.models.dinov3 import DinoV3Embedder

# 6 种要检测的发射机指纹。字符串必须和数据文件里 without_xxx 的后缀对上。
FEATURES = (
    "iq_amplitude",
    "iq_phase",
    "dc_offset",
    "cfo",
    "phase_noise",
    "nonlinear_amplifier",
)
# 5 种信道条件。和数据集里的 condition 列一一对应。
CONDITIONS = ("awgn", "rayleigh", "rician_k0", "rician_k6", "rician_k12")


def pair_indices(
    variant: np.ndarray,
    split: np.ndarray,
    scene: np.ndarray,
    feature: str,
) -> dict[str, np.ndarray]:
    """找出一种指纹的"配对正负样本"在表格里的行号。

    这里最容易懵，所以说明白：

    数据文件的每一行 = 一条信号。每一行有三个关键标签：
        scene   ：场景编号。同一个 scene 下的所有行共享同一条基础波形、
                  同一个信道实现、同一份噪声。
        variant ：这一行开/关了哪些瑕疵，例如 "all_on" 或 "without_cfo"。
        split   ：0 = 训练集，1 = 验证集，2 = 测试集（按场景切分，互不重叠）。

    举例：要检测 cfo（载波频偏）。
        pos_row = 所有 variant == "all_on" 的行
        neg_row = 所有 variant == "without_cfo" 的行
    但这两堆行不能随便配对，必须"同一个 scene 的正样本配同一个 scene 的
    负样本"，否则两者的波形、信道、噪声都不同，比出来的差别就说不清了。
    所以下面建了一个 scene -> 行号 的字典，再按正样本的 scene 逐个查出
    对应的负样本行号。

    参数：
        variant：这一种信道下所有行的 variant 标签（字符串数组）
        split  ：同上，每行的 split 编号
        scene  ：同上，每行的场景编号
        feature：要检测哪一种指纹，例如 "cfo"

    返回一个字典：
        pos  ：正样本（6 种瑕疵全开）的行号
        neg  ：和 pos 一一对应的负样本（只关掉 feature 这一种）的行号
        split：正样本所在集合的编号，用来后面切训练/验证/测试
    三个数组长度相同，索引 i 处正好是一对"同场景、只差一种瑕疵"的样本。
    """
    # 正样本：6 种瑕疵全开
    pos_row = np.nonzero(variant == "all_on")[0]
    # 负样本：只把当前这一种瑕疵关掉
    neg_row = np.nonzero(variant == f"without_{feature}")[0]
    # 建立"场景号 -> 该场景负样本行号"的索引表，方便 O(1) 查
    neg_lookup = {int(scene[i]): i for i in neg_row}
    # 按正样本的顺序，逐个找出同场景的负样本，保证顺序严格对齐
    paired_neg = np.array([neg_lookup[int(scene[i])] for i in pos_row])
    return {
        "pos": pos_row,
        "neg": paired_neg,
        # split 只需取正样本的：一对样本必然属于同一个场景，也就同一个 split
        "split": split[pos_row],
    }


def feature_cache_path(cache_dir: Path, name: str, representation: str) -> Path:
    """拼出特征缓存的文件名。

    例如：work/tx_fingerprint/02_feature_cache/formal_constellation_iq_cls_patch.npz
    name           = "formal"            项目/数据集名
    representation = "constellation_iq"  用的是哪种输入表示
    这种命名让不同表示的特征文件互不覆盖，可以同时存在。
    """
    return cache_dir / f"{name}_{representation}_cls_patch.npz"


@torch.inference_mode()
# inference_mode 是 torch 的一个装饰器：告诉框架"这里只做前向推理，
# 不需要记录梯度"。能省显存、也跑得快一点。主干本来就冻结了，不需要梯度。
def extract_features(
    data: Path,
    cache_dir: Path,
    name: str,
    representation: str,
    backbone: str,
    image_size: int,
    batch_size: int,
    row_indices: np.ndarray,
    shard_size: int = 1000,
) -> dict[str, np.ndarray]:
    """把选中的那些行的 IQ 信号，逐批送进 DINOv3，取出特征存盘。

    参数：
        data          ：.h5 数据文件路径
        cache_dir     ：特征缓存放哪个目录
        name          ：文件名前缀，这里是 "formal"
        representation：用哪种图像表示（constellation_iq / raw_iq / ...）
        backbone      ：DINOv3 权重目录
        image_size    ：图片边长，默认 448
        batch_size    ：一次送几张图进 GPU
        row_indices   ：只对这些行提特征（默认只提 7 种 variant 的行，
                        因为检测只用得上这些，能省一大半时间）
        shard_size    ：每多少行存一个"分片"文件，默认 1000
    返回：
        {"cls_out": (N, 384), "patch_out": (N, 384)}
        N 是 row_indices 的长度。两组特征后面会拼起来用。

    DINOv3 ViT-S/16 输出的 hidden size 是 384：
        cls_out   ：整张图的"总览"特征（1 个向量）
        patch_out ：把图切成很多小格后，各小格特征的平均（也是 1 个向量）
    论文里常用的做法就是把这俩拼成 768 维。
    """
    # exist_ok=True：目录已存在也不报错
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_path = feature_cache_path(cache_dir, name, representation)
    # 元数据放在同名 .json 里，记录"这个缓存对应的是哪一批行"
    meta_path = out_path.with_suffix(".json")

    # ---------- 第一道检查：完整缓存是否已经存在 ----------
    # 如果 .npz 和 .json 都在，还要确认 json 里记的行号和这次要提的行号
    # 完全一样。不一样就说明缓存是别的实验留下的，必须重算。
    if out_path.exists() and meta_path.exists():
        cached = dict(np.load(out_path))
        cached_rows = np.asarray(json.loads(meta_path.read_text(encoding="utf-8"))["rows"])
        if np.array_equal(cached_rows, row_indices):
            print(f"reusing {out_path}")
            return cached

    # ---------- 准备分片目录 ----------
    # 把 row_indices 的内容算成一个短哈希，这样"行号不同 -> 目录名不同"，
    # 不同实验的分片不会混在一起。
    digest = hashlib.sha1(
        np.asarray(row_indices, dtype=np.int64).tobytes()
    ).hexdigest()[:12]
    shard_dir = cache_dir / f"{name}_{representation}_{digest}"
    shard_dir.mkdir(parents=True, exist_ok=True)

    # 有 GPU 就用 GPU，没有就退回 CPU（会慢很多）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # amp=True 表示用半精度（float16）推理，省显存、更快，对精度影响很小
    embedder = DinoV3Embedder(backbone, device=device, amp=device.type == "cuda")
    with h5py.File(data, "r") as handle:
        total = len(row_indices)
        # length = 每条信号的采样点数（2048）
        length = int(handle["iq"].shape[1])
        # hidden = 特征维度（384）
        hidden = embedder.hidden_size
        # 先开好两块大数组，最后一次性写盘
        cls_out = np.empty((total, hidden), dtype=np.float32)
        patch_out = np.empty((total, hidden), dtype=np.float32)
        started = time.perf_counter()

        def prepare(start: int, stop: int) -> torch.Tensor:
            """把第 start 到 stop 行读出来，画成图片张量。

            这一步在 CPU 上做（读 HDF5、画图、缩放），和 GPU 算特征互不干扰，
            所以下面会用后台线程提前准备，让 GPU 不用干等。
            """
            rows = row_indices[start:stop]
            # 只读这几行，避免把整个 21000 行文件读进内存
            iq = torch.from_numpy(handle["iq"][rows])
            return make_tx_fp_images(
                iq,
                representation=representation,
                image_size=image_size,
            )

        # ---------- 第二道检查：按下标把整个任务切成一片一片 ----------
        for shard_start in range(0, total, shard_size):
            shard_stop = min(shard_start + shard_size, total)
            shard_n = shard_stop - shard_start
            shard_path = shard_dir / f"shard_{shard_start:06d}_{shard_stop:06d}.npz"
            # 如果这一片以前算过、文件还在，直接读回来填进结果数组，
            # 这就是"断点续跑"：上次跑到哪，这次从哪接着来。
            if shard_path.exists():
                saved = np.load(shard_path)
                local_cls = saved["cls_out"]
                local_patch = saved["patch_out"]
                # 顺便校验形状，防止读到损坏或不匹配的文件
                if local_cls.shape != (shard_n, hidden) or local_patch.shape != (
                    shard_n,
                    hidden,
                ):
                    raise RuntimeError(f"bad cached shard shape: {shard_path}")
                cls_out[shard_start:shard_stop] = local_cls
                patch_out[shard_start:shard_stop] = local_patch
                print(
                    f"{representation}: reusing shard {shard_start}-{shard_stop}",
                    flush=True,
                )
                continue

            # 这一片没算过，开始算。先为这一片单独开两块小数组。
            local_cls = np.empty((shard_n, hidden), dtype=np.float32)
            local_patch = np.empty((shard_n, hidden), dtype=np.float32)
            # starts 里存的是这一片内每个 batch 的起始下标
            starts = list(range(shard_start, shard_stop, batch_size))
            # 开 2 个后台线程专门做"读数据 + 画图"，和 GPU 并行
            pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
            # pending 是一个"传送带"：后台线程把画好的图放进去，
            # 主线程从这里取图送 GPU。最多堆 4 批，防止内存爆掉。
            pending = Queue(maxsize=4)

            def producer() -> None:
                """后台生产者：提前把图准备好，塞进 pending 队列。"""
                # window 里保持最多 6 个"正在准备中"的批次，形成流水线
                window: list[tuple[int, concurrent.futures.Future]] = []
                iterator = iter(starts)
                for _ in range(6):
                    start = next(iterator, None)
                    if start is None:
                        break
                    stop = min(start + batch_size, shard_stop)
                    window.append((start, pool.submit(prepare, start, stop)))
                while window:
                    start, future = window.pop(0)
                    # future.result() 会等这一批图画完
                    images = future.result()
                    # 补一批新的进流水线，保持流水线一直是满的
                    next_start = next(iterator, None)
                    if next_start is not None:
                        next_stop = min(next_start + batch_size, shard_stop)
                        window.append(
                            (
                                next_start,
                                pool.submit(prepare, next_start, next_stop),
                            )
                        )
                    pending.put((images, start))

            # daemon=True：主程序结束时这个线程会自动退出，不会卡住
            producer_thread = threading.Thread(target=producer, daemon=True)
            producer_thread.start()
            # ---------- 主线程：取图 -> 送 GPU -> 收特征 ----------
            for batch_index, _ in enumerate(starts):
                images, batch_start = pending.get()
                stop = min(batch_start + batch_size, shard_stop)
                # 标准化后送进 DINOv3，一次拿到 CLS 和平均 patch 两组特征
                cls, patch = embedder.embed(to_backbone_input(images))
                # 把结果拷回 CPU 的数组里。注意要减去 shard_start，
                # 因为 local_* 是"这一片内部"的坐标，从 0 开始。
                local_cls[batch_start - shard_start : stop - shard_start] = (
                    cls.cpu().numpy()
                )
                local_patch[batch_start - shard_start : stop - shard_start] = (
                    patch.cpu().numpy()
                )
                # 每 50 批打印一次进度和速度，方便判断还要等多久
                if batch_index == 0 or stop == shard_stop or batch_index % 50 == 0:
                    elapsed = time.perf_counter() - started
                    rate = stop / max(elapsed, 1e-6)
                    print(
                        f"{representation}: {stop}/{total} ({rate:.1f}/s)",
                        flush=True,
                    )
            pool.shutdown(wait=True)
            producer_thread.join(timeout=1.0)

            # 这一片算完，先拷进总数组，再存成分片文件
            cls_out[shard_start:shard_stop] = local_cls
            patch_out[shard_start:shard_stop] = local_patch
            # 先写 .tmp 再改名，这是一招"防止半截文件"的常用写法：
            # 万一写到一半断电，磁盘上不会出现一个看起来完好、其实残缺的 .npz
            tmp_path = shard_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp_path, cls_out=local_cls, patch_out=local_patch
            )
            os.replace(tmp_path, shard_path)
            print(f"saved shard {shard_start}-{shard_stop}", flush=True)

    # ---------- 所有分片都完成：合成一个完整缓存文件 ----------
    tmp_out = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_out, cls_out=cls_out, patch_out=patch_out)
    os.replace(tmp_out, out_path)
    # 写元数据：记录这批缓存对应哪些行、什么表示、图像多大等，
    # 下次运行时靠它判断能不能直接复用。
    tmp_meta = meta_path.with_suffix(".tmp.json")
    tmp_meta.write_text(
        json.dumps(
            {
                "data": str(data),
                "representation": representation,
                "image_size": image_size,
                "length": length,
                "count": total,
                "hidden": hidden,
                "shard_size": shard_size,
                "rows": row_indices.tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    os.replace(tmp_meta, meta_path)
    embedder.close()
    return {"cls_out": cls_out, "patch_out": patch_out}


def select_threshold(negative_scores: np.ndarray, target_pfa: float) -> float:
    """按"目标虚警率"反推一个阈值。

    思路很直白：我们只拿"没瑕疵"的样本（负样本）来定阈值。
    如果想让 5% 的负样本被误判成"有"（也就是虚警率 PFA = 5%），
    那就把阈值放在负样本得分的第 95 百分位上。
    这样 95% 的负样本得分低于阈值（判为"没有"），剩下 5% 高于阈值（误报）。

    参数：
        negative_scores：验证集里"没有瑕疵"样本的模型得分
        target_pfa     ：想要的目标虚警率，默认 0.05（5%）

    np.quantile 的第二参数用 1.0 - target_pfa，就是这个意思。
    """
    return float(np.quantile(negative_scores, 1.0 - target_pfa))


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float]:
    """给一个比例算 95% 置信区间（Wilson 方法）。

    为什么要这个？因为测试集每种信道只有 90 个正样本、90 个负样本，
    样本很少。比如"90 个里命中 63 个"，检测率是 70%，但真实水平可能不是
    70%，可能在 60%~79% 之间。这个函数就是算那个范围。

    Wilson 方法比最简单的 "p ± 1.96*sqrt(p(1-p)/n)" 更可靠，
    尤其在比例接近 0 或 1、样本又小时不会算出负数或超过 1 的荒谬区间。

    参数：
        successes：成功（命中）次数
        total    ：总次数
        z        ：1.96 对应 95% 置信水平
    """
    if total <= 0:
        return [float("nan"), float("nan")]
    p = successes / total
    denom = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return [max(0.0, centre - half), min(1.0, centre + half)]


def train_probe(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    target_pfa: float,
) -> dict:
    """训练一个简单的逻辑回归"探针"，并在测试集上给出全部指标。

    为什么叫"探针 (probe)"？因为在自监督学习研究里，常用一个很简单的
    分类器去"探测"冻结特征里到底编码了什么信息。分类器越简单，效果越好，
    就越能说明信息本来就在特征里，而不是分类器自己学出来的。

    这里的两步：
        1. StandardScaler：把 768 维特征的每一维都缩放到均值 0、方差 1。
           因为不同维度的数值大小差很多，不缩放的话逻辑回归会被大数值主导。
        2. LogisticRegression：线性分类器，输出"有瑕疵"的概率（0~1）。
           C=0.1 是正则化强度（越小越保守，越不容易过拟合）。
           class_weight="balanced" 让正负样本数量不等时也能公平对待。

    参数：
        x_train / y_train：训练集特征和标签（1=有瑕疵，0=没有）
        x_val   / y_val  ：验证集，只用来选阈值，不参与训练
        x_test  / y_test ：测试集，最后才用一次
        target_pfa       ：目标虚警率

    返回一个字典，包含 AUC、阈值、PD、PFA 及各自的置信区间。
    """
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced"),
    )
    # 只用训练集拟合。注意：验证集和测试集都不参与 fit。
    model.fit(x_train, y_train)
    # predict_proba(...)[:, 1] 取"属于类别 1（有瑕疵）"的概率
    val_score = model.predict_proba(x_val)[:, 1]
    test_score = model.predict_proba(x_test)[:, 1]
    # 关键：阈值只用验证集的负样本定，定完就冻结
    threshold = select_threshold(val_score[y_val == 0], target_pfa)

    # 拿冻结的阈值去判测试集：得分 >= 阈值 就算"有瑕疵"
    pred = test_score >= threshold
    pos_count = int((y_test == 1).sum())
    neg_count = int((y_test == 0).sum())
    # 真正例：实际有、也判成有
    true_pos = int((pred & (y_test == 1)).sum())
    # 假正例（虚警）：实际没有、却判成有
    false_pos = int((pred & (y_test == 0)).sum())
    return {
        # AUC 衡量排序能力，和阈值无关，所以它是"整体可分性"的指标
        "auc": float(roc_auc_score(y_test, test_score)),
        "threshold": threshold,
        # PD = 检测率 = 真正例 / 所有正样本
        "pd": true_pos / max(pos_count, 1),
        # PFA = 虚警率 = 假正例 / 所有负样本
        "pfa": false_pos / max(neg_count, 1),
        # 同时存原始个数，方便后面复算和画图
        "pd_count": [true_pos, pos_count],
        "pfa_count": [false_pos, neg_count],
        # 95% 置信区间，提醒读者"这个数字有多不确定"
        "pd_ci95": wilson_interval(true_pos, pos_count),
        "pfa_ci95": wilson_interval(false_pos, neg_count),
        # 验证集上按这个阈值实际得到的虚警率，应该是接近 5% 的
        "val_pfa": float(np.mean(val_score[y_val == 0] >= threshold)),
    }


def evaluate_condition(
    scene: np.ndarray,
    split: np.ndarray,
    variant: np.ndarray,
    feature_matrix: np.ndarray,
    iq: np.ndarray,
    target_pfa: float,
) -> dict[str, dict]:
    """在"一种信道"下，把 6 种指纹各测一遍。

    调用这个函数时，传进来的 scene/split/variant/iq 都已经只包含
    "当前这一种信道"的行了（在 main() 里用 condition == ... 筛过）。

    参数：
        scene         ：每行的场景编号
        split         ：每行的数据集划分（0 训练 / 1 验证 / 2 测试）
        variant       ：每行的瑕疵开关组合
        feature_matrix：每行的 DINOv3 特征（已按行对齐）
        iq            ：每行的原始 IQ 波形，只给"功率对照"用
        target_pfa    ：目标虚警率

    返回：{ "cfo": {...指标...}, "iq_amplitude": {...}, ... }
    """
    result = {}
    for feature in FEATURES:
        # 拿到这一种指纹的配对正负样本行号
        pair = pair_indices(variant, split, scene, feature)
        pos = pair["pos"]
        neg = pair["neg"]
        pair_split = pair["split"]
        # 按 split 把配对样本切成三份。注意用的是"正样本所属的场景"，
        # 所以同一对样本一定落在同一份里，绝不会一个进训练、一个进测试。
        train = pair_split == 0
        val = pair_split == 1
        test = pair_split == 2

        def stack(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """把某一批配对样本的正、负特征叠成一个矩阵，并配好标签。

            mask 是一个布尔数组，例如 train = [True, False, True, ...]，
            表示"只要这几对样本"。
            最后 x 的行数是 2 * mask.sum()：
                前一半是正样本，标签 1
                后一半是负样本，标签 0
            """
            x = np.concatenate([feature_matrix[pos[mask]], feature_matrix[neg[mask]]])
            y = np.concatenate(
                [np.ones(int(mask.sum())), np.zeros(int(mask.sum()))]
            )
            return x, y

        x_train, y_train = stack(train)
        x_val, y_val = stack(val)
        x_test, y_test = stack(test)
        # 训练探针并算指标，结果直接存进字典
        result[feature] = train_probe(
            x_train, y_train, x_val, y_val, x_test, y_test, target_pfa
        )

        # ---------- 对照组：只用"平均功率"一个数，能测出来吗？ ----------
        # 为什么要做这个对照？
        # 有些瑕疵（比如功放非线性、幅度不平衡）会顺带改变信号的总功率。
        # 如果 DINOv3 看起来很准，也可能只是因为它偷偷在测功率。
        # 所以这里用"对数平均功率"这单个数字，按完全相同的配对和相同的
        # 5% 虚警规则再测一遍。如果单看功率就能达到很高的 AUC，
        # 那 DINOv3 的高分就要打折扣，不能说是"识别了波形形状"。
        #
        # 这里算的是每行信号的功率：mean(|I+jQ|^2)，再取 log10。
        # clip(1e-20) 只是防止出现 log10(0) 这种数学错误。
        p_pos = np.log10(
            np.mean(np.abs(iq[pos]) ** 2, axis=1).clip(1e-20)
        )
        p_neg = np.log10(
            np.mean(np.abs(iq[neg]) ** 2, axis=1).clip(1e-20)
        )
        # 方向不一定固定：有的瑕疵让功率变大，有的变小。
        # 所以在验证集上看一眼哪个方向更像"有瑕疵"，然后定下符号。
        power_sign = 1.0
        power_val = np.concatenate([p_pos[val], p_neg[val]])
        power_val_y = np.concatenate(
            [np.ones(int(val.sum())), np.zeros(int(val.sum()))]
        )
        # 如果验证集上"功率越高越像负样本"（AUC<0.5），就把方向翻过来
        if roc_auc_score(power_val_y, power_val) < 0.5:
            power_sign = -1.0
        # 阈值同样只用验证集负样本定，然后冻结
        power_threshold = select_threshold(power_sign * p_neg[val], target_pfa)
        power_scores = power_sign * np.concatenate([p_pos[test], p_neg[test]])
        power_pred = power_scores >= power_threshold
        power_y = np.concatenate(
            [np.ones(int(test.sum())), np.zeros(int(test.sum()))]
        )
        # 把功率对照的结果挂在同一种指纹下面，方便直接比较
        result[feature]["power_only"] = {
            "threshold": power_threshold,
            "auc": float(roc_auc_score(power_y, power_scores)),
            "pd": float(power_pred[power_y == 1].mean()),
            "pfa": float(power_pred[power_y == 0].mean()),
        }
    return result


def main() -> None:
    """程序入口：解析命令行参数 -> 提特征 -> 逐信道评估 -> 写结果 JSON。

    运行示例（在项目根目录）：
        python scripts/tx_fingerprint/02_extract_features_and_detect.py
    这会用默认设置：正式三通道输入、448 像素、目标虚警率 5%。

    常用变体：
        只想提特征、不训练探针：
            ... --extract-only
        换一种输入表示：
            ... --reason i_only
        换目标虚警率：
            ... --target-pfa 0.01
    """
    # ---------- 第 1 步：定义所有命令行参数 ----------
    parser = argparse.ArgumentParser()
    # 数据文件、缓存目录、DINOv3 权重目录
    parser.add_argument(
        "--data", default="datasets/tx_fingerprint/formal_2048_600scene.h5"
    )
    parser.add_argument("--cache-dir", default="work/tx_fingerprint/02_feature_cache")
    parser.add_argument(
        "--backbone", default="models/facebook/dinov3-vits16-pretrain-lvd1689m"
    )
    # 图片边长。448 比默认的 224 保留更多细节，但更慢、更吃显存
    parser.add_argument("--image-size", type=int, default=448)
    # 一次送几张图进 GPU。注意不是越大越快，要实测；448 像素下 batch=2 反而最快
    parser.add_argument("--batch-size", type=int, default=8)
    # 目标虚警率，默认 5%
    parser.add_argument("--target-pfa", type=float, default=0.05)
    # 用哪种输入表示。choices 限定只能从这些里选，写错了会直接报错并列出选项
    parser.add_argument(
        "--reason",
        choices=(
            # 正式主输入：星座密度 + 原始 I + 原始 Q（三通道）
            "constellation_iq",
            # 消融：只用 I/Q，不用星座图
            "raw_iq",
            # 单平面分支：I 或 Q 单独复制到 RGB，供特征层融合使用
            "i_only",
            "q_only",
            # 消融：只用星座图
            "constellation",
            # 一次跑 raw_iq + constellation 两种消融
            "ablation",
            # 一次跑三种（融合 + 两种消融）
            "all",
        ),
        default="constellation_iq",
        help=(
            "formal fused input by default; 'ablation' runs raw_iq + "
            "constellation; i_only and q_only provide the separate fusion branches"
        ),
    )
    # 结果 JSON 存哪里。不填就按 reason 自动决定（见下面）
    parser.add_argument(
        "--out",
        default=None,
        help=(
            "result JSON; defaults to the archived formal result for fused or "
            "all runs, and the archived ablation result for other runs"
        ),
    )
    # 只提特征、不训练探针（调试或先屯特征时用）
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()

    # ---------- 第 2 步：如果没指定输出路径，按 reason 给个默认的 ----------
    # 好处是不同实验默认写到不同文件，不会互相覆盖。
    if args.out is None:
        if args.reason in ("raw_iq", "constellation", "ablation"):
            args.out = "results/tx_fingerprint/03_results_comparison/source/ablation_original.json"
        elif args.reason == "all":
            args.out = "results/tx_fingerprint/03_results_comparison/source/all_original.json"
        elif args.reason in ("i_only", "q_only"):
            args.out = (
                "results/tx_fingerprint/03_results_comparison/source/"
                f"{args.reason}.json"
            )
        else:
            args.out = "results/tx_fingerprint/03_results_comparison/source/formal_original.json"

    data = Path(args.data)

    # ---------- 第 3 步：一次把所有标签读进内存 ----------
    # IQ 波形有 633 MB，也一起读进来。相比反复从磁盘随机读，一次读更省事。
    # 每个变量都是一维数组，第 i 个元素对应数据文件的第 i 行。
    with h5py.File(data, "r") as handle:
        scene = handle["scene_id"][:]  # 场景编号
        split = handle["split"][:]  # 0 训练 / 1 验证 / 2 测试
        # HDF5 里存的是字节串（b"awgn"），.decode() 转成普通 Python 字符串
        condition = np.array([v.decode() for v in handle["condition"][:]])  # 信道
        variant = np.array([v.decode() for v in handle["variant"][:]])  # 瑕疵开关
        iq = np.asarray(handle["iq"][:], dtype=np.complex64)  # 复数 IQ 波形

    # ---------- 第 4 步：确定这次要跑哪几种输入表示 ----------
    # 注意这里的 "reason" 和 "representation" 不是一回事：
    #   reason 是你从命令行选的"实验名"，
    #   representations 是这次真正要逐个处理的输入表示列表（可能不止一个）。
    if args.reason == "ablation":
        representations = ["raw_iq", "constellation"]
    elif args.reason == "all":
        representations = ["constellation_iq", "raw_iq", "constellation"]
    else:
        representations = [args.reason]

    # 准备最终要写盘的结果结构。先放好元信息，下面再逐个填结果。
    payload: dict = {
        "data": data.as_posix(),
        "image_size": args.image_size,
        "target_pfa": args.target_pfa,
        "representations": {},
        "protocol": (
            "matched all_on vs without_X; one frozen DINOv3 pass per fused "
            "three-channel image; validation threshold; base-disjoint test split"
        ),
    }

    # ---------- 第 5 步：逐个表示 -> 提特征 -> 逐信道评估 ----------
    for representation in representations:
        # 数据集只保存检测需要的 7 种 variant：all_on 加 6 个 without_xxx。
        needed_variants = {"all_on"} | {f"without_{f}" for f in FEATURES}
        row_indices = np.nonzero(np.isin(variant, sorted(needed_variants)))[0]
        features = extract_features(
            data,
            Path(args.cache_dir),
            "formal",
            representation,
            args.backbone,
            args.image_size,
            args.batch_size,
            row_indices,
        )
        # 特征数组是"压缩过的"：长度只有 row_indices 那么多。
        # 下面建一个映射表 selected，把"原文件行号"翻译成"特征数组下标"。
        # 没被选中的行填 -1，表示用不到。
        selected = np.full(len(scene), -1, dtype=np.int64)
        selected[row_indices] = np.arange(len(row_indices))
        # 把 CLS 和 patch 两种特征左右拼起来：(N, 384) + (N, 384) -> (N, 768)
        matrix = np.concatenate(
            [features["cls_out"], features["patch_out"]], axis=1
        )
        payload["representations"][representation] = {}
        # 对 5 种信道，各自独立评估
        for condition_name in CONDITIONS:
            # idx 是"属于当前信道"的那些原文件行号
            idx = np.nonzero(condition == condition_name)[0]
            payload["representations"][representation][condition_name] = (
                evaluate_condition(
                    scene[idx],  # 当前信道的场景号
                    split[idx],  # 当前信道的划分
                    variant[idx],  # 当前信道的瑕疵开关
                    # 用 selected[idx] 把原行号换成特征下标，再取特征
                    matrix[selected[idx]],
                    iq[idx],  # 当前信道的原始波形，给功率对照用
                    args.target_pfa,
                )
            )
            # 打印一行简表，跑的时候能实时看到进展
            print(
                representation,
                condition_name,
                {f: round(v["auc"], 3) for f, v in payload["representations"][representation][condition_name].items()},
                flush=True,
            )

    # ---------- 第 6 步：如果只想提特征，到这里就结束 ----------
    if args.extract_only:
        print("feature extraction complete")
        return
    # ---------- 第 7 步：把完整结果写成 JSON ----------
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    # 只有"直接运行这个文件"时才执行 main()；
    # 如果这个文件是被别的脚本 import 的，就不会自动跑。
    main()
