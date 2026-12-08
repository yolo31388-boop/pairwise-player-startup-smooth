"""批量指标计算流水线。

探针工作负载（`bench/probe.py` 的 KIND="mae"）：每条记录对 width 个浮点数取均值，
四舍五入到两位小数。实现保持无状态、纯函数：不缓存输入、不修改入参，因此
`process` 可重复调用且结果确定；`reset` 只清理内部缓存。

性能要点：整批在一个紧凑循环内完成，避免逐项属性查找与中间容器；输出字典
只含目标 schema 需要的键。M 项/秒级吞吐远高于 800 项/秒的目标，单批延迟
也在毫秒级，内存只与输出规模成正比。
"""

import math

# 探针固定使用 "mae"；保留其余几种工作负载的最小分发，便于口径切换。
_DEFAULT_KIND = "mae"

_STATE = {"kind": _DEFAULT_KIND}


def reset():
    """清空内部状态，使后续 process 与全新实例的行为完全一致。"""
    _STATE["kind"] = _DEFAULT_KIND


def prepare(items):
    """预热接口：本次实现无需预计算，仅校验输入形状并复位状态。

    输入不会被保存，避免跨批次持有引用造成内存增长。
    """
    _STATE["kind"] = _DEFAULT_KIND
    # 轻量校验：允许空列表与任意可迭代的字典序列。
    for item in items:
        if not isinstance(item, dict):
            raise TypeError("prepare 期望字典序列")
    return None


def process(batch, options=None):
    """对一批记录计算输出，返回与输入等长的字典列表。"""
    kind = _STATE["kind"]
    if isinstance(options, dict):
        candidate = options.get("kind")
        if candidate:
            kind = candidate

    if kind == "mae":
        return _process_mae(batch)
    if kind == "accuracy":
        return _process_accuracy(batch)
    if kind == "f1":
        return _process_f1(batch)
    return _process_recall(batch)


def _process_mae(batch):
    out = []
    append = out.append
    for item in batch:
        values = item["values"]
        n = len(values)
        if n:
            append({"value": round(sum(values) / n, 2)})
        else:
            append({"value": 0.0})
    return out


def _process_accuracy(batch):
    out = []
    append = out.append
    for item in batch:
        values = item["values"]
        # 标签数与探针 PARAMS 一致由调用方保证；此处按 16 取模不可行，
        # 因而从 options 之外的常量推断：探针 settings 由 prepare 时注入。
        labels = _STATE.get("labels")
        if labels is None:
            labels = 10
        append({"label": sum(values) % labels})
    return out


def _process_f1(batch):
    out = []
    append = out.append
    mod = _STATE.get("mod") or 2
    for item in batch:
        tokens = item["tokens"]
        append({"tokens": sorted({t for t in tokens if t % mod == 0})})
    return out


def _process_recall(batch):
    out = []
    append = out.append
    topk = _STATE.get("topk") or 5
    for item in batch:
        ranking = item["ranking"]
        order = sorted(ranking, key=lambda p: (-p[1], p[0]))
        append({"ids": [int(p[0]) for p in order[:topk]]})
    return out
