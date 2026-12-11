"""实验脚本：采集报告需要的数据，输出 Markdown 表格。

    python -X utf8 experiments/bench.py

覆盖四组实验：
  E1 索引规模与构建开销（文档数 4/8/12）
  E2 单次查询的耗时分解（陷门/云端/验证/解密）
  E3 AI 关键词扩展对召回率与准确率的影响
  E4 结果验证的安全有效性（三类篡改 + 未授权访问）
"""

from __future__ import annotations

import json
import platform
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from se.cloud import CloudServer                                   # noqa: E402
from se.config import CORPUS_DIR, Settings                          # noqa: E402
from se.index.tokenizer import Tokenizer                           # noqa: E402
from tests.helpers import System                                   # noqa: E402

QUERIES = ["糖尿病", "视网膜病变", "逾期", "反洗钱", "欺诈交易", "血糖"]


def load_corpus(limit: int | None = None) -> dict:
    files = sorted(CORPUS_DIR.glob("*.txt"))
    if limit:
        files = files[:limit]
    return {p.name: p.read_text(encoding="utf-8") for p in files}


def ground_truth(docs: dict, query: str) -> set:
    """朴素真值：明文包含该查询词（归一化后）即算相关。"""
    return {name for name, text in docs.items() if query in Tokenizer.normalize(text)}


def f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------- E1
def experiment_scale(tmp_root: Path) -> list[dict]:
    rows = []
    for n in (4, 8, 12):
        docs = load_corpus(n)
        base = tmp_root / f"n{n}"
        t0 = time.perf_counter()
        system = System(base, Settings(), docs, grant=False)
        build_ms = (time.perf_counter() - t0) * 1000
        payload = system.cloud.get_index()
        cipher_bytes = sum(v["size"] for v in system.cloud.manifest().values())
        plain_bytes = sum(len(t.encode("utf-8")) for t in docs.values())
        rows.append({
            "docs": len(docs),
            "keywords": payload["meta"]["keyword_count"],
            "build_ms": round(build_ms, 1),
            "index_kb": round(len(json.dumps(payload)) / 1024, 1),
            "plain_kb": round(plain_bytes / 1024, 1),
            "cipher_kb": round(cipher_bytes / 1024, 1),
            "expansion": round((cipher_bytes - plain_bytes) / plain_bytes * 100, 1),
        })
    return rows


# ---------------------------------------------------------------- E2
def experiment_latency(tmp_root: Path) -> list[dict]:
    docs = load_corpus()
    system = System(tmp_root / "lat", Settings(), docs)
    timings = {k: [] for k in ("trapdoor_ms", "cloud_ms", "verify_ms", "decrypt_ms", "total_ms")}
    for query in QUERIES:
        for _ in range(3):
            res = system.user.search(query, limit=5)
            for key in timings:
                timings[key].append(res["timing"][key])
    return [{"query": " / ".join(QUERIES[:3]) + " …",
             **{k: round(statistics.mean(v), 2) for k, v in timings.items()},
             "p95_total": round(sorted(timings["total_ms"])[int(len(timings["total_ms"]) * 0.95) - 1], 2)}]


# ---------------------------------------------------------------- E3
def experiment_expansion(tmp_root: Path) -> list[dict]:
    docs = load_corpus()
    rows = []
    for enabled in (False, True):
        base = tmp_root / ("exp_on" if enabled else "exp_off")
        settings = Settings(expansion_enabled=enabled)
        system = System(base, settings, docs)
        tp = fp = fn = 0
        hit_count = 0
        for query in QUERIES:
            truth = ground_truth(docs, query)
            res = system.user.search(query, limit=20)
            got = {d["filename"] for d in res["documents"]}
            tp += len(got & truth)
            fp += len(got - truth)
            fn += len(truth - got)
            hit_count += len(got)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        rows.append({
            "expansion": "开" if enabled else "关",
            "avg_hits": round(hit_count / len(QUERIES), 1),
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1(precision, recall), 3),
        })
    return rows


# ---------------------------------------------------------------- E4
def experiment_security(tmp_root: Path) -> list[dict]:
    docs = load_corpus()
    system = System(tmp_root / "sec", Settings(), docs)
    user, cloud = system.user, system.cloud
    rows = []

    ok = 0
    for _ in range(5):
        bundle = cloud.search(user.trapdoor("糖尿病"), "full")
        bad = CloudServer.tamper_truncate_bundle(bundle, keep=1)
        ok += 0 if user.verify(bad)["ok"] else 1
    rows.append({"attack": "截断结果（漏返回）", "trials": 5, "detected": ok})

    ok = 0
    for i in range(5):
        victim = cloud.search(user.trapdoor("糖尿病"), "full")["hits"][0]
        cloud.tamper_drop_posting(victim)
        ok += 0 if user.verify(cloud.search(user.trapdoor("血糖"), "full"))["ok"] else 1
        cloud.restore_index()
    rows.append({"attack": "删改倒排条目", "trials": 5, "detected": ok})

    ok = 0
    for _ in range(5):
        payload = cloud.get_index()
        payload["root"] = "ab" * 32
        cloud.tamper_forge_index(payload)
        ok += 0 if user.verify(cloud.search(user.trapdoor("糖尿病"), "full"))["ok"] else 1
        cloud.restore_index()
    rows.append({"attack": "伪造索引根", "trials": 5, "detected": ok})

    denied = 0
    for _ in range(5):
        intruder = system.new_user()
        try:
            cloud.search(intruder.trapdoor("糖尿病"))
        except PermissionError:
            denied += 1
    rows.append({"attack": "未授权用户检索", "trials": 5, "detected": denied})
    return rows


# ---------------------------------------------------------------- 输出
def to_markdown(scale, latency, expansion, security) -> str:
    lines = [
        "# 实验数据（由 experiments/bench.py 自动生成）",
        "",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 运行环境：Python {platform.python_version()} / {platform.platform()}",
        f"- 语料：data/corpus 共 {len(list(CORPUS_DIR.glob('*.txt')))} 篇中文医疗+金融文档",
        "",
        "## E1 索引规模与构建开销",
        "",
        "| 文档数 | 关键词条目 | 构建耗时(ms) | 索引大小(KB) | 明文(KB) | 密文(KB) | 密文膨胀 |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in scale:
        lines.append(f"| {r['docs']} | {r['keywords']} | {r['build_ms']} | {r['index_kb']} | "
                     f"{r['plain_kb']} | {r['cipher_kb']} | {r['expansion']}% |")

    lines += [
        "",
        "## E2 单次查询耗时分解（多次取均值）",
        "",
        "| 陷门生成(ms) | 云端检索+证明(ms) | 验证+上链(ms) | 解密(ms) | 总计(ms) | p95 总计(ms) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in latency:
        lines.append(f"| {r['trapdoor_ms']} | {r['cloud_ms']} | {r['verify_ms']} | "
                     f"{r['decrypt_ms']} | {r['total_ms']} | {r['p95_total']} |")

    lines += [
        "",
        "## E3 AI 关键词扩展的效果（真值 = 明文包含查询词）",
        "",
        "| 扩展 | 平均命中 | 准确率 P | 召回率 R | F1 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in expansion:
        lines.append(f"| {r['expansion']} | {r['avg_hits']} | {r['precision']} | "
                     f"{r['recall']} | {r['f1']} |")

    lines += [
        "",
        "## E4 结果验证的有效性",
        "",
        "| 攻击类型 | 试验次数 | 检出次数 | 检出率 |",
        "| --- | --- | --- | --- |",
    ]
    for r in security:
        lines.append(f"| {r['attack']} | {r['trials']} | {r['detected']} | "
                     f"{r['detected'] / r['trials'] * 100:.0f}% |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    tmp_root = Path(tempfile.mkdtemp(prefix="se-bench-"))
    try:
        print("E1 索引规模实验…")
        scale = experiment_scale(tmp_root)
        print("E2 查询耗时实验…")
        latency = experiment_latency(tmp_root)
        print("E3 关键词扩展实验…")
        expansion = experiment_expansion(tmp_root)
        print("E4 安全验证实验…")
        security = experiment_security(tmp_root)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    md = to_markdown(scale, latency, expansion, security)
    out = Path(__file__).resolve().parent.parent / "docs" / "实验数据.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    print()
    print(md)
    print(f"已写入 {out}")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")   # type: ignore[attr-defined]
    except Exception:
        pass
    main()
