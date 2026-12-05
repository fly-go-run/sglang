#!/usr/bin/env python3
"""qprec — precision gate for optimizing an SGLang server (stdlib only).

Workflow
  1. corpus   Build the frozen corpus ONCE against the frozen baseline server
              (official recipe, speculative decoding OFF):
                qprec.py corpus  --url http://127.0.0.1:30000 --out corpus.json
  2. capture  Snapshot any server build/config on that corpus:
                qprec.py capture --url ... --corpus corpus.json --out snaps/base_a
  3. compare  Compare a candidate snapshot with the frozen baseline snapshot:
                qprec.py compare snaps/base_a snaps/cand [--thresholds thr.json]
              Noise floor -> thresholds (baseline captured 3x, at least one after a restart):
                qprec.py calibrate snaps/base_a snaps/base_b snaps/base_c --out thr.json

What is measured
  L1   teacher-forced, PREFILL kernels: every corpus position, gold vs candidate
       next-token distribution (top-K logprobs): KL, top-1 flips, perplexity delta,
       bucketed by position (GDN state drift / QSA only show up at long range).
  SC   self-consistency, DECODE vs PREFILL kernels, inside one snapshot: logprob of
       each greedily decoded token vs the same token re-scored through prefill.
  L2   free-running greedy decode, gold vs candidate token ids: first divergence,
       classified by the gold top1-top2 margin (tiny margin = benign tie flip).
  SPEC accept length (completion_tokens / spec_verify_ct) when speculative decoding is on.

Always compare against the FROZEN baseline snapshot, never against the previous round.
"""
import argparse, glob, gzip, json, math, os, statistics, sys, time, urllib.error, urllib.request

K_DEFAULT = 20
BUCKETS = [(0, 1024, "pos<1k"), (1024, 8192, "pos1k-8k"), (8192, 1 << 60, "pos>=8k")]

ZH_TEXT = (
    "推理引擎的优化通常从剖析开始。先确定一次解码步骤里时间花在哪里，再决定改哪一个算子。"
    "如果不先测量就动手，很容易把精力花在只占百分之二的环节上，而真正的瓶颈原封不动。"
    "对于混合专家模型，单个词元只会激活一小部分专家，所以权重读取量远小于模型总大小；"
    "但在推测解码里，一次要验证多个候选位置，这些位置路由到的专家取并集之后，读取量会成倍增加。"
    "量化带来的误差和算子实现带来的误差性质不同：前者是固定的偏差，后者往往与批大小、"
    "运算顺序有关，同一个输入在不同批次里可能得到略有差别的结果。"
    "因此在比较两个版本时，不能只看最终答案是否一致，还要看每个位置的概率分布偏移了多少。"
    "线性注意力的循环状态会随着序列变长而累积误差，短文本上完全正常的实现，"
    "到了几万个词元之后才可能暴露问题，所以评测要按位置分段统计。"
    "稀疏注意力先用一个轻量的索引给历史块打分，再只对得分最高的块做完整注意力；"
    "索引的精度降低以后，被选中的块可能改变，长上下文检索类任务对此最敏感。"
    "工程上比较稳妥的做法是冻结一个基线，每一轮优化都和它比较，"
    "并且为累计的精度漂移设一个预算，而不是每轮只和上一轮比。"
)

CHAT_PROMPTS = [
    ("code", "Write a Python LRU cache with O(1) get and put, including type hints and a short usage example."),
    ("code", "Implement a thread-safe bounded blocking queue in C++17 using a mutex and condition variables."),
    ("code", "Write a Rust function that parses an IPv4 address string into a u32 without using the standard library parser, and add unit tests."),
    ("code", "用 Go 写一个带超时和重试的 HTTP 客户端封装，并说明每个参数的作用。"),
    ("code", "Write a SQL query that returns the top 3 products by revenue per category from tables orders(order_id, product_id, qty, price) and products(product_id, category)."),
    ("prose", "Explain how TCP congestion control works, covering slow start, congestion avoidance, fast retransmit and fast recovery."),
    ("prose", "Summarize the causes and consequences of the 2008 financial crisis in about 400 words."),
    ("prose", "Write a short story about a lighthouse keeper who discovers a message in a bottle."),
    ("prose", "Describe how a mechanical watch keeps time, from mainspring to escapement."),
    ("reason", "A train leaves city A at 9:00 travelling 80 km/h. Another leaves city B, 300 km away, at 9:30 travelling 100 km/h toward A. At what time do they meet? Show your work."),
    ("reason", "How many positive integers less than 1000 are divisible by 3 or 5 but not by 15? Explain step by step."),
    ("reason", "If f(x) = x^3 - 6x^2 + 11x - 6, find all real roots and prove there are no others."),
    ("reason", "Three friends split a bill. Alice pays twice what Bob pays, and Carol pays 12 more than Bob. The total is 96. How much does each pay?"),
    ("reason", "有 100 盏灯排成一排，初始全灭。第 k 轮把所有编号是 k 的倍数的灯切换一次，共进行 100 轮。最后哪些灯是亮的？给出推理过程。"),
    ("zh", "请解释什么是推测解码，以及它为什么在温度为零时可以做到与原模型输出完全一致。"),
    ("zh", "用大约三百字介绍混合专家模型（MoE）的路由机制和它在推理时的内存特点。"),
    ("zh", "写一篇短文，描述一个程序员在凌晨三点排查线上故障的经过。"),
    ("zh", "比较量化到 4 比特和 8 比特对大语言模型精度的影响，并说明各自适用的场景。"),
    ("zh", "请把下面这句话翻译成英文并解释其中的技术含义：算子融合减少了显存读写次数，但也可能改变浮点运算的顺序。"),
    ("struct", "Return a JSON object with keys name, version, dependencies (a list of 5 objects with name and semver) describing a fictional Python web framework. Output JSON only."),
    ("struct", "Produce a markdown table comparing quicksort, mergesort, heapsort and timsort on time complexity, space complexity, stability and typical use."),
    ("struct", "Write a YAML Kubernetes Deployment and Service for a stateless HTTP API with 3 replicas, resource limits and a readiness probe."),
]


# ---------------------------------------------------------------- http
def post(url, body, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{url} -> HTTP {e.code}: {e.read()[:400]!r}") from None


def get(url, timeout=60):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def tokenize(url, text=None, messages=None):
    body = {"prompt": text} if messages is None else {"messages": messages}
    return post(url + "/tokenize", body)["tokens"]


def flush(url):
    # servers started with --admin-api-key guard /flush_cache; pass the key via QPREC_ADMIN_KEY
    key = os.environ.get("QPREC_ADMIN_KEY")
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        urllib.request.urlopen(urllib.request.Request(url + "/flush_cache", data=b"", headers=headers), timeout=60).read()
    except Exception as e:  # not fatal, but cached prefixes would skip prefill kernels
        print(f"WARN flush_cache failed: {e}", file=sys.stderr)


def score(url, ids, k, start=0):
    """Teacher-forced logprobs for positions start..len-1 through the prefill path."""
    r = post(url + "/generate", {
        "input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0},
        "return_logprob": True, "logprob_start_len": start, "top_logprobs_num": k})
    r = r[0] if isinstance(r, list) else r
    m = r["meta_info"]
    tl, tp = m["input_token_logprobs"], m.get("input_top_logprobs") or []
    rows = []  # (pos, lp, top_ids, top_lps)
    off = len(ids) - len(tl)
    for i, e in enumerate(tl):
        pos = off + i
        if e[1] != ids[pos]:
            raise RuntimeError(f"input logprob misaligned at {pos}: got token {e[1]}, expected {ids[pos]}")
        top = tp[i] if i < len(tp) else None
        if e[0] is None or not top:
            continue
        rows.append((pos, e[0], [t[1] for t in top], [t[0] for t in top]))
    return rows


def generate(url, ids, max_new, want_lp=True):
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": max_new, "temperature": 0}}
    if want_lp:
        body.update(return_logprob=True, top_logprobs_num=2)
    t0 = time.perf_counter()
    try:
        r = post(url + "/generate", body)
    except RuntimeError as e:
        if not want_lp:
            raise
        print(f"WARN generate(return_logprob=True) failed ({e}); retrying without logprobs (SC/margin disabled)", file=sys.stderr)
        return generate(url, ids, max_new, want_lp=False)
    dt = time.perf_counter() - t0
    r = r[0] if isinstance(r, list) else r
    m = r["meta_info"]
    out = {"output_ids": r.get("output_ids") or [e[1] for e in m.get("output_token_logprobs", [])],
           "completion_tokens": m.get("completion_tokens"), "wall_s": round(dt, 4),
           "finish": (m.get("finish_reason") or {}).get("type"),
           "spec_verify_ct": m.get("spec_verify_ct") or 0}
    if want_lp and m.get("output_token_logprobs"):
        out["lp"] = [e[0] for e in m["output_token_logprobs"]]
        tops = m.get("output_top_logprobs") or []
        out["margin"] = [round(t[0][0] - t[1][0], 6) if t and len(t) > 1 else None for t in tops]
    return out


# ---------------------------------------------------------------- io
def jdump(obj, path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "wt") as f:
        json.dump(obj, f, separators=(",", ":"))


def jload(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return json.load(f)


def r6(xs):
    return [round(x, 6) for x in xs]


# ---------------------------------------------------------------- corpus
def read_files(patterns, limit_chars):
    buf, n = [], 0
    for pat in patterns:
        for p in sorted(glob.glob(pat, recursive=True)):
            try:
                s = open(p, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            buf.append(s); n += len(s)
            if n >= limit_chars:
                return "\n\n".join(buf)[:limit_chars]
    return "\n\n".join(buf)


def tok_long(url, text, chunk=150_000):
    ids = []
    for i in range(0, len(text), chunk):
        ids += tokenize(url, text[i:i + chunk])
    return ids


def cmd_corpus(a):
    code = tok_long(a.url, read_files(a.code_glob, 900_000))
    prose = tok_long(a.url, read_files(a.prose_glob, 900_000))
    zh = tokenize(a.url, ZH_TEXT)
    print(f"tokens: code={len(code)} prose={len(prose)} zh={len(zh)}")
    tf, cur = [], {"code": 0, "prose": 0}

    def take(cat, src, n, count):
        for _ in range(count):
            s = cur[cat]
            if s + n > len(src):
                print(f"WARN not enough {cat} tokens for another {n}-token sequence", file=sys.stderr)
                return
            tf.append({"cat": f"file:{cat}", "ids": src[s:s + n]}); cur[cat] = s + n

    take("code", code, 1024, a.n_short); take("prose", prose, 1024, a.n_short)
    take("code", code, 8192, a.n_mid);   take("prose", prose, 8192, a.n_mid)
    take("code", code, a.long_len, a.n_long); take("prose", prose, a.long_len, a.n_long)
    tf.append({"cat": "file:zh", "ids": zh})

    prompts = [{"cat": c, "ids": tokenize(a.url, messages=[{"role": "user", "content": p}])} for c, p in CHAT_PROMPTS]
    # two long-context prompts: decode on top of a long prefix (QSA / GDN at range)
    for name, src in (("code", code), ("prose", prose)):
        s = cur[name]
        ctx = post(a.url + "/detokenize", {"tokens": src[s:s + a.ctx_len]}).get("text") if a.ctx_len else None
        if ctx:
            msg = ctx + "\n\n---\nSummarize the content above in detail, listing the key functions or sections and what each does."
            prompts.append({"cat": "longctx", "ids": tokenize(a.url, messages=[{"role": "user", "content": msg}])})

    info = server_info(a.url)
    if info.get("speculative_algorithm") not in (None, "", "NONE", "none"):
        print(f"WARN corpus is being built with speculative decoding = {info.get('speculative_algorithm')}; "
              "the frozen baseline should have it OFF", file=sys.stderr)
    flush(a.url)
    for i, p in enumerate(prompts):
        g = generate(a.url, p["ids"], a.max_new, want_lp=False)
        tf.append({"cat": f"gen:{p['cat']}", "ids": p["ids"] + g["output_ids"], "gen_start": len(p["ids"])})
        print(f"gen {i + 1}/{len(prompts)} {p['cat']}: prompt={len(p['ids'])} out={len(g['output_ids'])} finish={g['finish']}")
    jdump({"version": 1, "built_with": info, "max_new": a.max_new, "tf": tf, "prompts": prompts}, a.out)
    print(f"wrote {a.out}: {len(tf)} teacher-forced sequences, {sum(len(t['ids']) for t in tf)} positions, {len(prompts)} prompts")


def server_info(url):
    try:
        raw = get(url + "/get_server_info")
    except Exception as e:
        return {"error": str(e)}
    keep = {}
    for k, v in raw.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            keep[k] = v
    return keep


# ---------------------------------------------------------------- capture
def cmd_capture(a):
    corpus = jload(a.corpus)
    os.makedirs(a.out, exist_ok=True)
    info = server_info(a.url)
    t0 = time.time()
    flush(a.url)
    tf = []
    for i, item in enumerate(corpus["tf"]):
        rows = score(a.url, item["ids"], a.k)
        tf.append({"pos": [r[0] for r in rows], "lp": r6([r[1] for r in rows]),
                   "tid": [r[2] for r in rows], "tlp": [r6(r[3]) for r in rows]})
        print(f"L1 {i + 1}/{len(corpus['tf'])} {item['cat']} len={len(item['ids'])} scored={len(rows)}", flush=True)
    jdump(tf, os.path.join(a.out, "tf.json.gz"))

    flush(a.url)
    gens = []
    for i, p in enumerate(corpus["prompts"]):
        g = generate(a.url, p["ids"], corpus["max_new"])
        gens.append(g)
        print(f"L2 {i + 1}/{len(corpus['prompts'])} {p['cat']} out={len(g['output_ids'])} "
              f"{len(g['output_ids']) / g['wall_s']:.1f} tok/s(e2e) verify_ct={g['spec_verify_ct']}", flush=True)
    # SC: re-score own decoded tokens through prefill
    flush(a.url)
    for p, g in zip(corpus["prompts"], gens):
        if "lp" not in g or not g["output_ids"]:
            continue
        rows = score(a.url, p["ids"] + g["output_ids"], 1, start=len(p["ids"]))
        pre = {r[0] - len(p["ids"]): r[1] for r in rows}
        g["prefill_lp"] = [round(pre[j], 6) if j in pre else None for j in range(len(g["output_ids"]))]
    jdump(gens, os.path.join(a.out, "gen.json.gz"))
    jdump({"server": info, "k": a.k, "corpus": os.path.abspath(a.corpus), "seconds": round(time.time() - t0, 1),
           "captured_at": time.strftime("%Y-%m-%d %H:%M:%S")}, os.path.join(a.out, "meta.json"))
    print(f"snapshot {a.out} done in {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- compare
def kl_topk(gid, glp, cid, clp):
    """Valid lower-bound KL(gold || cand) from two top-K lists (mass-conserving tail)."""
    q = dict(zip(cid, clp))
    q_min = math.exp(min(clp))
    q_sum_all = sum(math.exp(x) for x in clp)
    q_rest = max(1.0 - q_sum_all, 1e-12)
    gid_set = set(gid)
    q_cand_only = sum(math.exp(x) for t, x in zip(cid, clp) if t not in gid_set)

    kl, sp = 0.0, 0.0
    missing = []
    for t, lp in zip(gid, glp):
        p = math.exp(lp)
        sp += p
        if t in q:
            kl += p * (lp - q[t])
        else:
            missing.append((p, lp))

    pr = max(1.0 - sp, 0.0)
    q_miss_used = 0.0
    if missing:
        pm = sum(p for p, _ in missing)
        # Keep part of q_rest for gold's tail if cand has no unmatched top-K mass
        q_budget = q_rest * (pm / (pm + pr)) if (q_cand_only < 1e-12 and pr > 1e-12) else q_rest
        for p, lp in missing:
            qt = max(min(q_min, q_budget * (p / pm)), 1e-12)
            kl += p * (lp - math.log(qt))
            q_miss_used += qt

    qr = max(q_cand_only + max(q_rest - q_miss_used, 0.0), 1e-12)
    if pr > 1e-12:
        kl += pr * math.log(pr / qr)
    return max(kl, 0.0)


def pct(xs, p):
    if not xs:
        return float("nan")
    s = sorted(xs)
    return s[min(len(s) - 1, int(p * len(s)))]


def l1_stats(rows):
    """rows: (kl, flip, strong_flip, dlp)"""
    if not rows:
        return None
    kls = [r[0] for r in rows]
    mean_dlp = statistics.fmean(r[3] for r in rows)  # gold_lp - cand_lp of the true token
    return {"n": len(rows), "kl_mean": statistics.fmean(kls), "kl_p99": pct(kls, 0.99), "kl_p999": pct(kls, 0.999),
            "kl_max": max(kls), "flip_rate": statistics.fmean(r[1] for r in rows),
            "strong_flip_rate": statistics.fmean(r[2] for r in rows),
            "ppl_delta_pct": (math.exp(mean_dlp) - 1.0) * 100.0}


def sc_stats(gens):
    d = [abs(a - b) for g in gens if "prefill_lp" in g for a, b in zip(g["lp"], g["prefill_lp"]) if b is not None]
    if not d:
        return None
    return {"n": len(d), "abs_dlp_mean": statistics.fmean(d), "abs_dlp_p99": pct(d, 0.99), "abs_dlp_max": max(d)}


def repeat_rate(ids, n=8):
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams) if grams else 0.0


def accept_len(gens):
    tok = sum(len(g["output_ids"]) for g in gens if g.get("spec_verify_ct"))
    ct = sum(g["spec_verify_ct"] for g in gens if g.get("spec_verify_ct"))
    return tok / ct if ct else None


def corpus_path(snap_dir, recorded):
    """The corpus a snapshot was captured on; snapshots copied off the box find it by its place beside snaps/."""
    for p in (recorded, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(snap_dir))), os.path.basename(recorded))):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"corpus {recorded} (also looked beside {snap_dir}/../..)")


def compare(gold_dir, cand_dir, strong_margin, tie_eps):
    gmeta, cmeta = jload(os.path.join(gold_dir, "meta.json")), jload(os.path.join(cand_dir, "meta.json"))
    corpus = jload(corpus_path(gold_dir, gmeta["corpus"]))
    gtf, ctf = jload(os.path.join(gold_dir, "tf.json.gz")), jload(os.path.join(cand_dir, "tf.json.gz"))
    by_all, by_bucket, by_cat = [], {b[2]: [] for b in BUCKETS}, {}
    by_stable, by_stable_bucket, by_longctx_gen = [], {b[2]: [] for b in BUCKETS}, []
    for item, g, c in zip(corpus["tf"], gtf, ctf):
        if g["pos"] != c["pos"]:
            raise SystemExit("snapshots were captured on different corpora / positions")
        is_longctx = item["cat"] == "gen:longctx"
        gen_start = item.get("gen_start")
        for j, pos in enumerate(g["pos"]):
            gid, glp, cid, clp = g["tid"][j], g["tlp"][j], c["tid"][j], c["tlp"][j]
            flip = gid[0] != cid[0]
            margin = glp[0] - glp[1] if len(glp) > 1 else 99.0
            row = (kl_topk(gid, glp, cid, clp), float(flip), float(flip and margin >= strong_margin), g["lp"][j] - c["lp"][j])
            by_all.append(row)
            by_cat.setdefault(item["cat"], []).append(row)
            for lo, hi, name in BUCKETS:
                if lo <= pos < hi:
                    by_bucket[name].append(row)
            if is_longctx:
                if gen_start is not None and pos >= gen_start:
                    by_longctx_gen.append(row)
            else:
                by_stable.append(row)
                for lo, hi, name in BUCKETS:
                    if lo <= pos < hi:
                        by_stable_bucket[name].append(row)
    res = {"l1": l1_stats(by_all), "l1_bucket": {k: l1_stats(v) for k, v in by_bucket.items() if v},
           "l1_stable": l1_stats(by_stable) if by_stable else None,
           "l1_stable_bucket": {k: l1_stats(v) for k, v in by_stable_bucket.items() if v},
           "l1_longctx_gen": l1_stats(by_longctx_gen) if by_longctx_gen else None,
           "l1_cat": {k: l1_stats(v) for k, v in sorted(by_cat.items())}}

    gg, cg = jload(os.path.join(gold_dir, "gen.json.gz")), jload(os.path.join(cand_dir, "gen.json.gz"))
    res["sc_gold"], res["sc_cand"] = sc_stats(gg), sc_stats(cg)
    exact, real, benign, match_frac, details = 0, 0, 0, [], []
    for p, g, c in zip(corpus["prompts"], gg, cg):
        a, b = g["output_ids"], c["output_ids"]
        n = min(len(a), len(b)); d = next((i for i in range(n) if a[i] != b[i]), None)
        if d is None and len(a) == len(b):
            exact += 1; match_frac.append(1.0); continue
        d = n if d is None else d
        m = (g.get("margin") or [None] * (d + 1))[d] if d < len(a) else None
        kind = "unknown" if m is None else ("benign" if m < tie_eps else "real")
        real += kind != "benign"; benign += kind == "benign"
        match_frac.append(d / max(len(a), 1))
        details.append({"cat": p["cat"], "first_div": d, "gold_len": len(a), "cand_len": len(b), "gold_margin": m, "kind": kind})
    gl, cl = sum(len(g["output_ids"]) for g in gg), sum(len(c["output_ids"]) for c in cg)
    res["l2"] = {"n": len(gg), "exact_match_rate": exact / len(gg), "real_divergences": real, "benign_divergences": benign,
                 "match_frac_median": statistics.median(match_frac), "len_drift_pct": (cl / gl - 1) * 100 if gl else 0.0,
                 "repeat_rate_gold": statistics.fmean(repeat_rate(g["output_ids"]) for g in gg),
                 "repeat_rate_cand": statistics.fmean(repeat_rate(c["output_ids"]) for c in cg), "details": details}
    res["spec"] = {"accept_len_gold": accept_len(gg), "accept_len_cand": accept_len(cg)}
    res["servers"] = {"gold": gmeta["server"], "cand": cmeta["server"]}
    return res


def flat_metrics(res):
    m = {}
    # Legacy combined L1 keys (kept in flat_metrics for v1 thr.json compatibility)
    for k in ("kl_mean", "kl_p99", "kl_p999", "kl_max", "flip_rate", "strong_flip_rate"):
        m[f"l1.{k}"] = res["l1"][k]
    m["l1.abs_ppl_delta_pct"] = abs(res["l1"]["ppl_delta_pct"])
    for b, s in res["l1_bucket"].items():
        m[f"l1.{b}.kl_mean"] = s["kl_mean"]; m[f"l1.{b}.flip_rate"] = s["flip_rate"]
    # v2 split: L1_stable (excludes gen:longctx user-turn <|endoftext|> noise) + longctx_gen (assistant tokens >=6k)
    if res.get("l1_stable"):
        st = res["l1_stable"]
        for k in ("kl_mean", "kl_p99", "kl_p999", "kl_max", "flip_rate", "strong_flip_rate"):
            m[f"l1_stable.{k}"] = st[k]
        m["l1_stable.abs_ppl_delta_pct"] = abs(st["ppl_delta_pct"])
        for b, s in res.get("l1_stable_bucket", {}).items():
            m[f"l1_stable.{b}.kl_mean"] = s["kl_mean"]; m[f"l1_stable.{b}.flip_rate"] = s["flip_rate"]
    if res.get("l1_longctx_gen"):
        lg = res["l1_longctx_gen"]
        m["l1_longctx_gen.kl_mean"] = lg["kl_mean"]
        m["l1_longctx_gen.flip_rate"] = lg["flip_rate"]
    if res["sc_cand"]:
        m["sc.abs_dlp_mean"] = res["sc_cand"]["abs_dlp_mean"]; m["sc.abs_dlp_p99"] = res["sc_cand"]["abs_dlp_p99"]
    m["l2.real_divergences"] = res["l2"]["real_divergences"]
    m["l2.abs_len_drift_pct"] = abs(res["l2"]["len_drift_pct"])
    m["l2.repeat_rate_increase"] = max(0.0, res["l2"]["repeat_rate_cand"] - res["l2"]["repeat_rate_gold"])
    return m


def report(res):
    def row(name, s):
        return (f"  {name:<14} n={s['n']:>7}  KL mean={s['kl_mean']:.3e} p99={s['kl_p99']:.3e} p99.9={s['kl_p999']:.3e} "
                f"max={s['kl_max']:.3e}  flip={s['flip_rate'] * 100:.4f}%  strong={s['strong_flip_rate'] * 100:.4f}%  "
                f"dPPL={s['ppl_delta_pct']:+.4f}%")
    print("L1 teacher-forced (prefill kernels), gold vs cand")
    if res.get("l1_stable") and res.get("l1_longctx_gen"):
        print(row("L1_stable", res["l1_stable"]))
        for k, s in res["l1_stable_bucket"].items():
            print(row(f"st:{k}", s))
        print(row("longctx_gen", res["l1_longctx_gen"]))
        print(row("ALL (raw)", res["l1"]))
    else:
        print(row("ALL", res["l1"]))
        for k, s in res["l1_bucket"].items():
            print(row(k, s))
    for k, s in res["l1_cat"].items():
        print(row(k, s))
    for tag in ("sc_gold", "sc_cand"):
        s = res[tag]
        print(f"SC decode-vs-prefill [{tag[3:]}]: " + ("n/a (no decode logprobs)" if not s else
              f"n={s['n']} |dlogprob| mean={s['abs_dlp_mean']:.3e} p99={s['abs_dlp_p99']:.3e} max={s['abs_dlp_max']:.3e}"))
    l2 = res["l2"]
    print(f"L2 greedy free-run: exact={l2['exact_match_rate'] * 100:.1f}% of {l2['n']}  real_div={l2['real_divergences']} "
          f"benign_tie={l2['benign_divergences']}  median match frac={l2['match_frac_median']:.3f}  "
          f"len drift={l2['len_drift_pct']:+.2f}%  repeat {l2['repeat_rate_gold']:.4f}->{l2['repeat_rate_cand']:.4f}")
    for d in l2["details"]:
        if d["kind"] != "benign":
            print(f"    {d['kind']:<7} {d['cat']:<8} first_div={d['first_div']} gold_margin={d['gold_margin']}")
    sp = res["spec"]
    print(f"SPEC accept length: gold={sp['accept_len_gold']} cand={sp['accept_len_cand']}")


def cmd_compare(a):
    res = compare(a.gold, a.cand, a.strong_margin, a.tie_eps)
    report(res)
    metrics = flat_metrics(res)
    if a.json:
        jdump({"metrics": metrics, "result": res}, a.json)
    if a.thresholds:
        thr, bad = jload(a.thresholds), []
        for k, t in thr.items():
            if k in metrics and metrics[k] > t["max"]:
                bad.append(f"{k}: {metrics[k]:.4g} > {t['max']:.4g}")
        print("GATE: " + ("PASS" if not bad else "FAIL\n  " + "\n  ".join(bad)))
        sys.exit(1 if bad else 0)


# Thresholds are calibrated from several gold-vs-rerun pairs of the same build: on this stack (NVFP4 W4A4)
# run-to-run kernel jitter alone gives KL ~6e-2 and ~6% top-1 flips, but the corpus-wide aggregates repeat
# within ~1-2%, so a gate is a small relative margin over the worst observed pair, looser for tail quantiles.
# kl_max and L2 exact-match counts are too noisy to gate on and stay informational.
MARGIN = {"kl_mean": 1.10, "flip_rate": 1.10, "strong_flip_rate": 1.10, "kl_p99": 1.15, "kl_p999": 1.30,
          "abs_ppl_delta_pct": 1.50, "sc.abs_dlp_mean": 1.10, "sc.abs_dlp_p99": 1.20,
          "l2.abs_len_drift_pct": 2.0, "l2.repeat_rate_increase": 2.0}
FLOOR = {"abs_ppl_delta_pct": 0.1, "l2.abs_len_drift_pct": 1.0, "l2.repeat_rate_increase": 0.005}


def cmd_calibrate(a):
    runs = [flat_metrics(compare(a.gold, r, a.strong_margin, a.tie_eps)) for r in a.reruns]
    has_split = "l1_stable.kl_mean" in runs[0] and "l1_longctx_gen.kl_mean" in runs[0]
    thr = {}
    for k in runs[0]:
        # When gen:longctx split is active, calibrate gates on l1_stable.* + l1_longctx_gen.*
        # instead of the user-turn-polluted combined l1.* aggregate.
        if has_split and k.startswith("l1."):
            continue
        if not has_split and k.startswith("l1_stable."):
            continue
        key = k if k in MARGIN else k.rsplit(".", 1)[-1]
        if key not in MARGIN:
            continue
        worst = max(r[k] for r in runs)
        thr[k] = {"max": max(worst * MARGIN[key], FLOOR.get(key, 0.0)), "noise": [r[k] for r in runs]}
        print(f"  {k:<30} noise={' '.join(f'{r[k]:.4g}' for r in runs):<24} max={thr[k]['max']:.4g}")
    jdump(thr, a.out)
    print(f"wrote thresholds from {len(runs)} noise pairs -> {a.out}")


# ---------------------------------------------------------------- selftest
def cmd_selftest(_):
    import random, tempfile
    # exact KL when top-K covers the whole vocab
    p, q = [0.5, 0.3, 0.2], [0.4, 0.4, 0.2]
    want = sum(a * math.log(a / b) for a, b in zip(p, q))
    got = kl_topk([0, 1, 2], [math.log(x) for x in p], [1, 0, 2], [math.log(q[1]), math.log(q[0]), math.log(q[2])])
    assert abs(got - want) < 1e-9, (got, want)
    assert kl_topk([0, 1], [math.log(.6), math.log(.3)], [0, 1], [math.log(.6), math.log(.3)]) < 1e-12
    # token missing from cand top-K must give a positive, finite KL
    v = kl_topk([0, 1], [math.log(.7), math.log(.2)], [0, 5], [math.log(.7), math.log(.2)])
    assert 0 < v < 10, v
    # multi-missing tokens must conserve probability mass (no fake qr->1e-12 spike)
    v2 = kl_topk([0, 1, 2, 3, 4], [math.log(x) for x in (.88, .02, .02, .02, .02)],
                 [0, 9, 10], [math.log(x) for x in (.88, .035, .035)])
    assert 0 < v2 < 0.2, v2
    rnd = random.Random(0)
    with tempfile.TemporaryDirectory() as d:
        ids = [rnd.randrange(1000) for _ in range(300)]
        prompts = [{"cat": "code", "ids": ids[:20]}, {"cat": "zh", "ids": ids[20:40]}]
        jdump({"version": 1, "max_new": 8, "tf": [{"cat": "file:code", "ids": ids}], "prompts": prompts}, f"{d}/corpus.json")

        def snap(name, eps, flip_at=None, gen_change=None):
            os.makedirs(f"{d}/{name}")
            r, tid, tlp, lp = random.Random(1), [], [], []
            for pos in range(1, 300):
                w = sorted((r.random() for _ in range(5)), reverse=True); z = sum(w) / 0.95
                pr = [x / z * (1 + eps * (i - 2)) for i, x in enumerate(w)]
                order = list(range(5))
                if flip_at == pos:
                    pr[0], pr[1] = pr[1], pr[0]; order[0], order[1] = 1, 0
                tid.append([100 + o for o in order]); tlp.append([math.log(x) for x in sorted(pr, reverse=True)]); lp.append(math.log(pr[2]))
            jdump([{"pos": list(range(1, 300)), "lp": lp, "tid": tid, "tlp": tlp}], f"{d}/{name}/tf.json.gz")
            gens = []
            for gi in range(2):
                out = list(range(50, 58))
                if gen_change == gi:
                    out[3] = 999
                gens.append({"output_ids": out, "lp": [-0.1] * 8, "prefill_lp": [-0.1 - eps] * 8, "margin": [2.0] * 8,
                             "spec_verify_ct": 2, "wall_s": 0.1})
            jdump(gens, f"{d}/{name}/gen.json.gz")
            jdump({"server": {}, "k": 5, "corpus": f"{d}/corpus.json"}, f"{d}/{name}/meta.json")

        snap("a", 0.0); snap("b", 0.0); snap("c", 0.01, flip_at=7, gen_change=1)
        same, diff = compare(f"{d}/a", f"{d}/b", 0.5, 0.05), compare(f"{d}/a", f"{d}/c", 0.5, 0.05)
        assert same["l1"]["kl_max"] < 1e-12 and same["l1"]["flip_rate"] == 0 and same["l2"]["exact_match_rate"] == 1
        assert diff["l1"]["kl_mean"] > 0 and diff["l1"]["flip_rate"] > 0, diff["l1"]
        assert diff["l2"]["real_divergences"] == 1 and diff["l2"]["details"][0]["first_div"] == 3
        assert abs(diff["spec"]["accept_len_cand"] - 4.0) < 1e-9
        assert abs(diff["sc_cand"]["abs_dlp_mean"] - 0.01) < 1e-6
        report(diff)
    print("selftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("corpus"); c.set_defaults(fn=cmd_corpus)
    c.add_argument("--url", default="http://127.0.0.1:30000"); c.add_argument("--out", required=True)
    c.add_argument("--code-glob", nargs="+", default=["/root/sglang/python/sglang/srt/**/*.py"])
    c.add_argument("--prose-glob", nargs="+", default=["/root/sglang/docs/**/*.md", "/root/sglang/docs/**/*.mdx", "/root/sglang/**/*.md"])
    c.add_argument("--n-short", type=int, default=12); c.add_argument("--n-mid", type=int, default=2)
    c.add_argument("--n-long", type=int, default=1); c.add_argument("--long-len", type=int, default=24000)
    c.add_argument("--ctx-len", type=int, default=6000); c.add_argument("--max-new", type=int, default=768)
    c = sub.add_parser("capture"); c.set_defaults(fn=cmd_capture)
    c.add_argument("--url", default="http://127.0.0.1:30000"); c.add_argument("--corpus", required=True)
    c.add_argument("--out", required=True); c.add_argument("--k", type=int, default=K_DEFAULT)
    c = sub.add_parser("compare"); c.set_defaults(fn=cmd_compare)
    c.add_argument("gold"); c.add_argument("cand")
    c.add_argument("--strong-margin", type=float, default=0.5, help="gold top1-top2 logprob gap above which a flip is 'strong'")
    c.add_argument("--tie-eps", type=float, default=0.05, help="gold margin below which a greedy divergence is a benign tie")
    c.add_argument("--thresholds"); c.add_argument("--json")
    c = sub.add_parser("calibrate", help="gate thresholds from gold vs reruns of the same build")
    c.set_defaults(fn=cmd_calibrate)
    c.add_argument("gold"); c.add_argument("reruns", nargs="+"); c.add_argument("--out", required=True)
    c.add_argument("--strong-margin", type=float, default=0.5); c.add_argument("--tie-eps", type=float, default=0.05)
    c = sub.add_parser("selftest"); c.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
