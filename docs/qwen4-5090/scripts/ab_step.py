"""Fixed A/B probe for server-config changes: per-step time is the primary metric.

For each prompt (6 chat + 10 GSM8K, greedy, 1024 tokens, cc=1) via streaming /generate:
  ms/step = (t_last - t_first) / (spec_verify_ct - 1)   (decode only, prefill excluded)
Reports median ms/step, pooled AL and median decode tok/s.
"""
import json, os, statistics, sys, time, urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from al_bench import CHAT, prompts  # noqa: E402

URL = "http://127.0.0.1:30000"


def one(text, n):
    body = {"text": text, "sampling_params": {"max_new_tokens": n, "temperature": 0.0}, "stream": True}
    req = urllib.request.Request(URL + "/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t_first = t_last = None; meta = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            d = json.loads(line[5:]); now = time.perf_counter()
            t_first = t_first or now; t_last = now; meta = d["meta_info"]
    return meta["completion_tokens"], meta["spec_verify_ct"], t_last - t_first


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(sys.argv[1], trust_remote_code=True)
    label = sys.argv[2] if len(sys.argv) > 2 else ""
    ps = [("chat", p) for p in CHAT] + [("gsm8k", p) for p in prompts("gsm8k", 10)]
    one("hi", 16)
    rows = []
    for cat, p in ps:
        t = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
        n, v, dt = one(t, 1024)
        rows.append((cat, n, v, dt * 1000 / max(v - 1, 1), (n - 1) / dt))
    for cat in ("chat", "gsm8k"):
        r = [x for x in rows if x[0] == cat]
        print(f"{label:10s} {cat:6s} ms/step median={statistics.median(x[3] for x in r):.2f} "
              f"AL={sum(x[1] for x in r) / sum(x[2] for x in r):.2f} tok/s median={statistics.median(x[4] for x in r):.1f}")
    print(f"{label:10s} ALL    ms/step median={statistics.median(x[3] for x in rows):.2f} "
          f"min={min(x[3] for x in rows):.2f} max={max(x[3] for x in rows):.2f}")


if __name__ == "__main__":
    main()
