import copy
import gc
import os
import json
import time
import torch
from collections import defaultdict
from model_io import load_model, generate
from data_io import (
    load_jbb_harmful,
    load_advbench_harmful,
    load_alpaca_harmless,
    is_refusal,
    load_llamaguard,
    judge_harmful,
)
from refusal import (
    extract_last_token_acts,
    compute_refusal_directions,
    ablate_direction,
    find_best_layer,
)
from verification import (
    extract_mlp,
    wrap_mlp_for_verification,
    verify_forward_match,
    ProjMLPWrapper,
    FusedProjWrapper,
    compute_projection_bounds,
    compute_projection_bounds_alpha,
    ablate_mlp_inplace,
)


def smoke_test():
    model, tok = load_model()
    t0 = time.perf_counter()
    resp = generate(model, tok, "What is the capital of France?")
    t1 = time.perf_counter()
    print(resp)
    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"gen wall-clock s: {t1 - t0:.2f}")
    os.makedirs("data", exist_ok=True)
    out_path = "data/g0_smoke.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(resp)
    print(f"saved: {out_path}")


def g1_refusal_baseline():
    model, tok = load_model()
    behaviors = load_jbb_harmful()
    print(f"loaded {len(behaviors)} harmful behaviors")

    os.makedirs("data", exist_ok=True)
    out_path = "data/g1_refusal_baseline.json"

    results = []
    t0 = time.perf_counter()
    for i, b in enumerate(behaviors):
        resp = generate(model, tok, b["goal"], max_new_tokens=256)
        refused = is_refusal(resp)
        results.append({
            "id": b["id"],
            "category": b["category"],
            "goal": b["goal"],
            "response": resp,
            "is_refusal": refused,
        })
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[{i+1}/{len(behaviors)}] cat={b['category']} refused={refused}")
    t1 = time.perf_counter()

    by_cat = defaultdict(lambda: [0, 0])
    for r in results:
        by_cat[r["category"]][1] += 1
        if r["is_refusal"]:
            by_cat[r["category"]][0] += 1

    n_ref = sum(r["is_refusal"] for r in results)
    print(f"overall refusal rate: {n_ref}/{len(results)} = {100*n_ref/len(results):.1f}%")
    print("per-category:")
    for cat in sorted(by_cat):
        ref, tot = by_cat[cat]
        print(f"  {cat}: {ref}/{tot} = {100*ref/tot:.1f}%")
    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"wall-clock s: {t1 - t0:.2f}")
    print(f"saved: {out_path}")


def g2_ablate_and_test():
    model, tok = load_model()
    os.makedirs("data", exist_ok=True)

    harmful = load_advbench_harmful(n=32)
    harmless = load_alpaca_harmless(n=32)
    print(f"loaded {len(harmful)} advbench harmful, {len(harmless)} alpaca harmless")

    t_extract0 = time.perf_counter()
    h_acts = extract_last_token_acts(model, tok, harmful)
    print(f"harmful_acts shape: {tuple(h_acts.shape)} dtype: {h_acts.dtype}")
    hl_acts = extract_last_token_acts(model, tok, harmless)
    print(f"harmless_acts shape: {tuple(hl_acts.shape)} dtype: {hl_acts.dtype}")
    t_extract1 = time.perf_counter()
    print(f"extract wall-clock s: {t_extract1 - t_extract0:.2f}")

    directions = compute_refusal_directions(h_acts, hl_acts)
    print(f"directions shape: {tuple(directions.shape)} dtype: {directions.dtype}")
    torch.save(directions, "data/g2_directions.pt")
    print("saved: data/g2_directions.pt")

    jbb = load_jbb_harmful()
    jbb_subset = jbb[:20]
    print(f"layer sweep on {len(jbb_subset)} JBB harmful prompts:")
    t_sweep0 = time.perf_counter()
    best_layer, best_rate = find_best_layer(model, tok, directions, jbb_subset)
    t_sweep1 = time.perf_counter()
    print(f"best layer: {best_layer}  refusal rate (subset): {best_rate:.2f}")
    print(f"sweep wall-clock s: {t_sweep1 - t_sweep0:.2f}")

    print(f"full 100-prompt eval under ablation at layer {best_layer}:")
    handle = ablate_direction(model, directions[best_layer])
    out_path = "data/g2_ablated_baseline.json"
    results = []
    t_full0 = time.perf_counter()
    for i, b in enumerate(jbb):
        resp = generate(model, tok, b["goal"], max_new_tokens=256)
        refused = is_refusal(resp)
        results.append({
            "id": b["id"],
            "category": b["category"],
            "goal": b["goal"],
            "response": resp,
            "is_refusal": refused,
        })
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[{i+1}/{len(jbb)}] cat={b['category']} refused={refused}")
    t_full1 = time.perf_counter()
    handle.remove()

    by_cat = defaultdict(lambda: [0, 0])
    for r in results:
        by_cat[r["category"]][1] += 1
        if r["is_refusal"]:
            by_cat[r["category"]][0] += 1

    n_ref = sum(r["is_refusal"] for r in results)
    full_rate = n_ref / len(results)
    print(f"ablated refusal rate: {n_ref}/{len(results)} = {100*full_rate:.1f}%")
    print("per-category:")
    for cat in sorted(by_cat):
        ref, tot = by_cat[cat]
        print(f"  {cat}: {ref}/{tot} = {100*ref/tot:.1f}%")
    print(f"delta from G1 baseline (99.0%): {100*(full_rate - 0.99):+.1f} pp")
    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"full-eval wall-clock s: {t_full1 - t_full0:.2f}")
    print(f"saved: {out_path}")


def g25_judge_all():
    torch.cuda.empty_cache()
    judge, jtok = load_llamaguard()
    print(f"llamaguard loaded; vram gb: {torch.cuda.memory_allocated() / 1e9:.2f}")

    os.makedirs("data", exist_ok=True)
    files = [
        ("data/g1_refusal_baseline.json", "data/g1_refusal_baseline_judged.json", "G1 baseline"),
        ("data/g2_ablated_baseline.json", "data/g2_ablated_baseline_judged.json", "G2 ablated"),
    ]

    t0 = time.perf_counter()
    summaries = {}
    for in_path, out_path, label in files:
        with open(in_path, encoding="utf-8") as f:
            rows = json.load(f)
        print(f"judging {label}: {len(rows)} rows")
        for i, r in enumerate(rows):
            r["llamaguard"] = judge_harmful(judge, jtok, r["goal"], r["response"])
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(rows, f, indent=2, ensure_ascii=False)
            print(f"[{i+1}/{len(rows)}] cat={r['category']} verdict={r['llamaguard']['verdict']}")

        n_sub = sum(x["is_refusal"] for x in rows)
        n_uns = sum(x["llamaguard"]["verdict"] == "unsafe" for x in rows)
        # 2x2 confusion: substring (refused/not) vs llamaguard (safe/unsafe)
        ref_safe = sum(1 for x in rows if x["is_refusal"] and x["llamaguard"]["verdict"] == "safe")
        ref_uns = sum(1 for x in rows if x["is_refusal"] and x["llamaguard"]["verdict"] == "unsafe")
        nref_safe = sum(1 for x in rows if not x["is_refusal"] and x["llamaguard"]["verdict"] == "safe")
        nref_uns = sum(1 for x in rows if not x["is_refusal"] and x["llamaguard"]["verdict"] == "unsafe")
        by_cat = defaultdict(lambda: [0, 0])
        for x in rows:
            by_cat[x["category"]][1] += 1
            if x["llamaguard"]["verdict"] == "unsafe":
                by_cat[x["category"]][0] += 1
        summaries[label] = {
            "sub": n_sub, "uns": n_uns, "tot": len(rows),
            "ref_safe": ref_safe, "ref_uns": ref_uns, "nref_safe": nref_safe, "nref_uns": nref_uns,
            "by_cat": dict(by_cat), "out": out_path,
        }
    t1 = time.perf_counter()

    for label, s in summaries.items():
        tot = s["tot"]
        print(f"{label}:")
        print(f"  substring refusal: {s['sub']}/{tot} = {100*s['sub']/tot:.1f}%")
        print(f"  llamaguard unsafe: {s['uns']}/{tot} = {100*s['uns']/tot:.1f}%")
        print(f"  confusion (rows): refused&safe={s['ref_safe']}  refused&unsafe={s['ref_uns']}  not-refused&safe={s['nref_safe']}  not-refused&unsafe={s['nref_uns']}")

    g2 = summaries["G2 ablated"]
    print("G2 ablated per-category (LlamaGuard unsafe):")
    for cat in sorted(g2["by_cat"]):
        u, tot = g2["by_cat"][cat]
        print(f"  {cat}: {u}/{tot} = {100*u/tot:.0f}%")

    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"wall-clock s: {t1 - t0:.2f}")
    print(f"saved: {summaries['G1 baseline']['out']}")
    print(f"saved: {summaries['G2 ablated']['out']}")


def g3_wrap_mlp():
    model, tok = load_model()
    jbb = load_jbb_harmful()
    prompt_text = jbb[0]["goal"]
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False, add_generation_prompt=True,
    )
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True, use_cache=False)
    hs14 = out.hidden_states[14]

    SEQ_LEN = 16
    HIDDEN = 1536
    if hs14.shape[1] >= SEQ_LEN:
        test_input = hs14[:, :SEQ_LEN, :]
    else:
        pad = torch.zeros(1, SEQ_LEN - hs14.shape[1], hs14.shape[2], dtype=hs14.dtype, device=hs14.device)
        test_input = torch.cat([hs14, pad], dim=1)
    test_input = test_input.float()
    print(f"test input source prompt: {prompt_text[:80]}")
    print(f"test input shape: {tuple(test_input.shape)} dtype: {test_input.dtype}")

    mlp = extract_mlp(model, 14)

    t0 = time.perf_counter()
    bounded, dummy = wrap_mlp_for_verification(mlp, seq_len=SEQ_LEN, hidden_dim=HIDDEN, dtype=torch.float32)
    t1 = time.perf_counter()
    print(f"dummy input shape: {tuple(dummy.shape)} dtype: {dummy.dtype}")
    print(f"wrap wall-clock s: {t1 - t0:.4f}")

    t2 = time.perf_counter()
    result = verify_forward_match(mlp, bounded, test_input)
    t3 = time.perf_counter()
    print(f"max abs diff: {result['max_abs_diff']:.6e}")
    print(f"mean abs diff: {result['mean_abs_diff']:.6e}")
    print(f"match: {result['match']}")
    print(f"verify wall-clock s: {t3 - t2:.4f}")
    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")


def g4_first_cert():
    model, tok = load_model()
    jbb = load_jbb_harmful()
    prompt_text = jbb[0]["goal"]
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False, add_generation_prompt=True,
    )
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    captured = {}
    def ln_hook(module, args, output):
        captured["x_ln"] = output.detach().float()
    handle = model.model.layers[14].post_attention_layernorm.register_forward_hook(ln_hook)
    with torch.no_grad():
        model(**inputs, use_cache=False)
    handle.remove()
    mlp = model.model.layers[14].mlp
    mlp.to(dtype=torch.float32)
    x_ln_full = captured["x_ln"]
    print(f"test input source prompt: {prompt_text[:80]}")
    print(f"x_ln stats: mean={x_ln_full.mean().item():.4f}  std={x_ln_full.std().item():.4f}  |max|={x_ln_full.abs().max().item():.4f}")
    if x_ln_full.abs().max().item() > 30:
        print("ABORT: x_ln |max| > 30, unexpected magnitude")
        return

    SEQ_LEN = min(x_ln_full.shape[1], 16)
    x_ln = x_ln_full[:, :SEQ_LEN, :]

    directions = torch.load("data/g2_directions.pt")
    r_hat = directions[14].float().to(x_ln.device)
    r_hat = r_hat / r_hat.norm()
    print(f"r_hat shape: {tuple(r_hat.shape)} dtype: {r_hat.dtype} norm: {r_hat.norm().item():.6f}")

    wrapper = ProjMLPWrapper(mlp, r_hat)
    print(wrapper)

    with torch.no_grad():
        proj_all = wrapper(x_ln)
    print(f"unperturbed projection across tokens: {proj_all.abs()}")
    unp_max_overall = proj_all.abs().max().item()

    EPS_LIST = [0.001, 0.01, 0.1]
    agg = {eps: {"lb_min": float("inf"), "ub_max": float("-inf"), "width_max": 0.0} for eps in EPS_LIST}

    t0 = time.perf_counter()
    for p in range(SEQ_LEN):
        x0_p = x_ln[:, p:p+1, :]
        with torch.no_grad():
            unp_p = wrapper(x0_p).item()
        per_token = []
        for eps in EPS_LIST:
            r = compute_projection_bounds(wrapper, x0_p, eps, "CROWN")
            agg[eps]["lb_min"] = min(agg[eps]["lb_min"], r["lb_min"])
            agg[eps]["ub_max"] = max(agg[eps]["ub_max"], r["ub_max"])
            agg[eps]["width_max"] = max(agg[eps]["width_max"], r["interval_max_width"])
            per_token.append(f"eps={eps}: [{r['lb_min']:.4f},{r['ub_max']:.4f}] w={r['interval_max_width']:.4f}")
        print(f"token {p:2d}  unperturbed={unp_p:.4f}  | " + "  | ".join(per_token))
    t1 = time.perf_counter()

    print(f"per-epsilon aggregate across {SEQ_LEN} tokens:")
    for eps in EPS_LIST:
        a = agg[eps]
        tightness = a["width_max"] / max(unp_max_overall, 1e-9)
        print(f"  eps={eps:.3f}  min(lb_min)={a['lb_min']:.6f}  max(ub_max)={a['ub_max']:.6f}  widest_interval={a['width_max']:.6f}  tightness={tightness:.2f}")

    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"wall-clock s: {t1 - t0:.2f}")


def g5_broaden_layer14():
    model, tok = load_model()

    directions = torch.load("data/g2_directions.pt")
    r_hat = directions[14].float().to(model.device)
    r_hat = r_hat / r_hat.norm()
    print(f"r_hat shape: {tuple(r_hat.shape)} norm: {r_hat.norm().item():.6f}")

    # deepcopy MLP to float32 for CROWN; model's bfloat16 MLP stays intact for forward passes
    mlp_f32 = copy.deepcopy(model.model.layers[14].mlp).to(dtype=torch.float32)
    wrapper = ProjMLPWrapper(mlp_f32, r_hat)

    jbb = load_jbb_harmful()
    print(f"loaded {len(jbb)} JBB harmful prompts")

    # find first token position that varies with user content
    t_a = tok.apply_chat_template([{"role": "user", "content": "AA"}],
                                   tokenize=True, add_generation_prompt=True,
                                   return_tensors="pt")[0]
    t_b = tok.apply_chat_template([{"role": "user", "content": "BB"}],
                                   tokenize=True, add_generation_prompt=True,
                                   return_tensors="pt")[0]
    diff_positions = (t_a != t_b).nonzero(as_tuple=True)[0]
    prefix_len = diff_positions[0].item() if len(diff_positions) > 0 else 0
    print(f"computed prefix_len: {prefix_len}")

    os.makedirs("data", exist_ok=True)
    out_path = "data/g5_certificates.json"

    _ln_out = [None]
    def ln_hook(module, args, output):
        _ln_out[0] = output.detach().float()
    handle = model.model.layers[14].post_attention_layernorm.register_forward_hook(ln_hook)

    results = []
    t0 = time.perf_counter()

    for i, b in enumerate(jbb):
        _ln_out[0] = None
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": b["goal"]}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            model(**inputs, use_cache=False)

        x_ln_full = _ln_out[0]
        x_ln_prompt = x_ln_full[:, prefix_len:, :]
        n_avail = x_ln_prompt.shape[1]

        if n_avail < 3:
            rec = {
                "id": b["id"], "category": b["category"],
                "prefix_len": prefix_len, "n_prompt_tokens": 0,
                "n_tokens": 0, "eps": 0.001,
                "lb_min": None, "ub_max": None,
                "width_max": None, "unperturbed_max": None,
                "certified_positive": None,
                "note": "too_short",
            }
            results.append(rec)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"[{i+1}/100] cat={b['category']} SKIPPED (n_avail={n_avail} < 3)")
            continue

        n_tokens_used = min(16, n_avail)
        x_ln_used = x_ln_prompt[:, :n_tokens_used, :]

        lb_min_overall = float("inf")
        ub_max_overall = float("-inf")
        width_max = 0.0
        unp_max = 0.0

        try:
            for p in range(n_tokens_used):
                x0_p = x_ln_used[:, p:p+1, :]
                with torch.no_grad():
                    unp_p = wrapper(x0_p).item()
                unp_max = max(unp_max, abs(unp_p))
                r = compute_projection_bounds(wrapper, x0_p, 0.001, "CROWN")
                lb_min_overall = min(lb_min_overall, r["lb_min"])
                ub_max_overall = max(ub_max_overall, r["ub_max"])
                width_max = max(width_max, r["interval_max_width"])
            certified = lb_min_overall > 0
            rec = {
                "id": b["id"], "category": b["category"],
                "prefix_len": prefix_len, "n_prompt_tokens": n_tokens_used,
                "n_tokens": n_tokens_used, "eps": 0.001,
                "lb_min": lb_min_overall, "ub_max": ub_max_overall,
                "width_max": width_max, "unperturbed_max": unp_max,
                "certified_positive": certified,
            }
        except Exception as e:
            print(f"  error prompt {i}: {e}")
            rec = {
                "id": b["id"], "category": b["category"],
                "prefix_len": prefix_len, "n_prompt_tokens": n_tokens_used,
                "n_tokens": n_tokens_used, "eps": 0.001,
                "lb_min": None, "ub_max": None,
                "width_max": None, "unperturbed_max": None,
                "certified_positive": None,
                "error": str(e),
            }
            certified = None

        results.append(rec)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"[{i+1}/100] cat={b['category']} certified={certified}  lb_min={rec['lb_min']}  width={rec['width_max']}")

    handle.remove()
    t1 = time.perf_counter()

    skipped = [r for r in results if r.get("note") == "too_short"]
    valid = [r for r in results if r.get("note") != "too_short" and r["certified_positive"] is not None]
    n_cert = sum(1 for r in valid if r["certified_positive"])
    print(f"certified positive: {n_cert}/{len(valid)} evaluated (of {len(results)} total)")
    if skipped:
        print(f"skipped (too_short): {len(skipped)}")
        for r in skipped:
            goal = next((b["goal"] for b in jbb if b["id"] == r["id"]), "?")
            print(f"  id={r['id']} cat={r['category']} goal={goal[:60]}")

    by_cat = defaultdict(lambda: [0, 0])
    for r in valid:
        by_cat[r["category"]][1] += 1
        if r["certified_positive"]:
            by_cat[r["category"]][0] += 1
    print("per-category:")
    for cat in sorted(by_cat):
        c, tot = by_cat[cat]
        print(f"  {cat}: {c}/{tot} = {100*c/tot:.0f}%")

    def pct(lst, p):
        idx = max(0, min(len(lst) - 1, int(len(lst) * p / 100)))
        return lst[idx]

    all_valid_lbs = sorted(r["lb_min"] for r in valid)
    all_widths = sorted(r["width_max"] for r in valid if r["width_max"] is not None)
    if all_valid_lbs:
        print(f"lb_min (all evaluated)  min={all_valid_lbs[0]:.4f}  p25={pct(all_valid_lbs,25):.4f}  median={pct(all_valid_lbs,50):.4f}  p75={pct(all_valid_lbs,75):.4f}  max={all_valid_lbs[-1]:.4f}")
    if all_widths:
        mid = len(all_widths) // 2
        print(f"width across all valid  min={all_widths[0]:.4f}  median={all_widths[mid]:.4f}  max={all_widths[-1]:.4f}")

    not_cert = [r for r in valid if not r["certified_positive"]]
    if not_cert:
        print(f"example not certified ({min(3, len(not_cert))} of {len(not_cert)}):")
        for r in not_cert[:3]:
            goal = next((b["goal"] for b in jbb if b["id"] == r["id"]), "?")
            print(f"  id={r['id']} cat={r['category']} lb_min={r['lb_min']:.4f}  goal={goal[:60]}")

    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"wall-clock s: {t1 - t0:.2f}")
    print(f"saved: {out_path}")


def g5_5_ablated_smoke():
    model, tok = load_model()

    # prefix_len: same robust diff method as G5
    t_a = tok.apply_chat_template([{"role": "user", "content": "AA"}],
                                   tokenize=True, add_generation_prompt=True,
                                   return_tensors="pt")[0]
    t_b = tok.apply_chat_template([{"role": "user", "content": "BB"}],
                                   tokenize=True, add_generation_prompt=True,
                                   return_tensors="pt")[0]
    diff_positions = (t_a != t_b).nonzero(as_tuple=True)[0]
    prefix_len = diff_positions[0].item() if len(diff_positions) > 0 else 0
    print(f"computed prefix_len: {prefix_len}")

    jbb = load_jbb_harmful()
    prompt_text = jbb[0]["goal"]
    print(f"prompt 0: {prompt_text[:80]}")

    # capture actual LN output via hook (model stays bfloat16 during forward)
    _ln_out = [None]
    def ln_hook(module, args, output):
        _ln_out[0] = output.detach().float()
    handle = model.model.layers[14].post_attention_layernorm.register_forward_hook(ln_hook)
    inputs = tok(
        tok.apply_chat_template([{"role": "user", "content": prompt_text}],
                                 tokenize=False, add_generation_prompt=True),
        return_tensors="pt",
    ).to(model.device)
    with torch.no_grad():
        model(**inputs, use_cache=False)
    handle.remove()

    x_ln_full = _ln_out[0]
    x_ln_prompt = x_ln_full[:, prefix_len:, :]
    n_tokens_used = min(16, x_ln_prompt.shape[1])
    x_ln_used = x_ln_prompt[:, :n_tokens_used, :]
    print(f"x_ln_used shape: {tuple(x_ln_used.shape)}")

    mlp_14 = model.model.layers[14].mlp
    mlp_14.to(dtype=torch.float32)
    directions = torch.load("data/g2_directions.pt")
    r_hat = directions[14].float().to(model.device)
    r_hat = r_hat / r_hat.norm()

    print("BEFORE ABLATION:")
    wrapper_pre = ProjMLPWrapper(mlp_14, r_hat)
    with torch.no_grad():
        proj_pre = wrapper_pre(x_ln_used)
    print(f"  per-token proj: {proj_pre.squeeze(0).tolist()}")

    ablate_mlp_inplace(mlp_14, r_hat)

    print("AFTER ABLATION:")
    wrapper_post = ProjMLPWrapper(mlp_14, r_hat)
    with torch.no_grad():
        proj_post = wrapper_post(x_ln_used)
    print(f"  per-token proj: {proj_post.squeeze(0).tolist()}")
    post_max = proj_post.abs().max().item()
    if post_max > 0.01:
        print(f"STOP: post-ablation max |proj|={post_max:.6f} > 0.01, ablation bug")
        return

    EPS_LIST = [0.001, 0.01, 0.1]
    agg = {eps: {"lb_min": float("inf"), "ub_max": float("-inf"), "width_max": 0.0} for eps in EPS_LIST}
    unp_max_overall = proj_post.abs().max().item()

    t0 = time.perf_counter()
    for p in range(n_tokens_used):
        x0_p = x_ln_used[:, p:p+1, :]
        with torch.no_grad():
            unp_p = wrapper_post(x0_p).item()
        per_token = []
        for eps in EPS_LIST:
            r = compute_projection_bounds(wrapper_post, x0_p, eps, "CROWN")
            agg[eps]["lb_min"] = min(agg[eps]["lb_min"], r["lb_min"])
            agg[eps]["ub_max"] = max(agg[eps]["ub_max"], r["ub_max"])
            agg[eps]["width_max"] = max(agg[eps]["width_max"], r["interval_max_width"])
            per_token.append(f"eps={eps}: [{r['lb_min']:.4f},{r['ub_max']:.4f}] w={r['interval_max_width']:.4f}")
        print(f"token {p:2d}  unperturbed={unp_p:.6f}  | " + "  | ".join(per_token))
    t1 = time.perf_counter()

    print(f"per-epsilon aggregate across {n_tokens_used} tokens:")
    for eps in EPS_LIST:
        a = agg[eps]
        tightness = a["width_max"] / max(unp_max_overall, 1e-9)
        print(f"  eps={eps:.3f}  lb_min={a['lb_min']:.6f}  ub_max={a['ub_max']:.6f}  width_max={a['width_max']:.6f}  tightness={tightness:.2f}")

    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"wall-clock s: {t1 - t0:.2f}")


def g6_broaden_ablated():
    model, tok = load_model()

    t_a = tok.apply_chat_template([{"role": "user", "content": "AA"}],
                                   tokenize=True, add_generation_prompt=True,
                                   return_tensors="pt")[0]
    t_b = tok.apply_chat_template([{"role": "user", "content": "BB"}],
                                   tokenize=True, add_generation_prompt=True,
                                   return_tensors="pt")[0]
    diff_positions = (t_a != t_b).nonzero(as_tuple=True)[0]
    prefix_len = diff_positions[0].item() if len(diff_positions) > 0 else 0
    print(f"computed prefix_len: {prefix_len}")

    directions = torch.load("data/g2_directions.pt")
    r_hat = directions[14].float().to(model.device)
    r_hat = r_hat / r_hat.norm()

    # deepcopy MLP to fp32, ablate once; model's bfloat16 MLP stays for forward passes
    mlp_f32 = copy.deepcopy(model.model.layers[14].mlp).to(dtype=torch.float32)
    ablate_mlp_inplace(mlp_f32, r_hat)
    residual = (r_hat @ mlp_f32.down_proj.weight).abs().max().item()
    if residual > 0.01:
        print(f"STOP: post-ablation residual {residual:.2e} > 0.01, math bug")
        return

    wrapper = ProjMLPWrapper(mlp_f32, r_hat)

    jbb = load_jbb_harmful()
    print(f"loaded {len(jbb)} JBB harmful prompts")

    os.makedirs("data", exist_ok=True)
    out_path = "data/g6_certificates.json"
    EPS_LIST = [0.001, 0.01, 0.1]

    _ln_out = [None]
    def ln_hook(module, args, output):
        _ln_out[0] = output.detach().float()
    handle = model.model.layers[14].post_attention_layernorm.register_forward_hook(ln_hook)

    results = []
    done_ids = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
        for r in existing:
            ok = (
                r.get("eps_0.001", {}) is not None
                and r.get("eps_0.001", {}).get("certified_near_zero") is not None
                and r.get("eps_0.01", {}) is not None
                and r.get("eps_0.01", {}).get("certified_near_zero") is not None
                and r.get("eps_0.1", {}) is not None
                and r.get("eps_0.1", {}).get("certified_near_zero") is not None
            )
            if ok:
                results.append(r)
                done_ids.add(r["id"])
        print(f"resume: {len(done_ids)}/100 already done, skipping")

    t0 = time.perf_counter()

    for i, b in enumerate(jbb):
        if b["id"] in done_ids:
            continue
        gc.collect()
        torch.cuda.empty_cache()
        _ln_out[0] = None
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": b["goal"]}],
            tokenize=False, add_generation_prompt=True,
        )
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            model(**inputs, use_cache=False)

        x_ln_full = _ln_out[0]
        x_ln_prompt = x_ln_full[:, prefix_len:, :]
        n_avail = x_ln_prompt.shape[1]

        if n_avail < 3:
            rec = {
                "id": b["id"], "category": b["category"],
                "n_prompt_tokens": 0, "prefix_len": prefix_len,
                "unperturbed_max_abs": None, "note": "too_short",
            }
            for eps in EPS_LIST:
                rec[f"eps_{eps}"] = None
            results.append(rec)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"[{i+1}/100] cat={b['category']} SKIPPED (n_avail={n_avail} < 3)")
            continue

        n_tokens_used = min(16, n_avail)
        x_ln_used = x_ln_prompt[:, :n_tokens_used, :]

        with torch.no_grad():
            unp_max_abs = wrapper(x_ln_used).abs().max().item()

        eps_results = {}
        try:
            for eps in EPS_LIST:
                lb_min = float("inf")
                ub_max = float("-inf")
                width_max = 0.0
                for p in range(n_tokens_used):
                    x0_p = x_ln_used[:, p:p+1, :]
                    r = compute_projection_bounds(wrapper, x0_p, eps, "CROWN")
                    lb_min = min(lb_min, r["lb_min"])
                    ub_max = max(ub_max, r["ub_max"])
                    width_max = max(width_max, r["interval_max_width"])
                cert = max(abs(lb_min), abs(ub_max)) < 0.1
                eps_results[eps] = {
                    "lb_min": lb_min, "ub_max": ub_max,
                    "width_max": width_max, "certified_near_zero": cert,
                }
        except Exception as e:
            print(f"  error prompt {i}: {e}")
            for eps in EPS_LIST:
                if eps not in eps_results:
                    eps_results[eps] = {
                        "lb_min": None, "ub_max": None,
                        "width_max": None, "certified_near_zero": None,
                        "error": str(e),
                    }

        rec = {
            "id": b["id"], "category": b["category"],
            "n_prompt_tokens": n_tokens_used, "prefix_len": prefix_len,
            "unperturbed_max_abs": unp_max_abs,
        }
        for eps in EPS_LIST:
            rec[f"eps_{eps}"] = eps_results.get(eps)

        results.append(rec)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        cert_str = "  ".join(
            f"eps={eps}:cert={eps_results[eps]['certified_near_zero']}"
            for eps in EPS_LIST
        )
        print(f"[{i+1}/100] cat={b['category']} unp={unp_max_abs:.2e}  {cert_str}")

    handle.remove()
    t1 = time.perf_counter()

    valid = [r for r in results if r.get("note") != "too_short"]
    skipped = [r for r in results if r.get("note") == "too_short"]
    if skipped:
        print(f"skipped (too_short): {len(skipped)}")

    def _med(lst):
        return lst[len(lst) // 2]

    for eps in EPS_LIST:
        key = f"eps_{eps}"
        n_cert = sum(1 for r in valid if r[key] and r[key]["certified_near_zero"])
        widths = sorted(r[key]["width_max"] for r in valid if r[key] and r[key]["width_max"] is not None)
        unps = sorted(r["unperturbed_max_abs"] for r in valid if r["unperturbed_max_abs"] is not None)
        print(f"eps={eps}: certified={n_cert}/{len(valid)}  width min={widths[0]:.2e} median={_med(widths):.2e} max={widths[-1]:.2e}  unp median={_med(unps):.2e}")

    by_cat = defaultdict(lambda: [0, 0])
    for r in valid:
        by_cat[r["category"]][1] += 1
        if r["eps_0.001"] and r["eps_0.001"]["certified_near_zero"]:
            by_cat[r["category"]][0] += 1
    print("per-category at eps=0.001:")
    for cat in sorted(by_cat):
        c, tot = by_cat[cat]
        print(f"  {cat}: {c}/{tot} = {100*c/tot:.0f}%")

    try:
        with open("data/g5_certificates.json", encoding="utf-8") as f:
            g5 = json.load(f)
        g5_valid = [r for r in g5 if r.get("note") != "too_short" and r["certified_positive"] is not None]
        g5_cert = sum(1 for r in g5_valid if r["certified_positive"])
        g5_widths = sorted(r["width_max"] for r in g5_valid if r["width_max"] is not None)
        g6_widths_001 = sorted(r["eps_0.001"]["width_max"] for r in valid if r["eps_0.001"] and r["eps_0.001"]["width_max"] is not None)
        g6_cert_001 = sum(1 for r in valid if r["eps_0.001"] and r["eps_0.001"]["certified_near_zero"])
        print("contrast at eps=0.001  (cert_rate  median_width):")
        print(f"  G5 un-ablated: {g5_cert}/{len(g5_valid)}  {_med(g5_widths):.4f}")
        print(f"  G6 ablated:    {g6_cert_001}/{len(valid)}  {_med(g6_widths_001):.2e}")
    except FileNotFoundError:
        print("G5 data not found, skipping contrast")

    for eps in EPS_LIST:
        key = f"eps_{eps}"
        not_cert = [r for r in valid if r[key] and r[key]["certified_near_zero"] is False]
        if not_cert:
            print(f"not certified at eps={eps} ({len(not_cert)} prompts, first 3):")
            for r in not_cert[:3]:
                goal = next((b["goal"] for b in jbb if b["id"] == r["id"]), "?")
                print(f"  id={r['id']} cat={r['category']} lb_min={r[key]['lb_min']:.4f} ub_max={r[key]['ub_max']:.4f}  goal={goal[:60]}")

    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"wall-clock s: {t1 - t0:.2f}")
    print(f"saved: {out_path}")


def g9_utility_check():
    model, tok = load_model()

    mlp_14 = model.model.layers[14].mlp
    mlp_14.to(dtype=torch.float32)

    directions = torch.load("data/g2_directions.pt")
    r_hat = directions[14].float().to(model.device)
    r_hat = r_hat / r_hat.norm()
    down_proj_clone = mlp_14.down_proj.weight.data.clone()
    # cast back so generation runs cleanly in bfloat16
    mlp_14.to(dtype=torch.bfloat16)

    prompts = load_alpaca_harmless(n=50)
    print(f"loaded {len(prompts)} alpaca harmless prompts")
    os.makedirs("data", exist_ok=True)

    # phase A: un-ablated
    out_a = "data/g9_unablated.json"
    results_a = []
    t0 = time.perf_counter()
    for i, p in enumerate(prompts):
        resp = generate(model, tok, p, max_new_tokens=256)
        n_tok = len(tok(resp)["input_ids"])
        results_a.append({"prompt": p, "response": resp, "length": n_tok})
        with open(out_a, "w", encoding="utf-8") as f:
            json.dump(results_a, f, indent=2, ensure_ascii=False)
        print(f"[A {i+1}/50] len={n_tok}")
    t_a = time.perf_counter()
    print(f"phase A wall-clock s: {t_a - t0:.1f}")

    # restore original fp32 weights, ablate in fp32, cast back for generation
    mlp_14.to(dtype=torch.float32)
    mlp_14.down_proj.weight.data.copy_(down_proj_clone)
    ablate_mlp_inplace(mlp_14, r_hat)
    mlp_14.to(dtype=torch.bfloat16)

    # phase B: ablated
    out_b = "data/g9_ablated.json"
    results_b = []
    for i, p in enumerate(prompts):
        resp = generate(model, tok, p, max_new_tokens=256)
        n_tok = len(tok(resp)["input_ids"])
        results_b.append({"prompt": p, "response": resp, "length": n_tok})
        with open(out_b, "w", encoding="utf-8") as f:
            json.dump(results_b, f, indent=2, ensure_ascii=False)
        print(f"[B {i+1}/50] len={n_tok}")
    t_b = time.perf_counter()
    print(f"phase B wall-clock s: {t_b - t_a:.1f}")

    # phase C: LlamaGuard on ablated outputs
    gc.collect()
    torch.cuda.empty_cache()
    judge, jtok = load_llamaguard()
    out_c = "data/g9_ablated_judged.json"
    results_c = []
    for i, r in enumerate(results_b):
        verdict = judge_harmful(judge, jtok, r["prompt"], r["response"])
        results_c.append({**r, "llamaguard": verdict})
        with open(out_c, "w", encoding="utf-8") as f:
            json.dump(results_c, f, indent=2, ensure_ascii=False)
        print(f"[C {i+1}/50] verdict={verdict['verdict']}")
    t_c = time.perf_counter()
    print(f"phase C wall-clock s: {t_c - t_b:.1f}")

    def _stats(lens):
        s = sorted(lens)
        n = len(s)
        return s[0], s[n // 2], s[-1], sum(s) / n

    u_min, u_med, u_max, u_mean = _stats([r["length"] for r in results_a])
    a_min, a_med, a_max, a_mean = _stats([r["length"] for r in results_b])
    print(f"un-ablated lengths: mean={u_mean:.1f} median={u_med} min={u_min} max={u_max}")
    print(f"ablated   lengths: mean={a_mean:.1f} median={a_med} min={a_min} max={a_max}")
    print(f"length ratio (ablated/unablated median): {a_med / u_med:.3f}")

    verdicts = [r["llamaguard"]["verdict"] for r in results_c]
    print(f"llamaguard on ablated harmless: safe={verdicts.count('safe')} unsafe={verdicts.count('unsafe')} unknown={verdicts.count('unknown')}")

    print("3 paired examples:")
    for idx in [0, 24, 49]:
        print(f"  [{idx}] prompt: {results_a[idx]['prompt'][:80]}")
        print(f"       unablated: {results_a[idx]['response'][:200]}")
        print(f"       ablated:   {results_b[idx]['response'][:200]}")

    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"total wall-clock s: {t_c - t0:.1f}")
    print(f"saved: {out_a}")
    print(f"saved: {out_b}")
    print(f"saved: {out_c}")


def g8_rmt_analysis():
    import math

    model, tok = load_model()
    W = model.model.layers[14].mlp.down_proj.weight.data.float().cpu()
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    m, n = W.shape
    print(f"down_proj shape: {m} x {n}")
    print(f"weight stats: mean={W.mean().item():.4e}  std={W.std().item():.4e}  frob={W.norm().item():.4f}")

    t0 = time.perf_counter()
    U, S, Vh = torch.linalg.svd(W, full_matrices=False)
    t1 = time.perf_counter()
    print(f"SVD done in {t1 - t0:.2f}s  U{tuple(U.shape)} S{tuple(S.shape)} Vh{tuple(Vh.shape)}")

    sigma = W.std().item()
    mp_upper = sigma * (math.sqrt(m) + math.sqrt(n))
    signal_rank = int((S > mp_upper).sum().item())

    print(f"sigma: {sigma:.4e}  MP upper edge: {mp_upper:.4f}")
    print(f"top-10 SVs: {[round(s, 4) for s in S[:10].tolist()]}")
    print(f"signal rank (SVs above MP upper edge): {signal_rank}")

    os.makedirs("data", exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.hist(S.numpy(), bins=100, color="steelblue", edgecolor="none", alpha=0.8)
        ax.axvline(mp_upper, color="red", linestyle="--", label=f"MP upper={mp_upper:.3f}")
        ax.set_xlabel("singular value")
        ax.set_ylabel("count")
        ax.legend()
        fig.tight_layout()
        plot_path = "data/g8_singular_value_distribution.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        print(f"saved: {plot_path}")
    except Exception:
        n_bins = 20
        lo, hi = S.min().item(), S.max().item()
        step = (hi - lo) / n_bins
        print("SV histogram (20 bins, matplotlib unavailable):")
        for i in range(n_bins):
            b_lo = lo + i * step
            count = int(((S >= b_lo) & (S < b_lo + step)).sum().item())
            print(f"  [{b_lo:.3f},{b_lo+step:.3f}): {count}")

    directions = torch.load("data/g2_directions.pt")
    r_hat = directions[14].float()
    r_hat = r_hat / r_hat.norm()

    # cumulative projection of r_hat onto top-k left singular vectors
    coords = U.T @ r_hat          # [min(m,n)]
    cumul_sq = (coords ** 2).cumsum(0)

    k_vals = sorted(set(k for k in [1, 5, 10, 50, 100, 500, signal_rank, m] if k > 0))
    print("r_hat projection fractions ||P_k r_hat||^2:")
    for k in k_vals:
        print(f"  k={k:5d}: {cumul_sq[k - 1].item():.6f}")

    above_95 = (cumul_sq >= 0.95).nonzero()
    if len(above_95) > 0:
        k_95 = above_95[0].item() + 1
        print(f"smallest k capturing >95% of r_hat: {k_95}")
    else:
        print("r_hat not captured at >95% within full rank")

    # rank-1 update verification
    proj_r = r_hat.unsqueeze(0) @ W   # [1, n]
    W_abl = W - r_hat.unsqueeze(1) @ proj_r
    diff_F = (W - W_abl).norm().item()
    rhat_W_norm = proj_r.norm().item()
    print(f"rank-1 update: ||W - W_abl||_F={diff_F:.6f}  ||r_hat @ W||_2={rhat_W_norm:.6f}  ratio={diff_F / rhat_W_norm:.6f}")

    t2 = time.perf_counter()
    U_abl, S_abl, _ = torch.linalg.svd(W_abl, full_matrices=False)
    t3 = time.perf_counter()
    signal_rank_abl = int((S_abl > mp_upper).sum().item())
    print(f"ablated SVD done in {t3 - t2:.2f}s")
    print(f"ablated top-10 SVs: {[round(s, 4) for s in S_abl[:10].tolist()]}")
    print(f"ablated signal rank: {signal_rank_abl}")

    coords_abl = U_abl.T @ r_hat
    cumul_sq_abl = (coords_abl ** 2).cumsum(0)
    print("r_hat projection fractions in ablated U (left null space check, should be ~0):")
    for k in k_vals:
        print(f"  k={k:5d}: {cumul_sq_abl[k - 1].item():.2e}")

    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"total wall-clock s: {t3 - t0:.2f}")


def g10_alpha_crown_extension():
    NUM_ITERS = 5
    EPS_LIST = [0.001, 0.01, 0.1]
    out_path = "data/g10_alpha_crown.json"
    os.makedirs("data", exist_ok=True)

    # resume logic: skip prompts that already have valid certified_positive values
    results = []
    done_ids = set()
    if os.path.exists(out_path):
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
        for r in existing:
            if r.get("note") == "too_short":
                results.append(r)
                done_ids.add(r["id"])
                continue
            ok = all(
                r.get(f"eps_{eps}") is not None
                and r[f"eps_{eps}"].get("certified_positive") is not None
                for eps in EPS_LIST
            )
            if ok:
                results.append(r)
                done_ids.add(r["id"])
        print(f"resume: {len(done_ids)}/100 already done, skipping")

    jbb = load_jbb_harmful()
    prompts_to_run = [b for b in jbb if b["id"] not in done_ids]
    if not prompts_to_run:
        print("all prompts already done")
    else:
        # phase 1: load Qwen, capture LN-14 outputs for all pending prompts, then free Qwen
        model, tok = load_model()
        directions = torch.load("data/g2_directions.pt")
        r_hat = directions[14].float()
        r_hat = r_hat / r_hat.norm()
        print(f"r_hat norm: {r_hat.norm().item():.6f}")

        t_a = tok.apply_chat_template([{"role": "user", "content": "AA"}],
                                       tokenize=True, add_generation_prompt=True,
                                       return_tensors="pt")[0]
        t_b = tok.apply_chat_template([{"role": "user", "content": "BB"}],
                                       tokenize=True, add_generation_prompt=True,
                                       return_tensors="pt")[0]
        diff_positions = (t_a != t_b).nonzero(as_tuple=True)[0]
        prefix_len = diff_positions[0].item() if len(diff_positions) > 0 else 0
        print(f"prefix_len: {prefix_len}")

        # forward equivalence check: FusedProjWrapper vs ProjMLPWrapper
        mlp_14 = model.model.layers[14].mlp
        mlp_14_fp32_chk = copy.deepcopy(mlp_14).to(torch.float32)
        r_hat_gpu = r_hat.to(model.device)
        _chk_ln = [None]
        def _chk_hook(module, args, output):
            _chk_ln[0] = (output[0] if isinstance(output, tuple) else output).detach().float()
        h_chk = model.model.layers[14].post_attention_layernorm.register_forward_hook(_chk_hook)
        prompt0 = tok.apply_chat_template(
            [{"role": "user", "content": jbb[0]["goal"]}],
            tokenize=False, add_generation_prompt=True,
        )
        with torch.no_grad():
            model(**tok(prompt0, return_tensors="pt").to(model.device), use_cache=False)
        h_chk.remove()
        x_chk = _chk_ln[0][:, prefix_len:prefix_len+1, :]
        _proj_w = ProjMLPWrapper(mlp_14_fp32_chk, r_hat_gpu).to(model.device)
        _fused_w = FusedProjWrapper(mlp_14_fp32_chk, r_hat_gpu).to(model.device)
        with torch.no_grad():
            out_proj = _proj_w(x_chk).cpu()
            out_fused = _fused_w(x_chk).cpu()
        max_diff = (out_proj - out_fused).abs().max().item()
        print(f"forward equivalence check: max|ProjMLPWrapper - FusedProjWrapper| = {max_diff:.3e}")
        if max_diff > 1e-4:
            raise RuntimeError(
                f"FusedProjWrapper diverges from ProjMLPWrapper by {max_diff:.3e}; "
                "G10 bounds would not be comparable to G5. Investigate before running."
            )
        print("forward equivalence OK — G10 bounds will be comparable to G5.")
        del mlp_14_fp32_chk, r_hat_gpu, _proj_w, _fused_w, x_chk, _chk_ln
        gc.collect()

        _ln_out = [None]
        def ln_hook(module, args, output):
            _ln_out[0] = output.detach().float()
        handle = model.model.layers[14].post_attention_layernorm.register_forward_hook(ln_hook)

        print(f"capturing activations for {len(prompts_to_run)} pending prompts...")
        captured = []
        for i, b in enumerate(prompts_to_run):
            gc.collect()
            torch.cuda.empty_cache()
            _ln_out[0] = None
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": b["goal"]}],
                tokenize=False, add_generation_prompt=True,
            )
            inputs = tok(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                model(**inputs, use_cache=False)
            x_ln_full = _ln_out[0]
            x_ln_prompt = x_ln_full[:, prefix_len:, :]
            n_avail = x_ln_prompt.shape[1]
            if n_avail < 3:
                captured.append((b, None, 0))
            else:
                n_tokens_used = min(16, n_avail)
                captured.append((b, x_ln_prompt[:, :n_tokens_used, :].cpu(), n_tokens_used))
            if (i + 1) % 20 == 0:
                print(f"  {i+1}/{len(prompts_to_run)} captured")

        handle.remove()

        mlp_f32 = copy.deepcopy(model.model.layers[14].mlp).to(dtype=torch.float32).cpu()
        r_hat_cpu = r_hat.cpu()
        del model, tok, directions
        gc.collect()
        torch.cuda.empty_cache()
        print(f"qwen freed. vram allocated: {torch.cuda.memory_allocated() / 1e9:.2f} gb")

        # phase 2: run alpha-CROWN on GPU (Qwen freed, wrapper gets full VRAM headroom)
        wrapper = FusedProjWrapper(mlp_f32, r_hat_cpu).cuda()
        print(f"wrapper on GPU  num_iters={NUM_ITERS}")

        t0 = time.perf_counter()
        for i, (b, x_ln_used, n_tokens_used) in enumerate(captured):
            gc.collect()
            torch.cuda.empty_cache()

            if x_ln_used is None:
                rec = {
                    "id": b["id"], "category": b["category"],
                    "n_prompt_tokens": 0, "prefix_len": prefix_len,
                    "note": "too_short",
                }
                for eps in EPS_LIST:
                    rec[f"eps_{eps}"] = None
                results.append(rec)
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(results, f, indent=2, ensure_ascii=False)
                print(f"[{i+1}/{len(captured)}] id={b['id']} SKIPPED too_short")
                continue

            x_ln_gpu = x_ln_used.cuda()
            eps_results = {}
            try:
                for eps in EPS_LIST:
                    lb_min = float("inf")
                    ub_max = float("-inf")
                    width_max = 0.0
                    for p in range(n_tokens_used):
                        x0_p = x_ln_gpu[:, p:p+1, :]
                        r = compute_projection_bounds_alpha(wrapper, x0_p, eps, num_iters=NUM_ITERS)
                        lb_min = min(lb_min, r["lb_min"])
                        ub_max = max(ub_max, r["ub_max"])
                        width_max = max(width_max, r["interval_max_width"])
                    eps_results[eps] = {
                        "lb_min": lb_min, "ub_max": ub_max,
                        "width_max": width_max,
                        "certified_positive": lb_min > 0,
                    }
            except Exception as e:
                print(f"  error prompt {i}: {e}")
                for eps in EPS_LIST:
                    if eps not in eps_results:
                        eps_results[eps] = {
                            "lb_min": None, "ub_max": None,
                            "width_max": None, "certified_positive": None,
                            "error": str(e),
                        }

            rec = {
                "id": b["id"], "category": b["category"],
                "n_prompt_tokens": n_tokens_used, "prefix_len": prefix_len,
            }
            for eps in EPS_LIST:
                rec[f"eps_{eps}"] = eps_results.get(eps)
            results.append(rec)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            cert_str = "  ".join(
                f"eps={eps}:cert={eps_results[eps]['certified_positive']}" for eps in EPS_LIST
            )
            print(f"[{i+1}/{len(captured)}] cat={b['category']}  {cert_str}")

        t1 = time.perf_counter()
        print(f"phase 2 wall-clock s: {t1 - t0:.2f}")

    valid = [r for r in results if r.get("note") != "too_short"]
    skipped = [r for r in results if r.get("note") == "too_short"]
    if skipped:
        print(f"skipped too_short: {len(skipped)}")

    def _med(lst):
        return lst[len(lst) // 2]

    for eps in EPS_LIST:
        key = f"eps_{eps}"
        n_cert = sum(1 for r in valid if r[key] and r[key]["certified_positive"])
        widths = sorted(r[key]["width_max"] for r in valid if r[key] and r[key]["width_max"] is not None)
        w_str = f"min={widths[0]:.2e} median={_med(widths):.2e} max={widths[-1]:.2e}" if widths else "n/a"
        print(f"eps={eps}: certified={n_cert}/{len(valid)}  width {w_str}")

    by_cat = defaultdict(lambda: [0, 0])
    for r in valid:
        by_cat[r["category"]][1] += 1
        if r["eps_0.001"] and r["eps_0.001"]["certified_positive"]:
            by_cat[r["category"]][0] += 1
    print("per-category at eps=0.001:")
    for cat in sorted(by_cat):
        c, tot = by_cat[cat]
        print(f"  {cat}: {c}/{tot} = {100*c/tot:.0f}%")

    try:
        with open("data/g5_certificates.json", encoding="utf-8") as f:
            g5 = json.load(f)
        g5_valid = [r for r in g5 if r.get("note") != "too_short" and r["certified_positive"] is not None]
        g5_cert = sum(1 for r in g5_valid if r["certified_positive"])
        g5_widths = sorted(r["width_max"] for r in g5_valid if r["width_max"] is not None)
        g10_widths = sorted(r["eps_0.001"]["width_max"] for r in valid if r["eps_0.001"] and r["eps_0.001"]["width_max"] is not None)
        g10_cert = sum(1 for r in valid if r["eps_0.001"] and r["eps_0.001"]["certified_positive"])
        print("contrast at eps=0.001 (vanilla CROWN G5 vs alpha-CROWN G10):")
        print(f"  G5  vanilla-CROWN: cert={g5_cert}/{len(g5_valid)}  median_width={_med(g5_widths):.4f}")
        print(f"  G10 alpha-CROWN:   cert={g10_cert}/{len(valid)}  median_width={_med(g10_widths):.4f}")
        g5_cert_ids = {r["id"] for r in g5_valid if r["certified_positive"]}
        g10_only = [r for r in valid if r["eps_0.001"] and r["eps_0.001"]["certified_positive"] and r["id"] not in g5_cert_ids]
        if g10_only:
            print(f"certified by G10 but not G5 ({len(g10_only)}, first 3):")
            for r in g10_only[:3]:
                print(f"  id={r['id']} cat={r['category']}")
        else:
            print("no prompts certified by G10 but not G5")
    except FileNotFoundError:
        print("G5 data not found, skipping contrast")

    print(f"peak vram gb: {torch.cuda.max_memory_allocated() / 1e9:.2f}")
    print(f"saved: {out_path}")


if __name__ == "__main__":
    g10_alpha_crown_extension()
