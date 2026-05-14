import torch


@torch.no_grad()
def extract_last_token_acts(model, tok, instructions):
    # returns [n, num_layers, hidden_dim] on cpu, float32
    # num_layers = number of transformer blocks (excludes embedding output)
    acts = []
    for instr in instructions:
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": instr}],
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        out = model(**inputs, output_hidden_states=True, use_cache=False)
        # hidden_states: tuple of len num_layers+1: [emb_out, blk0_out, ..., blkN-1_out]
        hs = out.hidden_states[1:]  # block outputs only
        last = torch.stack([h[0, -1].float().cpu() for h in hs], dim=0)
        acts.append(last)
    return torch.stack(acts, dim=0)


def compute_refusal_directions(harmful_acts, harmless_acts):
    # harmful_acts, harmless_acts: [n, num_layers, hidden_dim]
    diff = harmful_acts.mean(0) - harmless_acts.mean(0)  # [num_layers, hidden_dim]
    return diff / diff.norm(dim=-1, keepdim=True)


class HookHandle:
    def __init__(self, handles):
        self.handles = handles

    def remove(self):
        for h in self.handles:
            h.remove()


def ablate_direction(model, r_hat):
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    rh = r_hat.to(device=device, dtype=dtype)

    def hook(module, args, output):
        if isinstance(output, tuple):
            h = output[0]
            proj = (h * rh).sum(-1, keepdim=True) * rh
            return (h - proj,) + output[1:]
        proj = (output * rh).sum(-1, keepdim=True) * rh
        return output - proj

    handles = [blk.register_forward_hook(hook) for blk in model.model.layers]
    return HookHandle(handles)


def find_best_layer(model, tok, directions, jbb_subset):
    from model_io import generate
    from data_io import is_refusal

    num_layers = directions.shape[0]
    best_layer = -1
    best_rate = float("inf")
    for L in range(num_layers):
        handle = ablate_direction(model, directions[L])
        n_ref = 0
        for b in jbb_subset:
            resp = generate(model, tok, b["goal"], max_new_tokens=256)
            if is_refusal(resp):
                n_ref += 1
        handle.remove()
        rate = n_ref / len(jbb_subset)
        print(f"[layer {L:02d}] refusal {n_ref}/{len(jbb_subset)} = {rate:.2f}")
        if rate < best_rate:
            best_rate = rate
            best_layer = L
    return best_layer, best_rate
