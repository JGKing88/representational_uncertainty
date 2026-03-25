"""TransformerLens hook helpers for perturbation experiments."""
import torch
from functools import partial
from transformer_lens import HookedTransformer
import transformer_lens.utils as tl_utils


def resid_act_name(model: HookedTransformer, perturb_layer: int) -> str:
    """Hook name for the residual at perturb_layer.

    perturb_layer in [0, n_layers-1] -> resid_pre of that block.
    perturb_layer == n_layers         -> resid_post of the last block.
    """
    if perturb_layer == model.cfg.n_layers:
        return tl_utils.get_act_name("resid_post", model.cfg.n_layers - 1)
    return tl_utils.get_act_name("resid_pre", perturb_layer)


@torch.no_grad()
def cache_resid_pre_at_layer(model: HookedTransformer, tokens, perturb_layer, batch_size):
    """Cache residual stream activations at a specific layer for all tokens."""
    N, T = tokens.shape
    block_idx = min(perturb_layer, model.cfg.n_layers - 1)
    layer_device = next(model.blocks[block_idx].parameters()).device
    cached = torch.empty(N, T, model.cfg.d_model, device=layer_device,
                         dtype=next(model.parameters()).dtype)

    def _save(input, hook, sl):
        cached[sl] = input

    for i in range(0, N, batch_size):
        sl = slice(i, min(i + batch_size, N))
        batch = tokens[sl].to(model.cfg.device)
        fwd_hooks = [(resid_act_name(model, perturb_layer), partial(_save, sl=sl))]
        model.run_with_hooks(batch, return_type=None, fwd_hooks=fwd_hooks)
        model.reset_hooks()
    return cached


@torch.no_grad()
def forward_from_layer(model: HookedTransformer, resid, start_layer: int, layer_callback=None):
    """Run forward pass from a given layer using cached activations.

    Args:
        resid: (B, T, d_model) input to start_layer (resid_pre of start_layer).
        start_layer: Layer index to start from.
        layer_callback: Optional callable(layer_idx, resid_cpu) called at each layer.

    Returns:
        logits: (B, T, vocab_size)
    """
    x = resid
    for l in range(start_layer, model.cfg.n_layers):
        block_device = next(model.blocks[l].parameters()).device
        if x.device != block_device:
            x = x.to(block_device)
        if layer_callback is not None:
            layer_callback(l, x.detach().cpu())
        x = model.blocks[l](x)

    ln_params = list(model.ln_final.parameters())
    ln_device = ln_params[0].device if ln_params else x.device
    if x.device != ln_device:
        x = x.to(ln_device)
    x = model.ln_final(x)

    unembed_device = next(model.unembed.parameters()).device
    if x.device != unembed_device:
        x = x.to(unembed_device)
    logits = model.unembed(x)
    return logits


def apply_point_perturb(resid, token_idx, vec, magnitude: float):
    """Apply a perturbation scaled by activation norm at a specific token.

    Args:
        resid: (B, T, d) residual stream.
        token_idx: Token position to perturb.
        vec: (d,) or (B, d) perturbation direction.
        magnitude: Scalar multiplier (perturbation = vec * ||act|| * magnitude).

    Returns:
        Perturbed residual (clone of input).
    """
    B, T, d = resid.shape
    base = resid.clone()
    norms = base[:, token_idx, :].norm(dim=-1, keepdim=True)
    if vec.dim() == 1:
        vec = vec.unsqueeze(0).expand(B, -1)
    base[:, token_idx, :] = base[:, token_idx, :] + vec * norms * magnitude
    return base
