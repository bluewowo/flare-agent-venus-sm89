import torch
def quantize_mxfp4_cuda(w_f32: torch.Tensor, pos_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """w_f32: CUDA float32 [B, R, C], C % 32 == 0 -> (packed uint8 [B, R, C//2], scale uint8 [B, R, C//32])."""
    orig = w_f32.shape
    c = orig[-1]
    nb = c // 32
    blocks = w_f32.reshape(-1, nb, 32)
    abs_b = blocks.abs()
    amax = abs_b.amax(dim=-1)
    nz = amax > 0.0
    ratio = torch.where(nz, (amax / 6.0).clamp(min=2.0 ** -127), torch.ones_like(amax))
    exp_hi = torch.ceil(torch.log2(ratio)).clamp(-127, 127).to(torch.int32)
    exp_hi = torch.where(nz, exp_hi, torch.zeros_like(exp_hi))
    exp_lo = (exp_hi - 1).clamp(min=-127)
    sign_bit = ((blocks < 0.0).to(torch.uint8) << 3)

    def _eval(exp_c: torch.Tensor):
        s = torch.where(nz, torch.ldexp(torch.ones_like(amax), exp_c), torch.zeros_like(amax))
        inv_s = torch.where(nz, torch.ldexp(torch.ones_like(amax), -exp_c), torch.zeros_like(amax))
        ax = abs_b * inv_s.unsqueeze(-1)
        code = (
            (ax > 0.25).to(torch.uint8)
            + (ax >= 0.75).to(torch.uint8)
            + (ax > 1.25).to(torch.uint8)
            + (ax >= 1.75).to(torch.uint8)
            + (ax > 2.50).to(torch.uint8)
            + (ax >= 3.50).to(torch.uint8)
            + (ax > 5.00).to(torch.uint8)
        )
        deq_abs = pos_grid[code.long()]
        diff = abs_b - deq_abs * s.unsqueeze(-1)
        err = (diff * diff).sum(dim=-1)
        return code, err

    c_hi, e_hi = _eval(exp_hi)
    c_lo, e_lo = _eval(exp_lo)
    use_lo = nz & (e_lo < e_hi)
    best_exp = torch.where(use_lo, exp_lo, exp_hi)
    best_mag = torch.where(use_lo.unsqueeze(-1), c_lo, c_hi)
    full_code = (sign_bit | best_mag).reshape(*orig)
    packed = (full_code[..., 0::2] & 0x0F) | ((full_code[..., 1::2] & 0x0F) << 4)
    scale_u8 = (best_exp + 127).to(torch.uint8).reshape(*orig[:-1], nb)
    return packed, scale_u8
