"""
ComfyUI-PromptBlock — Step-Scheduled Semantic Conditioning for Flux
Author: Maciej Tajber (https://github.com/maciejtajber)
License: MIT

Single-slot, chainable prompt conditioning node for Flux diffusion models.
Encodes discrete semantic zones of a prompt and merges them with step scheduling,
PyTorch vector normalization (A_NORM), and optional spatial masking.
"""

import torch

SOFT_LIMIT = 200  # Character warning threshold
HARD_LIMIT = 400  # Character limit threshold


class PromptBlock:
    """
    Discrete prompt zone encoder with step scheduling, vector normalization,
    and sequence-length tensor padding.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "clip": ("CLIP",),
                "label": ("STRING", {
                    "default": "zone",
                    "multiline": False,
                }),
                "text": ("STRING", {
                    "default": "",
                    "multiline": True,
                }),
                "enabled": ("BOOLEAN", {
                    "default": True,
                    "label_on": "ON",
                    "label_off": "OFF",
                }),
                "strength": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 2.0,
                    "step": 0.05,
                }),
                "weight_type": (["ADDITIVE", "A_NORM"], {
                    "default": "ADDITIVE",
                }),
                "start_step": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
                "end_step": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                }),
                "merge_mode": (["concat", "combine"], {
                    "default": "concat",
                }),
            },
            "optional": {
                "conditioning_in": ("CONDITIONING",),
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("CONDITIONING",)
    RETURN_NAMES = ("conditioning",)
    FUNCTION = "encode_block"
    CATEGORY = "conditioning"
    DESCRIPTION = (
        "PromptBlock — Discrete prompt zone conditioning with step scheduling & normalization.\n"
        "• enabled: Bypass zone without unwiring graph.\n"
        "• weight_type ADDITIVE: Full-strength merge. A_NORM: Magnitude-normalized merge to prevent blowout.\n"
        "• merge_mode concat: Distinct zones stay independent. combine: Blends with previous block.\n"
        "• TIMING: Early steps (0.0–0.4) drive composition/identity. Late steps (0.4–1.0) refine materials/style.\n"
        "• MASK: Connect spatial mask to isolate zone to specific bounding area."
    )

    def _length_warning(self, label, text):
        n = len(text)
        if n > HARD_LIMIT:
            print(f"[PromptBlock:{label}] WARNING: {n} chars exceeds {HARD_LIMIT} threshold — quality may degrade.")
        elif n > SOFT_LIMIT:
            print(f"[PromptBlock:{label}] NOTICE: {n} chars — consider trimming for optimal CLIP focus.")

    def _encode_text(self, clip, text):
        """CLIP-encode a text block. Returns (cond_tensor, output_dict)."""
        tokens = clip.tokenize(text)
        output = clip.encode_from_tokens(tokens, return_pooled=True, return_dict=True)
        cond = output.pop("cond")
        return cond, output

    def _apply_scheduling(self, output_dict, start_step, end_step, strength, mask):
        """Build ComfyUI metadata dict for per-block scheduling and spatial masking."""
        meta = dict(output_dict)
        if start_step > 0.0:
            meta["start_percent"] = float(start_step)
        if end_step < 1.0:
            meta["end_percent"] = float(end_step)
        meta["strength"] = float(strength)
        if mask is not None:
            meta["mask"] = mask
            meta["mask_strength"] = float(strength)
            meta["set_area_to_bounds"] = False
        return meta

    def _scale_cond(self, cond, strength, weight_type, ref_cond=None):
        """
        Scale conditioning tensor.
        ADDITIVE: Direct multiplication.
        A_NORM: Normalize to ref_cond magnitude first, then scale by strength.
        """
        if weight_type == "A_NORM" and ref_cond is not None:
            ref_norm = ref_cond.norm(dim=-1, keepdim=True).mean() + 1e-8
            cond_norm = cond.norm(dim=-1, keepdim=True).mean() + 1e-8
            cond = cond * (ref_norm / cond_norm)
        return cond * float(strength)

    def encode_block(
        self,
        clip,
        label,
        text,
        enabled,
        strength,
        weight_type,
        start_step,
        end_step,
        merge_mode,
        conditioning_in=None,
        mask=None,
    ):
        label_clean = (label or "zone").strip() or "zone"

        # Disabled pass-through
        if not enabled:
            if conditioning_in is not None:
                return (conditioning_in,)
            cond, output = self._encode_text(clip, "")
            meta = self._apply_scheduling(output, 0.0, 1.0, 1.0, None)
            return ([[cond, meta]],)

        text_clean = (text or "").strip()

        # Empty / zero strength pass-through
        if not text_clean or strength <= 0.0:
            if conditioning_in is not None:
                return (conditioning_in,)
            cond, output = self._encode_text(clip, "")
            meta = self._apply_scheduling(output, 0.0, 1.0, 1.0, None)
            return ([[cond, meta]],)

        # Encode block
        self._length_warning(label_clean, text_clean)
        cond, output = self._encode_text(clip, text_clean)

        # Determine reference conditioning for A_NORM
        ref_cond = None
        if weight_type == "A_NORM" and conditioning_in is not None:
            prev_chain = list(conditioning_in)
            if prev_chain:
                ref_cond = prev_chain[-1][0]

        cond_scaled = self._scale_cond(cond, strength, weight_type, ref_cond)
        meta = self._apply_scheduling(output, start_step, end_step, strength, mask)

        this_block = [cond_scaled, meta]

        # First block in chain
        if conditioning_in is None:
            return ([this_block],)

        # Chain concatenation
        if merge_mode == "concat":
            return (list(conditioning_in) + [this_block],)

        # Combine mode: weighted average against preceding block
        prev_chain = list(conditioning_in)
        if not prev_chain:
            return ([this_block],)

        prev_block = prev_chain[-1]
        prev_cond, prev_meta = prev_block[0], prev_block[1]
        prev_strength = float(prev_meta.get("strength", 1.0))

        # Pad sequence length to avoid shape mismatch
        max_len = max(prev_cond.shape[1], cond_scaled.shape[1])

        def _pad(t, target):
            if t.shape[1] >= target:
                return t
            pad = torch.zeros(
                t.shape[0], target - t.shape[1], t.shape[2],
                dtype=t.dtype, device=t.device
            )
            return torch.cat([t, pad], dim=1)

        a = _pad(prev_cond, max_len)
        b = _pad(cond_scaled, max_len)
        total = prev_strength + float(strength)
        if total <= 0:
            total = 1.0
        blended = (a * (prev_strength / total)) + (b * (float(strength) / total))

        merged_meta = dict(meta)
        merged_meta["strength"] = total / 2.0

        return (prev_chain[:-1] + [[blended, merged_meta]],)


NODE_CLASS_MAPPINGS = {
    "PromptBlock": PromptBlock,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PromptBlock": "Prompt Block (Step & Zone Conditioning)",
}
