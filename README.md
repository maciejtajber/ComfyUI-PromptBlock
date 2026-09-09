# ComfyUI-PromptBlock

> **Stop writing 300-word prompt blobs for Flux. Stack modular prompt blocks with step timing, vector normalization, and spatial masks.**

![ComfyUI Node](https://img.shields.io/badge/ComfyUI-Custom%20Node-000000?style=flat-square)
![License: MIT](https://img.shields.io/badge/License-MIT-black?style=flat-square)
![Flux.1](https://img.shields.io/badge/Optimized%20for-Flux.1-black?style=flat-square)

![ComfyUI-PromptBlock Surgical Pattern](assets/workflow.png)

---

## Why this exists

In **Flux.1**, large monolithic prompts introduce two real problems:
1. **Token Bleed:** Stuffing identity, wardrobe, lighting, and textures into one text box forces the encoder to compromise, often ignoring subtle cues.
2. **Timing Mismatch:** Diffusion models establish **composition & structure in the first 30–40% of steps**, and **surfaces, textures & lighting in the last 60%**. Standard conditioning fires every word across all steps.

**`PromptBlock`** lets you break prompts into chainable slots that fire only during the steps they belong to.

---

## The Recommended Pattern: Surgical Intervention (2–3 Blocks Max)

In production, **chaining more than 3 blocks is usually counter-productive** — conditioning strengths compound, increasing inference time and risking oversaturated color clipping on 24GB GPUs.

The most effective pattern is **Surgical Intervention**:

1. **Block 1 (Base Anchor):** Sets subject, pose, and framing early (`0.00 → 0.35`, `ADDITIVE`).
2. **Block 2 (Surgical Fix + Mask):** When Flux ignores a specific material, detail, or jewelry, isolate that concept here with targeted timing (`0.35 → 0.85`), boosted strength, and a **spatial mask** to inject it without altering the rest of the frame.
3. **Block 3 (Atmospheric / Grade):** Finishes lighting, specularity, and tone in the final steps (`0.60 → 1.00`).

---

## Core Controls

- **Step Timing (`start_step` → `end_step`):** Controls when each block speaks to the sampler. Early blocks (`0.0–0.35`) own the layout; late blocks (`0.35+`) refine materials and lighting.
- **Normalization (`weight_type`):** Use `ADDITIVE` for standard passes. If secondary blocks start blowing out contrast or color, switch to `A_NORM` to scale the tensor magnitude to the prior block.
- **Spatial Masking (`mask`):** Connect any mask (e.g. from `MaskEditor`) to restrict that block's tokens strictly to a painted region.
- **Instant Bypass (`enabled`):** Toggle individual blocks ON/OFF to test prompt variations without unwiring your graph.

---

## Installation

Inside your ComfyUI directory:

```bash
cd custom_nodes
git clone https://github.com/maciejtajber/ComfyUI-PromptBlock.git
```

Restart ComfyUI. Find the node under:  
**`conditioning` → `Prompt Block (Step & Zone Conditioning)`**

---

## Author & License

Built by **[MATA](https://github.com/maciejtajber)** (Maciej Tajber).  
MIT License — free for commercial and personal production.
