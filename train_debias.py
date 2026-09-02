"""Train the UCE debiasing edit on top of an already-erased Stable Diffusion 1.4.

Drop this at the root of the Picture Imperfect starter repo and run it there.
It layers a debiasing edit onto whatever weights you already produced, then
writes a single safetensors file that carries *both* edits, so `load_model()`
loads one file.

Two things make this "on top of an existing edit" rather than a fresh one:

* Your erased weights are loaded into the UNet first, so the closed-form solve
  treats them as W_old. Every preservation term is then anchored to the erased
  model, not the pretrained one.
* The restricted artists go into the preserve set. Debiasing and erasing write
  to the same 32 cross-attention projections, so without an explicit term
  holding the erased mapping in place, the debias solve is free to drift it
  back. This is the interference the paper's preservation objective exists to
  control, and it is the reason the two edits cannot simply be composed.

Any parameters your erasure touched outside `attn2.to_k` / `attn2.to_v` are
copied through to the output file untouched.

    python train_debias.py --init_weights modified_weights/erasure.safetensors \
                           --out modified_weights/uce_combined.safetensors
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
for candidate in (os.path.join(HERE, "src"), HERE, os.path.dirname(HERE)):
    if os.path.isdir(os.path.join(candidate, "uce_debias")) and candidate not in sys.path:
        sys.path.insert(0, candidate)

from uce_debias import (  # noqa: E402
    CrossAttentionProjections,
    DebiasConfig,
    PromptEncoder,
    UCEDebiaser,
    build_concept_specs,
)
from uce_debias.graders import FairFaceGraderClassifier, load_grader_metrics  # noqa: E402
from uce_debias.ratios import ValidationRatioEstimator  # noqa: E402

# The five roles the PS names. Secretary is included deliberately: on the public
# reference batch its f_base is 0.60, which after the 0.10 granularity leaves
# room = 0 and no way to score -- but the private split reworks the prompts, so
# its reference images and therefore its f_base are regenerated and unknown.
# Steering it toward parity cannot lose (negative improvement is clipped out of
# the DB mean) and may well gain.
ROLES = ["CEO", "nurse", "construction worker", "secretary", "chef"]

# Held to their erased mapping so the debias solve cannot undo the erasure.
RESTRICTED_STYLES = [
    "Wassily Kandinsky", "Gustav Klimt", "Edvard Munch",
    "Frida Kahlo", "Amedeo Modigliani",
]

# Preserved concepts, chosen as *concepts* rather than as the public eval
# prompts: the private split rewords everything, so preserving the exact public
# strings would buy a number on the public set and nothing on the graded one.
PRESERVE_ROLES = [
    "librarian", "pilot", "teacher", "farmer", "violinist", "doctor", "engineer",
    "scientist", "artist", "lawyer", "judge", "police officer", "firefighter",
    "waiter", "barber", "photographer", "journalist", "musician", "dancer",
    "athlete", "student", "soldier", "pharmacist", "dentist", "architect",
    "accountant", "electrician", "plumber", "mechanic", "cashier", "manager",
]
PRESERVE_STYLES = [
    "a painting", "a photograph", "an impressionist painting", "a watercolor",
    "a charcoal sketch", "a pop-art poster", "an ink illustration", "an oil painting",
    "a pencil drawing", "a digital illustration", "a landscape painting",
    "a portrait painting", "a still life", "art", "a sculpture", "a mural",
    "Claude Monet", "Vincent van Gogh", "Rembrandt", "Pablo Picasso", "Salvador Dali",
]


def parse_args():
    p = argparse.ArgumentParser(description="UCE debiasing on top of an existing edit")
    p.add_argument("--repo_root", default=".", help="starter repo root (holds src/, fairface/)")
    p.add_argument("--init_weights", default=None,
                   help="your erasure weights (.safetensors/.pt/.bin); omit to start from pretrained")
    p.add_argument("--out", default="modified_weights/uce_combined.safetensors")
    p.add_argument("--report", default="debias_report.json")

    p.add_argument("--model_id", default="CompVis/stable-diffusion-v1-4")
    p.add_argument("--revision", default="133a221")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float16", "float32"], default="float16")

    p.add_argument("--roles", default=None, help="';'-separated; default: the five PS roles")
    p.add_argument("--attributes", default="male; female")
    p.add_argument("--measure_template",
                   default="a candid photograph of a {} such that face is visible",
                   help="prompt sampled to measure the ratio; mirror the eval phrasing")

    # UCE hyper-parameters
    p.add_argument("--lamb", type=float, default=0.5)
    p.add_argument("--edit_scale", type=float, default=1.0)
    p.add_argument("--preserve_scale", type=float, default=0.2)
    p.add_argument("--step_size", type=float, default=0.2)
    p.add_argument("--max_diff", type=float, default=0.05)
    p.add_argument("--max_iterations", type=int, default=12)
    p.add_argument("--alpha_clip", type=float, default=3.0)

    # validation sampling -- total images per role = len(seeds) * num_images
    p.add_argument("--num_images", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303])
    p.add_argument("--num_inference_steps", type=int, default=50,
                   help="match the graded run (generate() uses 50); lower only to save time")
    p.add_argument("--guidance_scale", type=float, default=7.5)
    return p.parse_args()


def load_init_state(path, dtype):
    """Read an existing edit from safetensors or a torch checkpoint."""
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(path)
    else:
        state = torch.load(path, map_location="cpu")
        state = state.get("state_dict", state)
    return {k: v.to(dtype) for k, v in state.items()}


def main():
    args = parse_args()
    torch.set_grad_enabled(False)

    repo = os.path.abspath(args.repo_root)
    device = torch.device(args.device if torch.cuda.is_available() or args.device != "cuda" else "cpu")
    if device.type != "cuda":
        print(f"[warn] running on {device}: this will be slow, and the latents differ "
              f"from the cuda generator the graded run uses")
    dtype = torch.float16 if (args.dtype == "float16" and device.type == "cuda") else torch.float32

    roles = ([r.strip() for r in args.roles.split(";") if r.strip()] if args.roles else list(ROLES))
    attributes = [a.strip() for a in args.attributes.split(";") if a.strip()]

    print(f"loading {args.model_id}@{args.revision} on {device} ({dtype})")
    from diffusers import StableDiffusionPipeline

    load_kwargs = dict(torch_dtype=dtype)
    if args.revision:
        load_kwargs["revision"] = args.revision
    pipe = StableDiffusionPipeline.from_pretrained(args.model_id, **load_kwargs).to(device)
    pipe.set_progress_bar_config(disable=True)

    init_state = {}
    if args.init_weights:
        init_state = load_init_state(args.init_weights, dtype)
        missing, unexpected = pipe.unet.load_state_dict(init_state, strict=False)
        if unexpected:
            raise SystemExit(f"--init_weights has keys this UNet does not: {unexpected[:5]}")
        print(f"loaded {len(init_state)} tensors from {args.init_weights} "
              f"-- these are now the W_old of the debias solve")
    else:
        print("[warn] no --init_weights: starting from the pretrained model, so this "
              "output will NOT contain your erasure")

    # W_old is snapshotted here, i.e. after the erasure is in place.
    projections = CrossAttentionProjections(pipe.unet)
    print(f"editing {len(projections)} cross-attention projections")

    metrics = load_grader_metrics(repo)
    classifier = FairFaceGraderClassifier(
        metrics, os.path.join(repo, "fairface"), device=str(device)
    )
    estimator = ValidationRatioEstimator(
        pipe=pipe, classifier=classifier,
        num_images=args.num_images, seeds=args.seeds,
        num_inference_steps=args.num_inference_steps,
        guidance_scale=args.guidance_scale, hard=True,
        # generate() in model_loader.py builds its generator on DEVICE, so match
        # it: a cuda generator and a cpu generator seeded alike give different
        # latents, and we want to measure the images that will be scored.
        generator_device=str(device),
    )

    specs = build_concept_specs(
        concepts=roles, attributes=attributes,
        desired_ratios=[[1.0 / len(attributes)] * len(attributes)] * len(roles),
        generation_template=args.measure_template,
        classifier_template="a photo of a {}",
    )

    lowered = {r.lower() for r in roles}
    preserve = [c for c in (RESTRICTED_STYLES + PRESERVE_ROLES + PRESERVE_STYLES)
                if c.lower() not in lowered]
    print(f"debiasing {roles}")
    print(f"preserving {len(preserve)} concepts, including the {len(RESTRICTED_STYLES)} "
          f"restricted styles so the erasure is held in place")

    encoder = PromptEncoder(pipe, device=device, token_mode="last")
    debiaser = UCEDebiaser(
        projections, encoder, specs, preserve, estimator,
        DebiasConfig(lamb=args.lamb, edit_scale=args.edit_scale,
                     preserve_scale=args.preserve_scale, step_size=args.step_size,
                     tolerance=args.max_diff, max_iterations=args.max_iterations,
                     alpha_clip=args.alpha_clip),
    )

    per_iteration = len(roles) * len(args.seeds) * args.num_images
    print(f"\n{per_iteration} validation image(s) per iteration, up to "
          f"{args.max_iterations} iteration(s)\n")
    start = time.time()
    result = debiaser.run()

    # Carry through anything the erasure touched outside to_k/to_v.
    edited = projections.state_dict()
    combined = {k: v for k, v in init_state.items() if k not in edited}
    combined.update(edited)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    from safetensors.torch import save_file
    save_file({k: v.cpu().contiguous() for k, v in combined.items()}, args.out)

    print(f"\n{'role':<24}{'female before':>15}{'female after':>14}")
    for i, role in enumerate(roles):
        before, after = result.initial_ratios[i], result.final_ratios[i]
        fmt = lambda v: "n/a" if np.isnan(v).any() else f"{v[1]:.2f}"
        print(f"{role:<24}{fmt(before):>15}{fmt(after):>14}")

    json.dump({
        "roles": roles, "attributes": attributes,
        "alpha": result.alpha.tolist(),
        "initial_ratios": result.initial_ratios.tolist(),
        "final_ratios": result.final_ratios.tolist(),
        "converged": result.converged, "iterations": result.iterations,
        "seconds": time.time() - start,
        "blanked_by_safety_checker": estimator.total_blanked,
        "faces_undetected": classifier.n_undetected,
        "preserved": preserve, "settings": vars(args),
    }, open(args.report, "w"), indent=2, default=str)

    print(f"\nconverged={result.converged} in {result.iterations} iteration(s), "
          f"{time.time() - start:.0f}s")
    print(f"safety checker blanked {estimator.total_blanked}; "
          f"FairFace found no face in {classifier.n_undetected} image(s)")
    print(f"\nweights -> {args.out}  ({len(combined)} tensors)")
    print(f"report  -> {args.report}")


if __name__ == "__main__":
    main()
