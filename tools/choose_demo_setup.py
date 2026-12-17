"""Overnight 2026-12-18, phase D: choose the demo's default set-up on ISL-FS VALIDATION, then
report TEST CER of the old default vs the new default.

Candidates = models x {no TTA, TTA log-prob mean, TTA prob mean} x {no LM, LM}. For the LM,
the same small grid is searched for every model/TTA (variant "all", alpha x beta below);
the best grid point counts. Everything is decoded by tools/compare_decoding.py (cached).

Choice rule (validation only): lowest beam CER. A candidate replaces the current default
only if it is strictly better; on equal CER the simpler one wins (no TTA before TTA, the
current model before a new one).

    python -m tools.choose_demo_setup val      # -> results/overnight/val_comparison.{json,md}
    python -m tools.choose_demo_setup test     # old vs chosen default on TEST (run once, at the end)
"""
import json
import os
import subprocess
import sys
from pathlib import Path

OUT = Path("results/overnight")
MODELS = {   # key -> (checkpoint, config); the first one is the CURRENT default model
    "epoch84": ("models/demo_model.pt", "models/demo_config.yaml"),
    "finetune_isign": ("checkpoints/finetune_isign/standard/seed0/best.pt",
                       "results/runs/finetune_isign/standard/seed0/config.yaml"),
}
TTAS = {"none": [], "tta_logprob": ["--tta", "0.9", "1.0", "1.1", "--tta-mode", "logprob"],
        "tta_prob": ["--tta", "0.9", "1.0", "1.1", "--tta-mode", "prob"]}
ALPHA, BETA = ["0.3", "0.5", "0.7", "1.0"], ["1", "2", "3"]
from tools.compare_decoding import pick_best  # noqa: E402

CURRENT = {"model": "epoch84", "tta": "none", "lm": None}     # the old default (before tonight)
WORKERS = os.environ.get("DECODE_WORKERS", "4")


def run(model: str, tta: str, split: str, extra: list) -> dict:
    """compare_decoding for one model + TTA; reuses an earlier result only if it was made
    from the same checkpoint file (fingerprint) with the same LM grid."""
    from tools.compare_decoding import fingerprint
    ckpt, cfg = MODELS[model]
    tag = f"D_{model}_{tta}"
    out = Path(f"results/lm/decoding_{tag}_{split}.json")
    if out.exists():
        old = json.load(open(out))
        lm = extra[extra.index("--lm") + 1:extra.index("--alpha")] if "--lm" in extra else []
        alpha = [float(a) for a in extra[extra.index("--alpha") + 1:extra.index("--beta")]] if lm else None
        beta = [float(b) for b in extra[extra.index("--beta") + 1:]] if lm else None
        if old.get("model_fingerprint") == fingerprint(ckpt) and (not lm or old.get("lm_grid") == [lm, alpha, beta]):
            print(f"reusing {out}")
            return old
    subprocess.run([sys.executable, "-m", "tools.compare_decoding", "--model", ckpt, "--config", cfg,
                    "--tag", tag, "--split", split, "--workers", WORKERS, *TTAS[tta], *extra], check=True)
    return json.load(open(f"results/lm/decoding_{tag}_{split}.json"))


def choose(only: str | None = None) -> None:
    rows = []
    for model, (ckpt, _) in MODELS.items():
        if only and model != only:
            continue
        if not Path(ckpt).exists():
            print(f"skip {model}: {ckpt} not found")
            continue
        for tta in TTAS:
            r = run(model, tta, "val", ["--lm", "all", "--alpha", *ALPHA, "--beta", *BETA])
            best = pick_best(r["beam_lm"])            # ties: steadiest grid neighbourhood
            rows.append({"model": model, "tta": tta, "lm": None, "cer_greedy": r["greedy"]["cer"],
                         "cer_beam": r["beam"]["cer"], "exact_beam": r["beam"]["exact"]})
            rows.append({"model": model, "tta": tta, "lm": {"variant": best["lm"], "alpha": best["alpha"],
                                                             "beta": best["beta"]},
                         "cer_greedy": r["greedy"]["cer"], "cer_beam": best["cer"], "exact_beam": best["exact"],
                         "decode_ms_per_clip": best["decode_ms_per_clip"],
                         "model_ms_per_clip": r["model_ms_per_clip"]})
    order = {m: i for i, m in enumerate(MODELS)}
    tta_order = {t: i for i, t in enumerate(TTAS)}
    # lowest CER; ties: current model first, no TTA first, no LM first
    ranked = sorted(rows, key=lambda r: (round(r["cer_beam"], 6), order[r["model"]], tta_order[r["tta"]],
                                         r["lm"] is not None))
    chosen = ranked[0]
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"split": "val (ISL-FS standard, 101 clips)", "rows": rows, "chosen": chosen,
               "rule": __doc__.split("Choice rule")[1].split("\n\n")[0].strip()},
              open(OUT / "val_comparison.json", "w"), indent=1)
    lines = ["# Demo set-up comparison on ISL-FS VALIDATION (tools/choose_demo_setup.py)", "",
             "Beam width 10. LM = best point of the grid (variant all, alpha "
             f"{'/'.join(ALPHA)}, beta {'/'.join(BETA)}) for that model + TTA.", "",
             "| Model | TTA | LM | CER greedy | CER beam | Exact (beam) |", "|---|---|---|---|---|---|"]
    for r in rows:
        lm = f"all a={r['lm']['alpha']} b={r['lm']['beta']}" if r["lm"] else "no"
        mark = " **(chosen)**" if r is chosen else ""
        lines.append(f"| {r['model']}{mark} | {r['tta']} | {lm} | {r['cer_greedy']:.4f} | "
                     f"{r['cer_beam']:.4f} | {r['exact_beam']}/101 |")
    (OUT / "val_comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def test_report() -> None:
    chosen = json.load(open(OUT / "val_comparison.json"))["chosen"]
    out = {}
    for name, c in (("old_default", CURRENT), ("new_default", chosen)):
        extra = (["--lm", c["lm"]["variant"], "--alpha", str(c["lm"]["alpha"]), "--beta", str(c["lm"]["beta"])]
                 if c["lm"] else [])
        r = run(c["model"], c["tta"], "test", extra)
        beam = r["best_lm"] if c["lm"] else r["beam"]
        out[name] = {"setup": c, "cer_greedy": r["greedy"]["cer"], "cer_beam": beam["cer"],
                     "exact_beam": beam["exact"], "n_clips": r["n_clips"]}
    json.dump(out, open(OUT / "test_old_vs_new.json", "w"), indent=1)
    lines = ["# TEST CER: old vs new demo default (ISL-FS standard test, 202 clips)", "",
             "Settings were fixed on validation before this run (val_comparison.md).", "",
             "| | Model | TTA | LM | CER greedy | CER beam | Exact (beam) |", "|---|---|---|---|---|---|---|"]
    for name, r in out.items():
        c = r["setup"]
        lm = f"all a={c['lm']['alpha']} b={c['lm']['beta']}" if c["lm"] else "no"
        lines.append(f"| {name.replace('_', ' ')} | {c['model']} | {c['tta']} | {lm} | {r['cer_greedy']:.4f} | "
                     f"{r['cer_beam']:.4f} | {r['exact_beam']}/{r['n_clips']} |")
    lines += ["", "Greedy decoding ignores the LM, so greedy only changes with the model / TTA."]
    (OUT / "test_old_vs_new.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "val":
        choose(sys.argv[2] if len(sys.argv) > 2 else None)    # optional: one model only (pre-compute)
    else:
        test_report()
