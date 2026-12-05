"""
collect_results.py

Walk a results tree produced by inverse_solve.py / eval_inverse.py and emit
paper-ready tables (CSV + LaTeX) with mean +/- 95% CI over the test images.

For each run directory we read:
    config.json   -> method, task, prior_algo, prior_stage   (grouping keys)
    metrics.json  -> per_image [{psnr,ssim,lpips}, ...]       (-> mean +/- CI)
    eval.json     -> diversity {pairwise_lpips, pairwise_rmse, perpixel_std}

Rows  = method x (prior_algo-prior_stage); one LaTeX table per task.
Columns = PSNR (up), SSIM (up), LPIPS (down) [+ diversity cols if present].
Best per column is bolded (max for up-metrics / diversity, min for LPIPS).

Usage:
    python collect_results.py \\
        --roots results/inverse/celeba_hq \\
        --out_csv results/inverse/celeba_hq/_tables/inpainting.csv \\
        --out_tex results/inverse/celeba_hq/_tables/inpainting.tex \\
        --diversity
"""

import argparse
import csv
import glob
import json
import math
import os
from collections import defaultdict

UP = {"psnr", "ssim", "div_lpips", "div_rmse", "div_std"}  # higher is better
DOWN = {"lpips"}                                            # lower is better
PRETTY = {"psnr": "PSNR$\\uparrow$", "ssim": "SSIM$\\uparrow$",
          "lpips": "LPIPS$\\downarrow$",
          "div_lpips": "Div-LPIPS$\\uparrow$",
          "div_rmse": "Div-RMSE$\\uparrow$",
          "div_std": "Div-std$\\uparrow$"}


def mean_ci(vals):
    """Return (mean, 95% CI half-width, n)."""
    vals = [v for v in vals if v is not None]
    n = len(vals)
    if n == 0:
        return None, None, 0
    m = sum(vals) / n
    if n < 2:
        return m, 0.0, n
    var = sum((v - m) ** 2 for v in vals) / (n - 1)
    ci = 1.96 * math.sqrt(var) / math.sqrt(n)
    return m, ci, n


def deg_tag(cfg):
    """Degradation-strength suffix that distinguishes separate tables
    (e.g. sr_bicubic at x4 vs x8, box_inpaint at 80 vs 128)."""
    task = cfg.get("task", "")
    if task == "box_inpaint":
        return f"box{cfg.get('box_size')}"
    if task == "random_inpaint":
        return f"mr{cfg.get('mask_ratio')}"
    if task in ("sr_avgpool", "sr_bicubic"):
        return f"x{cfg.get('scale')}"
    return ""  # deblur_gauss / deblur_motion / colorization are already distinct


def task_full(cfg):
    d = deg_tag(cfg)
    return cfg.get("task", "?") + (f"_{d}" if d else "")


def solver_tag(cfg):
    """Solver hyperparameters only (no degradation params)."""
    if cfg.get("method") == "flowdps":
        return f"dclr{cfg.get('dc_lr')}_eta{cfg.get('eta')}_nfe{cfg.get('nfe')}"
    if cfg.get("method") == "pnpflow":
        return f"lr{cfg.get('pnp_lr')}_a{cfg.get('alpha')}_nfe{cfg.get('nfe')}"
    return ""


def load_run(run_dir):
    cfg_p = os.path.join(run_dir, "config.json")
    met_p = os.path.join(run_dir, "metrics.json")
    if not (os.path.exists(cfg_p) and os.path.exists(met_p)):
        return None
    cfg = json.load(open(cfg_p))
    met = json.load(open(met_p))
    per = met.get("per_image", [])
    row = {
        "task": task_full(cfg),  # tables are grouped by the full task (incl. strength)
        "method": cfg.get("method", met.get("method", "?")),
        "algo": cfg.get("prior_algo", "unknown"),
        "stage": cfg.get("prior_stage", "unknown"),
        "hp": solver_tag(cfg),
        "dir": run_dir,
    }
    for k in ("psnr", "ssim", "lpips"):
        row[k] = mean_ci([d.get(k) for d in per])
    # diversity (optional)
    ev_p = os.path.join(run_dir, "eval.json")
    if os.path.exists(ev_p):
        div = (json.load(open(ev_p)) or {}).get("diversity") or {}
        row["div_lpips"] = (div.get("pairwise_lpips"), None,
                            div.get("n_images", 0))
        row["div_rmse"] = (div.get("pairwise_rmse"), None,
                           div.get("n_images", 0))
        row["div_std"] = (div.get("perpixel_std"), None,
                          div.get("n_images", 0))
    return row


def fmt(cell, best=False):
    if cell is None or cell[0] is None:
        return "--"
    m, ci, _ = cell
    s = f"{m:.3f}" if ci in (None, 0.0) else f"{m:.3f}\\,$\\pm$\\,{ci:.3f}"
    return f"\\textbf{{{s}}}" if best else s


def tex(s):
    """Escape LaTeX-special underscores in labels/captions."""
    return str(s).replace("_", "\\_")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--roots", nargs="+", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--out_tex", required=True)
    p.add_argument("--diversity", action="store_true",
                   help="Include diversity columns if eval.json has them.")
    p.add_argument("--show_hparams", action="store_true",
                   help="Append the hyperparameter tag to row labels and keep "
                        "tuning variants as distinct rows (for grid search).")
    return p.parse_args()


def main():
    args = parse_args()
    rows = []
    seen = set()
    for root in args.roots:
        for met in glob.glob(os.path.join(root, "**", "metrics.json"),
                             recursive=True):
            d = os.path.dirname(met)
            if d in seen:
                continue
            seen.add(d)
            r = load_run(d)
            if r:
                rows.append(r)
    if not rows:
        print("[warn] no runs found.")
        return

    cols = ["psnr", "ssim", "lpips"]
    if args.diversity and any("div_lpips" in r for r in rows):
        cols += ["div_lpips", "div_rmse", "div_std"]

    # ---- CSV (flat) ----
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        head = ["task", "method", "algo", "stage", "n"]
        for c in cols:
            head += [f"{c}_mean", f"{c}_ci"]
        w.writerow(head)
        for r in sorted(rows, key=lambda x: (x["task"], x["method"],
                                             x["algo"], x["stage"])):
            n = r["psnr"][2] if r.get("psnr") else 0
            line = [r["task"], r["method"], r["algo"], r["stage"], n]
            for c in cols:
                cell = r.get(c)
                line += [("" if not cell or cell[0] is None else f"{cell[0]:.5f}"),
                         ("" if not cell or cell[1] is None else f"{cell[1]:.5f}")]
            w.writerow(line)
    print(f"[csv] {args.out_csv}")

    # ---- LaTeX (one table per task) ----
    by_task = defaultdict(list)
    for r in rows:
        by_task[r["task"]].append(r)

    lines = []
    for task in sorted(by_task):
        trows = sorted(by_task[task],
                       key=lambda x: (x["method"], x["algo"], x["stage"],
                                      x["hp"]))
        # best per column
        best = {}
        for c in cols:
            vals = [(i, tr[c][0]) for i, tr in enumerate(trows)
                    if tr.get(c) and tr[c][0] is not None]
            if vals:
                best[c] = (min if c in DOWN else max)(vals, key=lambda t: t[1])[0]

        ncol = len(cols)
        lines.append("\\begin{table}[t]\\centering")
        lines.append(f"\\caption{{Inverse-problem results: {tex(task)}. "
                     f"Mean $\\pm$ 95\\% CI over test images. "
                     f"Best per column in \\textbf{{bold}}.}}")
        lines.append("\\begin{tabular}{ll" + "c" * ncol + "}")
        lines.append("\\toprule")
        lines.append("Method & Prior & " +
                     " & ".join(PRETTY[c] for c in cols) + " \\\\")
        lines.append("\\midrule")
        for i, tr in enumerate(trows):
            prior = f"{tex(tr['algo'])}-{tex(tr['stage'])}"
            if args.show_hparams and tr["hp"]:
                prior += " {\\scriptsize " + tex(tr["hp"]) + "}"
            label = f"{tex(tr['method'])} & {prior}"
            cells = [fmt(tr.get(c), best=(best.get(c) == i)) for c in cols]
            lines.append(label + " & " + " & ".join(cells) + " \\\\")
        lines.append("\\bottomrule")
        lines.append("\\end{tabular}")
        lines.append("\\end{table}")
        lines.append("")

    os.makedirs(os.path.dirname(args.out_tex) or ".", exist_ok=True)
    with open(args.out_tex, "w") as f:
        f.write("\n".join(lines))
    print(f"[tex] {args.out_tex}  ({len(rows)} runs, "
          f"{len(by_task)} tasks)")

    # console preview
    for task in sorted(by_task):
        print(f"\n=== {task} ===")
        print(f"{'method':9s}{'prior':16s}" +
              ("  " + "hparams".ljust(34) if args.show_hparams else "") +
              "".join(f"{c:>16s}" for c in cols))
        for tr in sorted(by_task[task],
                         key=lambda x: (x["method"], x["algo"], x["stage"],
                                        x["hp"])):
            s = f"{tr['method']:9s}{tr['algo']+'-'+tr['stage']:16s}"
            if args.show_hparams:
                s += "  " + tr["hp"].ljust(34)
            for c in cols:
                cell = tr.get(c)
                s += (f"{'--':>16s}" if not cell or cell[0] is None
                      else f"{cell[0]:>16.3f}")
            print(s)


if __name__ == "__main__":
    main()
