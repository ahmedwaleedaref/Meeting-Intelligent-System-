"""
Task D: every number of the analysis, from one script (preregistration.md).

Inputs:
    data/interim/ami/acts.jsonl                         scripts/make_ami_acts.py
    data/raw/ami_manual/                                the corpus folder (layer inventory)
    data/interim/ami/kaggle/ami_predictions/            ami_predictions.zip from notebooks/kaggle_d_ami_predict.ipynb
Outputs (tasks/D-ami-da-distribution/results/):
    results.md     every table
    results.json   the same numbers, for the report
    fig_*.png / fig_*.pdf

Deterministic : every table draws from a fresh generator seeded with SEED.

    PYTHONPATH=src python tasks/D-ami-da-distribution/run_analysis.py
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np

from smi.analysis.da_lift import (
    LiftCell,
    cohen_kappa,
    counts_tensor,
    holm,
    lift_table,
    permutation_jsd,
)
from smi.data.ami.acts import GROUPS, ITEM_TYPES, analysis_groups, layers_present
from smi.labels import LABELS

ROOT = Path(__file__).resolve().parents[2]
TASK = Path(__file__).resolve().parent
OUT = TASK / "results"
ACTS = ROOT / "data" / "interim" / "ami" / "acts.jsonl"
AMI_ROOT = ROOT / "data" / "raw" / "ami_manual"
PRED_ROOT = ROOT / "data" / "interim" / "ami" / "kaggle" / "ami_predictions"
TAGGERS = {"deberta": "deberta_k3_seed43", "qwen": "qwen_lora_k0_seed42"}
PRIMARY = "deberta"

SEED = 20261206
B = 5000
N_PERM = 5000
ALPHA = 0.05
MIN_SUPPORT = 30
STRONG = 1.5
SIGNALS = [f"linked_{t}" for t in ITEM_TYPES]
CONTROL = "extracted_unlinked"
SECONDARY = "not_extracted"
CLASSES = list(LABELS)
LENGTH_BINS = [(1, 2), (3, 5), (6, 10), (11, 20), (21, 10**9)]


def rng() -> np.random.Generator:
    return np.random.default_rng(SEED)


# ---------------------------------------------------------------------------------------------- data


def load_acts() -> tuple[list[dict], dict]:
    """the analysis scope : SA split , meetings with all three layers , acts with text , in an analysis group."""
    rows = [json.loads(line) for line in ACTS.read_text(encoding="utf-8").splitlines()]
    meetings = sorted({r["meeting"] for r in rows if r["split"] == "analysis"})
    complete = {m for m in meetings if all(layers_present(AMI_ROOT, m).values())}
    scope = [r for r in rows if r["meeting"] in complete and r["text"]]
    scope = [r for r in scope if analysis_groups(r) != ["linked_not_extracted"]]
    for r in scope:
        r["groups"] = analysis_groups(r)
    info = {"acts_sha256": hashlib.sha256(ACTS.read_bytes()).hexdigest(), "meetings": len(complete),
            "series": len({r["series"] for r in scope}), "acts": len(scope)}
    return scope, info


def load_predictions(run: str) -> dict[str, dict]:
    path = PRED_ROOT / run / "predict" / "predictions.jsonl"
    return {r["seg_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def attach(scope: list[dict], tagger: str, predictions: dict[str, dict]) -> None:
    missing = [r["act_id"] for r in scope if r["act_id"] not in predictions]
    if missing:
        raise RuntimeError(f"{tagger}: {len(missing)} acts without a prediction, e.g. {missing[:3]}")
    for r in scope:
        p = predictions[r["act_id"]]
        r[f"{tagger}_label"] = p["label"]
        r[f"{tagger}_top"] = max(p["scores"].values())


# ------------------------------------------------------------------------------------------ helpers


def observations(acts: list[dict], label_of, groups=GROUPS, classes=CLASSES, weight_of=None):
    """(cluster , group , class , weight) arrays + the cluster names ; one row per (act , group)."""
    series = sorted({a["series"] for a in acts})
    s_index = {s: i for i, s in enumerate(series)}
    g_index = {g: i for i, g in enumerate(groups)}
    c_index = {c: i for i, c in enumerate(classes)}
    rows = []
    for a in acts:
        label = label_of(a)
        if label not in c_index:
            continue
        for g in a["groups"]:
            if g in g_index:
                rows.append((s_index[a["series"]], g_index[g], c_index[label],
                             1.0 if weight_of is None else weight_of(a, g)))
    cl, gr, cs, w = (np.array(x) for x in zip(*rows))
    return counts_tensor(cl, gr, cs, w.astype(float), len(series), len(groups), len(classes))


def table(acts, label_of, control=CONTROL, classes=CLASSES, groups=GROUPS, signals=SIGNALS, weight_of=None):
    counts = observations(acts, label_of, groups, classes, weight_of)
    return lift_table(counts, list(groups), list(classes), list(signals), control, B, rng())


def annotate(cells: list[LiftCell], correct: bool = True) -> list[dict]:
    """add Holm p , support and strong-signal flags (preregistration.md)."""
    p_holm = holm([c.p for c in cells]) if correct else [float("nan")] * len(cells)
    out = []
    for c, ph in zip(cells, p_holm):
        d = asdict(c)
        d["p_holm"] = ph
        d["support"] = c.n_group >= MIN_SUPPORT
        excludes_one = c.ci_low > 1 or c.ci_high < 1
        big = c.lift >= STRONG or (c.lift > 0 and c.lift <= 1 / STRONG)
        d["strong"] = bool(correct and d["support"] and big and excludes_one and ph < ALPHA)
        d["significant"] = bool(correct and d["support"] and excludes_one and ph < ALPHA)
        out.append(d)
    return out


def fmt(x: float, digits: int = 2) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def md_table(cells: list[dict], with_p: bool = True) -> str:
    head = "| item | class | n | share | control share | lift | 95 % CI |" + (" p | Holm p | |" if with_p else " |")
    sep = "|" + "---|" * (head.count("|") - 1)
    lines = [head, sep]
    for d in cells:
        mark = "**strong**" if d.get("strong") else ("sig." if d.get("significant") else "")
        if not d["support"]:
            mark = "low support"
        row = (f"| {d['group'].replace('linked_', '')} | `{d['cls']}` | {d['n_group']:.0f} | {d['share_group']:.3f} | "
               f"{d['share_control']:.3f} | {fmt(d['lift'])} | {fmt(d['ci_low'])}–{fmt(d['ci_high'])} |")
        if with_p:
            row += f" {fmt(d['p'], 4)} | {fmt(d['p_holm'], 4)} | {mark} |"
        else:
            row += f" {mark} |" if mark == "low support" else " |"
        lines.append(row)
    return "\n".join(lines)


def group_distribution(acts, label_of) -> list[list]:
    counts = defaultdict(Counter)
    for a in acts:
        for g in a["groups"]:
            counts[g][label_of(a)] += 1
    rows = []
    for g in GROUPS[:-1]:
        total = sum(counts[g].values())
        rows.append([g.replace("linked_", "linked: ").replace("_", " "), total]
                    + [f"{counts[g][c] / total:.3f}" if total else "—" for c in CLASSES])
    return rows


# ------------------------------------------------------------------------------------------ analyses


def permutation_tests(acts, label_of) -> list[dict]:
    out = []
    for t in SIGNALS:
        pop = [a for a in acts if a["extracted"] and (t in a["groups"] or CONTROL in a["groups"])]
        meeting = np.array([a["meeting"] for a in pop])
        flag = np.array([t in a["groups"] for a in pop])
        cls = np.array([CLASSES.index(label_of(a)) for a in pop])
        jsd, p = permutation_jsd(meeting, flag, cls, len(CLASSES), N_PERM, rng())
        out.append({"item": t, "n_linked": int(flag.sum()), "n_control": int((~flag).sum()), "jsd": jsd, "p": p})
    return out


def neighbourhood(acts, label_of, distance: int) -> list[dict]:
    """class distribution of the acts within `distance` of each anchor (time order , same meeting , any speaker)."""
    by_meeting = defaultdict(list)
    for a in acts:
        by_meeting[a["meeting"]].append(a)
    pseudo = []
    for meeting_acts in by_meeting.values():
        meeting_acts.sort(key=lambda a: a["position"])
        for i, a in enumerate(meeting_acts):
            anchor_groups = [g for g in a["groups"] if g in SIGNALS or g == CONTROL]
            if not anchor_groups:
                continue
            for j in range(max(0, i - distance), min(len(meeting_acts), i + distance + 1)):
                if j != i:
                    pseudo.append({"series": a["series"], "groups": anchor_groups, "_label": label_of(meeting_acts[j])})
    return annotate(table(pseudo, lambda r: r["_label"]), correct=False)


def length_controlled(acts, label_of) -> list[dict]:
    """per item type , control acts reweighted to that item type's word-count-bin distribution."""
    def bin_of(a):
        return next(i for i, (lo, hi) in enumerate(LENGTH_BINS) if lo <= a["n_words"] <= hi)

    out = []
    for t in SIGNALS:
        sig = Counter(bin_of(a) for a in acts if t in a["groups"])
        ctl = Counter(bin_of(a) for a in acts if CONTROL in a["groups"])
        n_sig, n_ctl = sum(sig.values()), sum(ctl.values())
        ratio = {b: (sig[b] / n_sig) / (ctl[b] / n_ctl) if ctl[b] else 0.0 for b in range(len(LENGTH_BINS))}
        cells = table(acts, label_of, signals=[t],
                      weight_of=lambda a, g: ratio[bin_of(a)] if g == CONTROL else 1.0)
        out += annotate(cells, correct=False)
    return out


def pm_recaps(acts, label_of) -> dict:
    scenario = [a for a in acts if a["role"] is not None]
    role = lambda a: "PM" if a["role"] == "PM" else "other"
    share = annotate(table(scenario, role, classes=["PM", "other"], signals=["linked_decisions"]), correct=False)
    dec = [dict(a, groups=["pm" if a["role"] == "PM" else "non_pm"]) for a in scenario if "linked_decisions" in a["groups"]]
    dist = annotate(table(dec, label_of, control="non_pm", groups=["pm", "non_pm"], signals=["pm"]), correct=False)
    return {"pm_share": share, "pm_vs_others_in_decisions": dist}


def agreement(acts) -> dict:
    a = [r["deberta_label"] for r in acts]
    b = [r["qwen_label"] for r in acts]
    confusion = {x: {y: 0 for y in CLASSES} for x in CLASSES}
    for x, y in zip(a, b):
        confusion[x][y] += 1
    return {"kappa": cohen_kappa(a, b, CLASSES), "raw": sum(x == y for x, y in zip(a, b)) / len(a),
            "confusion": confusion}


def run_tagger(acts, tagger: str) -> dict:
    label = lambda a: a[f"{tagger}_label"]
    res = {
        "distribution": group_distribution(acts, label),
        "main": annotate(table(acts, label)),
        "secondary": annotate(table(acts, label, control=SECONDARY), correct=False),
        "permutation": permutation_tests(acts, label),
    }
    if tagger == PRIMARY:
        no_bk = [a for a in acts if label(a) != "bk"]
        res["variant_no_bk"] = annotate(table(no_bk, label, classes=[c for c in CLASSES if c != "bk"]), correct=False)
        res["variant_neighbour_1"] = neighbourhood(acts, label, 1)
        res["variant_neighbour_2"] = neighbourhood(acts, label, 2)
        res["variant_length"] = length_controlled(acts, label)
        res["variant_pm"] = pm_recaps(acts, label)
        confident = [a for a in acts if a[f"{tagger}_top"] >= 0.5]
        res["variant_confident"] = annotate(table(confident, label), correct=False)
        res["confident_share"] = len(confident) / len(acts)
    return res


# ------------------------------------------------------------------------------------------ figures


def heatmap(results: dict, name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cells = {(d["group"], d["cls"]): d for d in results["main"]}
    data = np.array([[np.log2(cells[(g, c)]["lift"]) if cells[(g, c)]["lift"] > 0 else np.nan for c in CLASSES]
                     for g in SIGNALS])
    # depleted = grey-green , enriched = warm orange ; no blues
    cmap = LinearSegmentedColormap.from_list("lift", ["#2F6B5E", "#F4F1EA", "#C4501F"])
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    lim = max(1.0, np.nanmax(np.abs(data)))
    ax.imshow(data, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    for i, g in enumerate(SIGNALS):
        for j, c in enumerate(CLASSES):
            d = cells[(g, c)]
            text = "—" if d["n_group"] == 0 else f"{d['lift']:.2f}" + ("*" if d["strong"] else "")
            colour = "white" if abs(data[i, j]) > lim * 0.6 else "black"
            ax.text(j, i - 0.12, text, ha="center", va="center", fontsize=9, color=colour,
                    fontweight="bold" if d["significant"] else "normal")
            ax.text(j, i + 0.24, f"n={d['n_group']:.0f}", ha="center", va="center", fontsize=6.5, color=colour)
            if not d["support"]:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fill=False, hatch="///", lw=0, color="#999999"))
    ax.set_xticks(range(len(CLASSES)), [f"{c}" for c in CLASSES], family="monospace")
    ax.set_yticks(range(len(SIGNALS)), [g.replace("linked_", "") for g in SIGNALS])
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Lift against extracted, unlinked acts (bold = Holm-significant, * = strong, hatched = n < 30)",
                 fontsize=8.5, loc="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_heatmap_{name}.{ext}", dpi=300)
    plt.close(fig)


def shares_figure(results: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [r[0] for r in results["distribution"]]
    shares = np.array([[float(x) for x in r[2:]] for r in results["distribution"]])
    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    tones = ["#C4501F", "#E3935F", "#2F6B5E", "#7FA89C", "#6E5A8A", "#B9A84E"]
    left = np.zeros(len(labels))
    # `other` (about 80 % of every group) is left out , so the classes that differ are visible
    for k, c in enumerate(CLASSES[:-1]):
        ax.barh(range(len(labels)), shares[:, k], left=left, color=tones[k], label=c, height=0.62,
                edgecolor="white", linewidth=0.6)
        left += shares[:, k]
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.25)
    ax.set_xlabel("share of acts (the rest of each bar, about 80 %, is other)")
    ax.legend(ncol=6, fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              prop={"family": "monospace", "size": 7.5})
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_shares.{ext}", dpi=300)
    plt.close(fig)


# ------------------------------------------------------------------------------------------ main


def main() -> None:
    OUT.mkdir(exist_ok=True)
    acts, info = load_acts()
    for tagger, run in TAGGERS.items():
        attach(acts, tagger, load_predictions(run))
    runs = {t: {k: json.load(open(PRED_ROOT / r / f, encoding="utf-8")) for k, f in
                (("metrics", "metrics.json"), ("summary", "predict/summary.json"))} for t, r in TAGGERS.items()}

    results = {"info": info, "seed": SEED, "resamples": B, "permutations": N_PERM,
               "runs": {t: {"val_macro_f1_6": runs[t]["metrics"]["primary"]["macro_f1_6"],
                            "ami_label_counts": runs[t]["summary"]["label_counts"],
                            "share_top_below_0.5": runs[t]["summary"]["share_top_score_below_0.5"]}
                        for t in TAGGERS}}
    for tagger in TAGGERS:
        print(f"[{tagger}] analysing {len(acts)} acts", flush=True)
        results[tagger] = run_tagger(acts, tagger)
    results["agreement"] = agreement(acts)
    print("[figures]", flush=True)
    heatmap(results[PRIMARY], PRIMARY)
    heatmap(results["qwen"], "qwen")
    shares_figure(results[PRIMARY])

    (OUT / "results.json").write_text(json.dumps(results, indent=1, default=float) + "\n", encoding="utf-8")
    write_markdown(results)
    print(f"wrote {OUT}")


def write_markdown(r: dict) -> None:
    p = r[PRIMARY]
    lines = [
        "# Task D results", "",
        f"Generated by `run_analysis.py` (seed {SEED}, {B} bootstrap resamples over teams, {N_PERM} permutations). "
        f"Scope: {r['info']['acts']} acts with text, {r['info']['meetings']} meetings, {r['info']['series']} teams "
        f"(AMI SA split, scenario only). acts.jsonl sha256 `{r['info']['acts_sha256'][:16]}`.", "",
        "## Taggers", "",
        "| tagger | ICSI val macro-F1 (6) | AMI acts with top score < 0.5 |", "|---|---|---|",
    ]
    for t in TAGGERS:
        lines.append(f"| {t} | {r['runs'][t]['val_macro_f1_6']:.4f} | {r['runs'][t]['share_top_below_0.5']:.3f} |")
    a = r["agreement"]
    lines += ["", f"Agreement on the analysed AMI acts: {a['raw']:.3f} raw, Cohen's κ = {a['kappa']:.3f}.", ""]

    lines += ["## Class distribution per group (DeBERTa)", "",
              "| group | n | " + " | ".join(f"`{c}`" for c in CLASSES) + " |",
              "|" + "---|" * (len(CLASSES) + 2)]
    lines += ["| " + " | ".join(str(x) for x in row) + " |" for row in p["distribution"]]

    lines += ["", "## Primary: lift against extracted, unlinked (DeBERTa, Holm over 21)", "", md_table(p["main"])]
    lines += ["", "## Whole-distribution permutation test (DeBERTa)", "",
              "| item | n linked | n control | JSD | p |", "|---|---|---|---|---|"]
    lines += [f"| {x['item'].replace('linked_', '')} | {x['n_linked']} | {x['n_control']} | {x['jsd']:.4f} | {x['p']:.4f} |"
              for x in p["permutation"]]
    lines += ["", "## Secondary: lift against not extracted (DeBERTa, uncorrected)", "", md_table(p["secondary"], False)]
    lines += ["", "## Robustness: Qwen labels (Holm over 21)", "", md_table(r["qwen"]["main"])]
    lines += ["", "| item | JSD | p |", "|---|---|---|"]
    lines += [f"| {x['item'].replace('linked_', '')} | {x['jsd']:.4f} | {x['p']:.4f} |" for x in r["qwen"]["permutation"]]
    for key, title in (("variant_no_bk", "Variant: without `bk`"),
                       ("variant_neighbour_1", "Variant: neighbours at distance 1 (class of the acts next to the anchor)"),
                       ("variant_neighbour_2", "Variant: neighbours at distance 1–2"),
                       ("variant_length", "Variant: length-controlled control group"),
                       ("variant_confident", f"Variant: only acts with top score ≥ 0.5 ({p['confident_share']:.3f} of acts)")):
        lines += ["", f"## {title} (DeBERTa, uncorrected)", "", md_table(p[key], False)]
    pm = p["variant_pm"]
    lines += ["", "## Variant: project-manager recaps (H3)", "", "Share of PM-spoken acts, decision-linked vs control:", "",
              md_table([d for d in pm["pm_share"] if d["cls"] == "PM"], False), "",
              "Class distribution of PM-spoken vs other decision-linked acts:", "",
              md_table(pm["pm_vs_others_in_decisions"], False)]
    lines += ["", "## DeBERTa × Qwen confusion (rows DeBERTa)", "",
              "| | " + " | ".join(f"`{c}`" for c in CLASSES) + " |", "|" + "---|" * (len(CLASSES) + 1)]
    lines += [f"| `{x}` | " + " | ".join(str(a["confusion"][x][y]) for y in CLASSES) + " |" for x in CLASSES]
    (OUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
