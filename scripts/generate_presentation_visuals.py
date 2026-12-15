"""Generate honest, ledger-backed presentation images for the heart project."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentation_visuals"
PROJECT_RUN_KEY = (
    "TUNED:heart:21a705d23381b0dfd6a6416da701b490744f1fc3b47e9ff3db3968c420ffa10c:"
    "1c46c56cc4ce89aae5e23c9c975fbb5c9945bed90f6060e3bf9d5b46472117fb:search_v1"
)
PAPER_DOI = "https://doi.org/10.1109/ACCESS.2023.3325681"

NAVY = "#12263A"
BLUE = "#247BA0"
TEAL = "#2A9D8F"
GOLD = "#E9A23B"
RED = "#C94C4C"
PALE = "#F3F6F8"
TEXT = "#243746"


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def selected_result():
    rows = [r for r in read_rows(ROOT / "results" / "tuning_results.csv")
            if r["run_key"] == PROJECT_RUN_KEY]
    if len(rows) != 1 or rows[0]["status"] != "ok":
        raise ValueError("Expected once-only selected heart result is missing or ambiguous")
    return rows[0]


def sampler_results():
    rows = [r for r in read_rows(ROOT / "results" / "heart_author_sampler_cv.csv") if r["status"] == "ok"]
    names = {
        "no_sampling": "No sampling",
        "prowras_project_reimplementation": "ProWRAS reimplementation",
        "prowras_author_source_llv": "ProWRAS author-source adapter",
        "loras_author_source": "LoRAS author-source adapter",
    }
    output = []
    for name, label in names.items():
        selected = [r for r in rows if r["candidate"] == name]
        if len(selected) != 3:
            raise ValueError(f"Expected all grouped CV folds for {name}")
        output.append({
            "label": label,
            "accuracies": [float(r["accuracy"]) * 100 for r in selected],
            "aucs": [float(r["roc_auc"]) for r in selected],
        })
    return output


def save(fig, basename):
    fig.savefig(OUT / f"{basename}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / f"{basename}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def project_overview(result):
    fig, ax = plt.subplots(figsize=(16, 9))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 9)
    ax.axis("off")
    fig.suptitle("Heart Disease Prediction Project", x=.07, y=.96, ha="left",
                 fontsize=27, fontweight="bold", color=NAVY)
    ax.text(.7, 8.05, "PaRSEL-style stacked classification on cardiovascular risk data",
            fontsize=15, color=TEXT)

    cards = [
        (0.7, 5.25, 3.35, 1.8, "1  DATA", "70,000 current records\n11 predictors + binary target\nKaggle cardio dataset", BLUE),
        (4.55, 5.25, 3.35, 1.8, "2  SPLIT", "Development data for fitting\nHeld-out partition reserved\nModel selected with training CV", TEAL),
        (8.4, 5.25, 3.35, 1.8, "3  TRAIN", "Train-only preprocessing\nRFE and sampler inside CV\nPAC + Ridge + SGD + XGBoost", GOLD),
        (12.25, 5.25, 3.05, 1.8, "4  EVALUATE", "LogitBoost meta-learner\nHeld-out set scored once\nNo threshold tuning on test", RED),
    ]
    for x, y, w, h, title, body, color in cards:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=.12",
                             linewidth=1.5, edgecolor=color, facecolor=PALE)
        ax.add_patch(box)
        ax.text(x + .18, y + h - .38, title, fontsize=13, fontweight="bold", color=color)
        ax.text(x + .18, y + h - .75, body, fontsize=10.5, va="top", linespacing=1.45, color=TEXT)
    for x0, x1 in [(4.08, 4.5), (7.94, 8.35), (11.79, 12.2)]:
        ax.annotate("", xy=(x1, 6.15), xytext=(x0, 6.15),
                    arrowprops={"arrowstyle": "-|>", "lw": 2, "color": NAVY})

    result_box = FancyBboxPatch((.7, 1.55), 14.6, 2.5, boxstyle="round,pad=.05,rounding_size=.16",
                                linewidth=0, facecolor=NAVY)
    ax.add_patch(result_box)
    ax.text(1.05, 3.55, "PROJECT MEASURED RESULT", fontsize=12, color="#B8D9E8", fontweight="bold")
    ax.text(1.05, 2.65, f"{float(result['accuracy']) * 100:.2f}%", fontsize=34,
            color="white", fontweight="bold")
    ax.text(4.35, 2.9, f"Accuracy  •  AUC {float(result['roc_auc']):.3f}",
            fontsize=16, color="white")
    ax.text(4.35, 2.38, f"One-time held-out evaluation  •  {int(result['test_rows']):,} rows",
            fontsize=12, color="#D7E5EC")
    ax.text(1.05, 1.82, "Selected model: PaRSEL + RFE; ProWRAS is a project reimplementation",
            fontsize=11, color="#D7E5EC")
    ax.text(.72, .7, "Research project, not a clinical diagnostic tool", fontsize=10, color="#647786")
    save(fig, "project_overview")


def accuracy_and_precision(result):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7), gridspec_kw={"wspace": .35})
    fig.suptitle("Measured Project Results and Paper-Reported Figures", fontsize=21,
                 fontweight="bold", color=NAVY, y=.97)

    project_accuracy = float(result["accuracy"]) * 100
    paper_accuracy = 97.0
    ax1.bar([0, 1], [project_accuracy, paper_accuracy], color=[BLUE, GOLD], width=.58)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_xticks([0, 1], ["This project\nmeasured", "Base paper\nreported"])
    ax1.set_title("Accuracy", fontsize=16, fontweight="bold", color=NAVY)
    ax1.grid(axis="y", alpha=.2)
    for x, y in enumerate([project_accuracy, paper_accuracy]):
        ax1.text(x, y + 2, f"{y:.2f}%" if x == 0 else f"{y:.0f}%", ha="center",
                 fontsize=15, fontweight="bold", color=TEXT)
    ax1.text(.5, -0.22, "Different experiment and data; not a direct head-to-head",
             transform=ax1.transAxes, ha="center", fontsize=9.5, color=TEXT)

    project_precision = float(result["precision"]) * 100
    paper_precision = 96.0
    ax2.bar([0, 1], [project_precision, paper_precision], color=[BLUE, GOLD], width=.58)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel("Precision (%)")
    ax2.set_xticks([0, 1], ["This project\nmeasured", "Base paper\nreported"])
    ax2.set_title("Precision (a different metric)", fontsize=16, fontweight="bold", color=NAVY)
    ax2.grid(axis="y", alpha=.2)
    for x, y in enumerate([project_precision, paper_precision]):
        ax2.text(x, y + 2, f"{y:.2f}%" if x == 0 else f"{y:.0f}%", ha="center",
                 fontsize=15, fontweight="bold", color=TEXT)
    ax2.text(.5, -0.22, "The paper's 96% figure is precision, not accuracy",
             transform=ax2.transAxes, ha="center", fontsize=9.5, color=RED, fontweight="bold")

    fig.text(.5, .06,
             "Paper source: Noor et al., IEEE Access (2023). Its separate Table 12 reports 98% accuracy on a 50,000-row dataset; that snapshot is unidentified here.",
             ha="center", fontsize=10, color=TEXT, wrap=True)
    fig.subplots_adjust(top=.84, bottom=.22)
    save(fig, "accuracy_precision_comparison")


def sampler_comparison(results):
    labels = ["No sampler", "ProWRAS\nreimplementation", "ProWRAS\nauthor source", "LoRAS\nauthor source"]
    accuracy = [sum(r["accuracies"]) / len(r["accuracies"]) for r in results]
    auc = [sum(r["aucs"]) / len(r["aucs"]) for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(15, 7), gridspec_kw={"wspace": .4})
    fig.suptitle("Sampler Comparison on the Current Training Split", fontsize=20,
                 fontweight="bold", color=NAVY, y=.97)
    palette = ["#738494", BLUE, TEAL, GOLD]
    for ax, values, title, ylabel, ymax, fmt in [
        (axes[0], accuracy, "Grouped 3-fold CV accuracy", "Accuracy (%)", 100, "{:.2f}%"),
        (axes[1], auc, "Grouped 3-fold CV ROC AUC", "ROC AUC", 1.0, "{:.4f}"),
    ]:
        bars = ax.bar(range(len(values)), values, color=palette, width=.66)
        ax.set_ylim(0, ymax)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=14, fontweight="bold", color=NAVY)
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.grid(axis="y", alpha=.2)
        for bar, value in zip(bars, values, strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, value + ymax * .018,
                    fmt.format(value), ha="center", va="bottom", fontsize=9, color=TEXT)
    fig.text(.5, .10,
             "Fixed PaRSEL + LDA candidates; current training split only. No original test set was scored. Author-source adapters are not verified PaRSEL code.",
             ha="center", fontsize=10, color=TEXT)
    fig.subplots_adjust(top=.84, bottom=.24)
    save(fig, "sampler_cv_comparison")


def write_readme(result, sampler_rows):
    cv_means = {r["label"]: sum(r["accuracies"]) / 3 for r in sampler_rows}
    lines = [
        "# Presentation visuals",
        "",
        "This folder contains presentation-ready images generated from the project ledgers.",
        "",
        "- `project_overview.png` / `.svg`: dataset, training flow, and the selected model's once-only held-out result.",
        "- `accuracy_precision_comparison.png` / `.svg`: project-measured accuracy and precision beside paper-reported metrics. The paper's 96% is labeled as precision, not accuracy.",
        "- `sampler_cv_comparison.png` / `.svg`: grouped training-CV means for the frozen sampler comparison. It is not a held-out result.",
        "",
        "## Provenance",
        "",
        f"- Project held-out run key: `{result['run_key']}`.",
        f"- Project accuracy: {float(result['accuracy']) * 100:.4f}%; precision: {float(result['precision']) * 100:.4f}%; AUC: {float(result['roc_auc']):.6f}; held-out rows: {result['test_rows']}.",
        "- Paper claims are attributed to Noor et al., IEEE Access (2023), DOI: " + PAPER_DOI,
        "- In its main experiment, the paper reports 97% accuracy and 96% precision. Its separate Table 12 reports 98% accuracy on a 50,000-row dataset whose exact snapshot is not identified in this project.",
        "- The current `cardio_train.csv` is a different 70,000-row dataset. Do not present paper-reported metrics as this project's measurements.",
        "- The sampler chart uses `results/heart_author_sampler_cv.csv`: " + "; ".join(f"{name}: {value:.4f}%" for name, value in cv_means.items()) + ".",
        "- ProWRAS/LoRAS reference-source adapters include project compatibility changes and are not verified PaRSEL code.",
        "",
        "Regenerate with `PYTHONPATH=. python -m scripts.generate_presentation_visuals`.",
    ]
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    result = selected_result()
    sampler = sampler_results()
    project_overview(result)
    accuracy_and_precision(result)
    sampler_comparison(sampler)
    write_readme(result, sampler)
    print(f"Generated presentation visuals in {OUT}")


if __name__ == "__main__":
    main()
