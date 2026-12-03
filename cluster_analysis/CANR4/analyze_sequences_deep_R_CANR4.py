#!/usr/bin/env python3
"""Cluster analysis of Rca3_R3 centromeric repeats from out_hor.rawTOP5b_rc.fa.

Same analysis as analyze_sequences_deep_R.py, except that mutations are measured
against the fixed reference consensus in CANR4.fa instead of a consensus built
from the input sequences.

CANR4 (156 bp) is shorter than the repeat period of the data (~159 bp), so a
gap-free comparison would drift out of register in dimers/trimers. Each sequence
is therefore aligned (affine gaps) to tandem copies of CANR4: any start phase,
the alignment may run through as many repeat units as needed. Substitutions and
indels are counted from the alignment and
``mutations`` = substitutions + insertion events + deletion events.

Alignment uses Bio.Align.PairwiseAligner: global alignment of the whole sequence
against a linear tandem of CANR4 copies, with free end gaps in the consensus.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from Bio.Align import PairwiseAligner
from matplotlib.patches import Patch
from scipy.stats import chi2_contingency, kruskal, mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

FASTA_PATH = Path(__file__).resolve().parent.parent / "out_hor.rawTOP5b_rc.fa"
CONSENSUS_PATH = Path(__file__).resolve().with_name("CANR4.fa")
OUTPUT_DIR = Path(__file__).resolve().parent
OUTPUT_SUFFIX = "_CANR4"

REPEAT_ORDER = ["R1", "R2", "R3", "R4", "R5"]
ACTIVE_REPEATS = ("R1", "R2", "R3")
INACTIVE_REPEATS = ("R4", "R5")
ACTIVITY_ORDER = ["active", "inactive"]
ACTIVITY_COLORS = {"active": "#2ca02c", "inactive": "#d62728"}

MIN_SEQUENCE_LENGTH = 50
PERIOD_RANGE = (140, 180)
MISMATCH_COST = 1
GAP_OPEN_COST = 2  # a gap of length L costs GAP_OPEN_COST + L * GAP_EXTEND_COST
GAP_EXTEND_COST = 1
N_CLUSTERS = 2
RANDOM_STATE = 42

BASE_CODE = np.full(256, -1, dtype=np.int16)
for _code, _base in enumerate(b"ACGT"):
    BASE_CODE[_base] = _code


def encode(sequence: str) -> np.ndarray:
    return BASE_CODE[np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)]


def read_fasta(path: Path) -> tuple[pd.DataFrame, int, int]:
    records: list[tuple[str, str]] = []
    header: str | None = None
    chunks: list[str] = []

    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line.upper())
        if header is not None:
            records.append((header, "".join(chunks)))

    rows = []
    skipped = 0
    for header, sequence in records:
        if len(sequence) < MIN_SEQUENCE_LENGTH or set(sequence) - set("ACGT"):
            skipped += 1
            continue
        repeat_match = re.match(r"(R[1-5])", header)
        if not repeat_match:
            skipped += 1
            continue
        coordinate_match = re.search(r"::(\d+)-(\d+)::([+-])", header)
        locus_match = re.search(r"L(\d+)", header)
        rows.append(
            {
                "header": header,
                "repeat": repeat_match.group(1),
                "locus": f"L{locus_match.group(1)}" if locus_match else "NA",
                "start": int(coordinate_match.group(1)) if coordinate_match else pd.NA,
                "end": int(coordinate_match.group(2)) if coordinate_match else pd.NA,
                "strand": coordinate_match.group(3) if coordinate_match else "NA",
                "length": len(sequence),
                "sequence": sequence,
            }
        )

    return pd.DataFrame(rows), skipped, len(records)


def detect_period(sequences: list[str], low: int, high: int, max_sequences: int = 800) -> tuple[int, dict[int, float]]:
    candidates = [sequence for sequence in sequences if len(sequence) >= 2 * high]
    if not candidates:
        candidates = [sequence for sequence in sequences if len(sequence) >= 2 * (high - 20)]
    rng = np.random.default_rng(RANDOM_STATE)
    if len(candidates) > max_sequences:
        indices = rng.choice(len(candidates), size=max_sequences, replace=False)
        candidates = [candidates[index] for index in indices]

    scores = {}
    for period in range(low, high + 1):
        fractions = []
        for sequence in candidates:
            left = sequence[:-period]
            right = sequence[period:]
            fractions.append(sum(a != b for a, b in zip(left, right)) / len(left))
        scores[period] = float(np.mean(fractions))

    return min(scores, key=scores.get), scores


def read_consensus(path: Path) -> tuple[str, str]:
    name = None
    chunks: list[str] = []
    with path.open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    break  # only the first record is used
                name = line[1:].strip()
            else:
                chunks.append(line.upper())
    sequence = "".join(chunks)
    if not sequence or set(sequence) - set("ACGT"):
        raise ValueError(f"Consensus in {path} is empty or contains non-ACGT characters")
    return name or path.stem, sequence


def _counts_from_alignment(alignment, target: np.ndarray, query: np.ndarray, period: int) -> dict[str, int]:
    """Count substitutions and indels from a Biopython alignment's aligned blocks.

    Gaps before the first / after the last aligned block on the target (consensus)
    side are the free, unaligned flanks of the tandem and are not counted.
    """
    target_blocks, query_blocks = alignment.aligned
    n = query.size
    subs = ins_events = ins_bp = del_events = del_bp = 0
    if len(query_blocks) == 0:
        return {
            "substitutions": 0, "insertion_events": 1, "insertion_bp": n,
            "deletion_events": 0, "deletion_bp": 0, "phase": 0,
        }

    def add_insertion(length: int) -> None:
        nonlocal ins_events, ins_bp
        if length > 0:
            ins_events += 1
            ins_bp += length

    add_insertion(int(query_blocks[0][0]))
    previous_t = previous_q = None
    for (t0, t1), (q0, q1) in zip(target_blocks, query_blocks):
        if previous_t is not None:
            add_insertion(int(q0 - previous_q))
            if t0 > previous_t:
                del_events += 1
                del_bp += int(t0 - previous_t)
        subs += int(np.count_nonzero(target[t0:t1] != query[q0:q1]))
        previous_t, previous_q = t1, q1
    add_insertion(int(n - previous_q))

    return {
        "substitutions": subs,
        "insertion_events": ins_events,
        "insertion_bp": ins_bp,
        "deletion_events": del_events,
        "deletion_bp": del_bp,
        "phase": int(target_blocks[0][0]) % period,
    }


def make_biopython_aligner() -> PairwiseAligner:
    """PairwiseAligner with affine gap costs (scores = -costs).

    Biopython's open score includes the first gap position, so a gap of length L
    scores open + (L - 1) * extend = -(GAP_OPEN_COST + L * GAP_EXTEND_COST).
    Deletions at the ends (consensus bases outside the sequence) are free, which
    lets the sequence start at any phase of the tandem consensus.
    """
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 0
    aligner.mismatch_score = -MISMATCH_COST
    aligner.open_gap_score = -(GAP_OPEN_COST + GAP_EXTEND_COST)
    aligner.extend_gap_score = -GAP_EXTEND_COST
    aligner.end_deletion_score = 0
    return aligner


def align_biopython(sequences: list[str], consensus_string: str) -> list[dict[str, int]]:
    aligner = make_biopython_aligner()
    period = len(consensus_string)
    results = []
    for sequence in sequences:
        # one spare copy on each side plus one for deletions; ample for realistic indel loads
        copies = math.ceil(len(sequence) / period) + 3
        tandem = consensus_string * copies
        alignment = aligner.align(tandem, sequence)[0]
        counts = _counts_from_alignment(alignment, encode(tandem), encode(sequence), period)
        cost = (
            MISMATCH_COST * counts["substitutions"]
            + GAP_OPEN_COST * (counts["insertion_events"] + counts["deletion_events"])
            + GAP_EXTEND_COST * (counts["insertion_bp"] + counts["deletion_bp"])
        )
        if cost != -alignment.score:
            raise RuntimeError(f"Counted cost {cost} != Biopython score {-alignment.score} for a sequence")
        counts["alignment_cost"] = cost
        results.append(counts)
    return results


def annotate_mutations(df: pd.DataFrame, alignment_results: list[dict[str, int]], period: int) -> pd.DataFrame:
    alignments = pd.DataFrame(alignment_results, index=df.index)
    annotated = pd.concat([df, alignments], axis=1)
    annotated["indel_events"] = annotated["insertion_events"] + annotated["deletion_events"]
    annotated["mutations"] = annotated["substitutions"] + annotated["indel_events"]
    annotated["mutation_rate"] = annotated["mutations"] / annotated["length"]
    annotated["mutations_per_monomer"] = annotated["mutations"] / (annotated["length"] / period)
    annotated["activity"] = np.where(annotated["repeat"].isin(ACTIVE_REPEATS), "active", "inactive")
    return annotated


def fit_kmeans(df: pd.DataFrame, features: list[str], n_clusters: int = N_CLUSTERS) -> tuple[np.ndarray, np.ndarray, KMeans]:
    values = df[features].to_numpy(dtype=float)
    scaled = StandardScaler().fit_transform(values)
    model = KMeans(n_clusters=n_clusters, n_init=25, random_state=RANDOM_STATE).fit(scaled)
    labels = model.labels_
    order = (
        df.assign(cluster=labels)
        .groupby("cluster")["length"]
        .mean()
        .sort_values()
        .index.tolist()
    )
    remap = {old: new for new, old in enumerate(order)}
    ordered = np.array([remap[label] for label in labels])
    return ordered, scaled, model


def balanced_accuracy(y_true: np.ndarray, cluster_labels: np.ndarray) -> float:
    best = 0.0
    for active_cluster in np.unique(cluster_labels):
        predicted_active = cluster_labels == active_cluster
        sensitivity = predicted_active[y_true == 1].mean()
        specificity = (~predicted_active)[y_true == 0].mean()
        best = max(best, (sensitivity + specificity) / 2)
    return float(best)


def cluster_summary(df: pd.DataFrame, labels: np.ndarray) -> dict[str, float]:
    activity = np.where(df["activity"].to_numpy() == "active", 1, 0)
    table = pd.crosstab(df["activity"], labels).reindex(ACTIVITY_ORDER)
    ari = adjusted_rand_score(activity, labels)
    accuracy = balanced_accuracy(activity, labels)
    if len(np.unique(labels)) > 1:
        silhouette = silhouette_score(
            StandardScaler().fit_transform(df[["length", "mutations", "mutation_rate"]].to_numpy(dtype=float)),
            labels,
            sample_size=min(3000, len(df)),
            random_state=RANDOM_STATE,
        )
    else:
        silhouette = float("nan")
    try:
        chi2, p_value, _, _ = chi2_contingency(table.to_numpy())
    except ValueError:
        chi2, p_value = float("nan"), float("nan")
    return {
        "ari": float(ari),
        "balanced_accuracy": accuracy,
        "silhouette": float(silhouette),
        "chi2": float(chi2),
        "p_value": float(p_value),
        "table": table,
    }


def make_main_figure(df: pd.DataFrame, verdict: str, suffix: str) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, axes = plt.subplots(2, 3, figsize=(19, 11))

    cluster_colors = {0: "#1f77b4", 1: "#ff7f0e"}
    point_colors = df["cluster"].map(cluster_colors)
    activity_colors = df["activity"].map(ACTIVITY_COLORS)
    mutation_cap = df["mutations"].quantile(0.995) * 1.05

    ax = axes[0, 0]
    ax.scatter(df["length"], df["mutations"], c=point_colors, s=14, alpha=0.55, linewidths=0)
    ax.set_ylim(0, mutation_cap)
    ax.set_xlabel("Sequence length (bp)")
    ax.set_ylabel("Mutations vs CANR4")
    ax.set_title("K-means clusters: length + mutations")
    ax.legend(
        handles=[Patch(color=color, label=f"Cluster {label}") for label, color in cluster_colors.items()],
        loc="upper left",
    )

    ax = axes[0, 1]
    ax.scatter(df["length"], df["mutations"], c=activity_colors, s=14, alpha=0.55, linewidths=0)
    ax.set_ylim(0, mutation_cap)
    ax.set_xlabel("Sequence length (bp)")
    ax.set_ylabel("Mutations vs CANR4")
    ax.set_title("Same data coloured by activity")
    ax.legend(
        handles=[Patch(color=ACTIVITY_COLORS[label], label=label) for label in ACTIVITY_ORDER],
        loc="upper left",
    )

    ax = axes[0, 2]
    sns.boxplot(
        data=df,
        x="repeat",
        y="length",
        hue="activity",
        order=REPEAT_ORDER,
        hue_order=ACTIVITY_ORDER,
        palette=ACTIVITY_COLORS,
        dodge=False,
        ax=ax,
        fliersize=2,
    )
    ax.set_xlabel("Repeat class")
    ax.set_ylabel("Sequence length (bp)")
    ax.set_title("Length by repeat class")
    ax.legend_.remove()

    ax = axes[1, 0]
    rate_cap = df["mutation_rate"].quantile(0.995) * 1.05
    sns.boxplot(
        data=df,
        x="repeat",
        y="mutation_rate",
        hue="activity",
        order=REPEAT_ORDER,
        hue_order=ACTIVITY_ORDER,
        palette=ACTIVITY_COLORS,
        dodge=False,
        ax=ax,
        fliersize=2,
    )
    ax.set_ylim(0, rate_cap)
    ax.set_xlabel("Repeat class")
    ax.set_ylabel("Mutations per bp")
    ax.set_title("Mutation rate by repeat class")
    ax.legend(
        handles=[Patch(color=ACTIVITY_COLORS[label], label=label) for label in ACTIVITY_ORDER],
        loc="upper left",
    )

    ax = axes[1, 1]
    composition = pd.crosstab(df["repeat"], df["cluster"]).reindex(REPEAT_ORDER)
    sns.heatmap(composition, annot=True, fmt="d", cmap="Blues", ax=ax, cbar_kws={"label": "sequences"})
    ax.set_xlabel("K-means cluster")
    ax.set_ylabel("Repeat class")
    ax.set_title("Cluster composition")

    ax = axes[1, 2]
    activity_composition = pd.crosstab(df["cluster"], df["activity"], normalize="index").reindex(
        columns=ACTIVITY_ORDER
    )
    activity_composition.plot(
        kind="bar",
        stacked=True,
        color=[ACTIVITY_COLORS[label] for label in ACTIVITY_ORDER],
        ax=ax,
        rot=0,
        legend=False,
    )
    for position, (_, row) in enumerate(activity_composition.iterrows()):
        ax.text(
            position,
            row["active"] / 2,
            f"{row['active']:.1%}",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
        ax.text(
            position,
            row["active"] + row["inactive"] / 2,
            f"{row['inactive']:.1%}",
            ha="center",
            va="center",
            color="white",
            fontweight="bold",
        )
    ax.set_xlabel("K-means cluster")
    ax.set_ylabel("Fraction of sequences")
    ax.set_ylim(0, 1)
    ax.set_title("Activity composition per cluster")

    fig.suptitle(f"Rca3_R3 centromeric repeat clustering vs CANR4 — hypothesis {verdict}", fontsize=22)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUTPUT_DIR / f"cluster_analysis_R{suffix}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_distribution_figure(df: pd.DataFrame, suffix: str) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, axes = plt.subplots(1, 3, figsize=(19, 6))
    rate_cap = df["mutation_rate"].quantile(0.995) * 1.05
    monomer_cap = df["mutations_per_monomer"].quantile(0.995) * 1.05

    ax = axes[0]
    sns.violinplot(
        data=df,
        x="repeat",
        y="mutation_rate",
        hue="activity",
        order=REPEAT_ORDER,
        hue_order=ACTIVITY_ORDER,
        palette=ACTIVITY_COLORS,
        dodge=False,
        cut=0,
        ax=ax,
    )
    ax.set_ylim(0, rate_cap)
    ax.set_xlabel("Repeat class")
    ax.set_ylabel("Mutations per bp")
    ax.set_title("Mutation-rate distributions")
    ax.legend_.remove()

    ax = axes[1]
    sns.violinplot(
        data=df,
        x="repeat",
        y="mutations_per_monomer",
        hue="activity",
        order=REPEAT_ORDER,
        hue_order=ACTIVITY_ORDER,
        palette=ACTIVITY_COLORS,
        dodge=False,
        cut=0,
        ax=ax,
    )
    ax.set_ylim(0, monomer_cap)
    ax.set_xlabel("Repeat class")
    ax.set_ylabel("Mutations per repeat unit")
    ax.set_title("Mutations per repeat unit")
    ax.legend(
        handles=[Patch(color=ACTIVITY_COLORS[label], label=label) for label in ACTIVITY_ORDER],
        loc="upper left",
    )

    ax = axes[2]
    for activity in ACTIVITY_ORDER:
        values = np.sort(df.loc[df["activity"] == activity, "mutation_rate"].to_numpy())
        if values.size:
            cumulative = np.arange(1, values.size + 1) / values.size
            ax.plot(values, cumulative, color=ACTIVITY_COLORS[activity], label=activity, linewidth=2)
    ax.set_xlim(0, rate_cap)
    ax.set_xlabel("Mutations per bp")
    ax.set_ylabel("Cumulative fraction")
    ax.set_title("Empirical cumulative distribution")
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"mutation_distributions{suffix}.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_highlight_figure(
    df: pd.DataFrame,
    y_col: str,
    y_label: str,
    title: str,
    filename: str,
) -> None:
    sns.set_theme(style="whitegrid", context="talk")
    fig, ax = plt.subplots(figsize=(11, 8))

    group_colors = {"G1": "#2ca02c", "G2": "#d62728"}
    cluster_span_colors = {0: "#ff7f0e", 1: "#1f77b4"}
    df = df.copy()
    df["group"] = np.where(df["repeat"].isin(ACTIVE_REPEATS), "G1", "G2")

    y_cap = df[y_col].quantile(0.995) * 1.05
    y_floor = min(0.0, float(df[y_col].min()))

    for cluster in sorted(df["cluster"].unique()):
        subset = df[df["cluster"] == cluster]
        if subset.empty:
            continue
        for group in ("G1", "G2"):
            points = subset[subset["group"] == group]
            if points.empty:
                continue
            ax.scatter(
                points["length"],
                points[y_col],
                c=group_colors[group],
                s=22,
                alpha=0.65,
                linewidths=0,
                zorder=3,
            )

    low, high = df["length"].quantile(0.001), df["length"].quantile(0.999)
    pad_x = (high - low) * 0.06
    gap = (high - low) * 0.02
    centers = np.sort(df.groupby("cluster")["length"].median().to_numpy())
    boundaries = []
    for left, right in zip(centers[:-1], centers[1:]):
        boundaries.append((left + right) / 2)

    edges = [low - pad_x, *boundaries, high + pad_x]
    for cluster, (x0, x1) in enumerate(zip(edges[:-1], edges[1:])):
        color = cluster_span_colors.get(cluster, "#888888")
        ax.axvspan(x0 - gap / 2, x1 + gap / 2, color=color, alpha=0.10, zorder=1)
        ax.axvline(x0, color=color, linestyle="--", linewidth=1.2, alpha=0.7, zorder=2)
        ax.axvline(x1, color=color, linestyle="--", linewidth=1.2, alpha=0.7, zorder=2)
        ax.text(
            (max(x0, low - pad_x) + min(x1, high + pad_x)) / 2,
            y_floor + (y_cap - y_floor) * 0.97,
            f"Cluster {cluster}",
            ha="center",
            va="top",
            color=color,
            fontweight="bold",
            fontsize=14,
        )

    ax.set_xlim(low - pad_x, high + pad_x)
    ax.set_ylim(y_floor, y_cap)
    ax.set_xlabel("Sequence length (bp)")
    ax.set_ylabel(y_label)
    ax.set_title(title)

    handles = [
        plt.Line2D([], [], marker="o", linestyle="", color="#2ca02c", label="G1 (R1, R2, R3)"),
        plt.Line2D([], [], marker="o", linestyle="", color="#d62728", label="G2 (R4, R5)"),
    ]
    handles += [
        Patch(color=cluster_span_colors[c], alpha=0.25, label=f"Cluster {c} region")
        for c in sorted(cluster_span_colors)
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2, frameon=False)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not FASTA_PATH.exists():
        raise FileNotFoundError(f"Input FASTA not found: {FASTA_PATH}")

    df, skipped, total_records = read_fasta(FASTA_PATH)
    print(f"Loaded {len(df)} sequences ({skipped} skipped of {total_records} records)")
    print("Sequences per repeat class:")
    print(df["repeat"].value_counts().reindex(REPEAT_ORDER).to_string())

    period, period_scores = detect_period(df["sequence"].tolist(), *PERIOD_RANGE)
    print(f"\nDetected repeat period: {period} bp (mismatch score {period_scores[period]:.3f})")
    neighbouring = {p: round(period_scores[p], 3) for p in range(period - 2, period + 3)}
    print(f"Neighbouring period scores: {neighbouring}")

    if not CONSENSUS_PATH.exists():
        raise FileNotFoundError(f"Consensus FASTA not found: {CONSENSUS_PATH}")
    consensus_name, consensus_string = read_consensus(CONSENSUS_PATH)
    consensus_length = len(consensus_string)
    print(f"Using reference consensus '{consensus_name}' from {CONSENSUS_PATH.name}, length {consensus_length} bp")
    print(f"Consensus: {consensus_string}")
    if consensus_length != period:
        print(
            f"Note: consensus length ({consensus_length} bp) differs from detected period ({period} bp); "
            "indels are handled by alignment."
        )

    print(
        f"\nAligning sequences to tandem {consensus_name} with Biopython PairwiseAligner "
        f"(mismatch {MISMATCH_COST}, gap open {GAP_OPEN_COST}, gap extend {GAP_EXTEND_COST})..."
    )
    alignment_results = align_biopython(df["sequence"].tolist(), consensus_string)
    run_analysis(df, alignment_results, consensus_length)


def run_analysis(
    df: pd.DataFrame,
    alignment_results: list[dict[str, int]],
    consensus_length: int,
) -> None:
    suffix = OUTPUT_SUFFIX
    df = annotate_mutations(df, alignment_results, consensus_length)
    print("Total edit operations vs consensus:")
    for column in ["substitutions", "insertion_events", "insertion_bp", "deletion_events", "deletion_bp"]:
        print(f"  {column}: {int(df[column].sum())}")

    summary = (
        df.groupby("repeat")[
            ["length", "substitutions", "indel_events", "mutations", "mutation_rate", "mutations_per_monomer"]
        ]
        .agg(["median", "mean"])
        .reindex(REPEAT_ORDER)
    )
    print("\nSequence statistics by repeat class:")
    print(summary.round(4).to_string())

    print("\nLength and mutation summary:")
    overview = df.groupby("repeat").agg(
        n=("length", "size"),
        length_median=("length", "median"),
        length_iqr=("length", lambda values: values.quantile(0.75) - values.quantile(0.25)),
        substitutions_median=("substitutions", "median"),
        indel_events_median=("indel_events", "median"),
        mutations_median=("mutations", "median"),
        mutation_rate_median=("mutation_rate", "median"),
        mutation_rate_mean=("mutation_rate", "mean"),
    )
    print(overview.reindex(REPEAT_ORDER).round(4).to_string())

    labels, scaled, model = fit_kmeans(df, ["length", "mutations"])
    df["cluster"] = labels

    print("\nK-means (k=2) on length + mutations, cluster sizes:")
    print(pd.Series(labels).value_counts().sort_index().to_string())
    print("\nRepeat class by cluster:")
    print(pd.crosstab(df["repeat"], df["cluster"]).reindex(REPEAT_ORDER).to_string())
    print("\nActivity by cluster:")
    activity_table = pd.crosstab(df["activity"], df["cluster"]).reindex(ACTIVITY_ORDER)
    print(activity_table.to_string())

    metrics = cluster_summary(df, labels)
    print(f"\nAdjusted Rand index (cluster vs activity): {metrics['ari']:.4f}")
    print(f"Balanced accuracy of best cluster-to-activity mapping: {metrics['balanced_accuracy']:.4f}")
    print(f"Silhouette score: {metrics['silhouette']:.4f}")
    print(f"Chi-square test of cluster vs activity: chi2={metrics['chi2']:.2f}, p={metrics['p_value']:.3e}")

    verdict = (
        "CONFIRMED"
        if metrics["balanced_accuracy"] >= 0.85 and metrics["ari"] >= 0.5
        else "REJECTED"
    )
    print(f"\n>>> HYPOTHESIS {verdict}")
    if verdict == "REJECTED":
        print(
            "    The two clusters do not separate active (R1-R3) from inactive (R4-R5) repeats; "
            "both clusters contain a mixture of activity states."
        )
        print(
            "    The dominant structure is sequence length: R2/R5 (~159 bp) fall into one cluster "
            "while R1/R3/R4 (~318-477 bp) fall into the other."
        )
    else:
        print("    Active (R1-R3) and inactive (R4-R5) repeats occupy different clusters.")

    print("\nSensitivity of the two-cluster solution to feature choice:")
    feature_sets = {
        "length + mutations": ["length", "mutations"],
        "length + mutation_rate": ["length", "mutation_rate"],
        "mutations only": ["mutations"],
        "mutation_rate only": ["mutation_rate"],
        "length only": ["length"],
        "length + mutations + mutation_rate": ["length", "mutations", "mutation_rate"],
    }
    sensitivity_rows = []
    for name, features in feature_sets.items():
        feature_labels, feature_scaled, _ = fit_kmeans(df, features)
        activity = np.where(df["activity"].to_numpy() == "active", 1, 0)
        ari = adjusted_rand_score(activity, feature_labels)
        accuracy = balanced_accuracy(activity, feature_labels)
        clusters = pd.crosstab(df["repeat"], feature_labels).reindex(REPEAT_ORDER)
        active_fraction = (
            df.assign(cluster=feature_labels)
            .groupby("cluster")["activity"]
            .apply(lambda values: float((values == "active").mean()))
        )
        dominant_repeats = {}
        for cluster in [0, 1]:
            column = clusters.get(cluster, pd.Series(0, index=clusters.index))
            dominant_repeat = column.idxmax()
            dominant_share = column.max() / column.sum()
            dominant_repeats[cluster] = f"{dominant_repeat} ({dominant_share:.0%})"
        sensitivity_rows.append(
            {
                "features": name,
                "ari": ari,
                "balanced_accuracy": accuracy,
                "active_fraction_cluster_0": active_fraction.get(0, float("nan")),
                "active_fraction_cluster_1": active_fraction.get(1, float("nan")),
                "dominant_cluster_0": dominant_repeats[0],
                "dominant_cluster_1": dominant_repeats[1],
            }
        )
    sensitivity = pd.DataFrame(sensitivity_rows)
    print(sensitivity.round(4).to_string(index=False))
    sensitivity.to_csv(OUTPUT_DIR / f"clustering_sensitivity{suffix}.csv", index=False)

    labels3, _, _ = fit_kmeans(df, ["length", "mutations"], n_clusters=3)
    print("\nLength + mutation structure with k=3 (sanity check for length classes):")
    print(pd.crosstab(df["repeat"], labels3).reindex(REPEAT_ORDER).to_string())

    print("\nLength-matched comparisons of mutation rate (Mann-Whitney U):")
    for left, right in [("R2", "R5"), ("R3", "R4")]:
        left_values = df.loc[df["repeat"] == left, "mutation_rate"]
        right_values = df.loc[df["repeat"] == right, "mutation_rate"]
        statistic, p_value = mannwhitneyu(left_values, right_values, alternative="two-sided")
        print(
            f"  {left} vs {right}: median {left_values.median():.4f} vs {right_values.median():.4f}, "
            f"mean {left_values.mean():.4f} vs {right_values.mean():.4f}, p={p_value:.3e}"
        )

    statistic, p_value = kruskal(*[df.loc[df["repeat"] == repeat, "mutation_rate"] for repeat in REPEAT_ORDER])
    print(f"\nKruskal-Wallis across repeat classes: H={statistic:.2f}, p={p_value:.3e}")

    df["snps_per_100bp"] = df["mutations"] / df["length"] * 100

    make_main_figure(df, verdict, suffix)
    make_distribution_figure(df, suffix)
    make_highlight_figure(
        df,
        "mutations",
        "Mutations vs CANR4 (SNPs + indel events)",
        "Length vs absolute SNPs with K-means clusters highlighted (k=2)",
        f"cluster_highlight_length_vs_snps{suffix}.png",
    )

    density_df = df.copy()
    density_labels, _, _ = fit_kmeans(density_df, ["length", "snps_per_100bp"])
    density_df["cluster"] = density_labels
    print("\nK-means (k=2) on length + SNPs per 100 bp, repeat class by cluster:")
    print(pd.crosstab(density_df["repeat"], density_df["cluster"]).reindex(REPEAT_ORDER).to_string())
    make_highlight_figure(
        density_df,
        "snps_per_100bp",
        "Mutations per 100 bp",
        "Length vs SNP density with K-means clusters highlighted (k=2)",
        f"cluster_highlight_length_vs_snp_rate{suffix}.png",
    )

    output_columns = [
        "header",
        "repeat",
        "locus",
        "start",
        "end",
        "strand",
        "length",
        "substitutions",
        "insertion_events",
        "insertion_bp",
        "deletion_events",
        "deletion_bp",
        "indel_events",
        "mutations",
        "alignment_cost",
        "snps_per_100bp",
        "mutation_rate",
        "mutations_per_monomer",
        "phase",
        "cluster",
        "activity",
        "sequence",
    ]
    df[output_columns].to_csv(OUTPUT_DIR / f"sequence_analysis_results{suffix}.csv", index=False)

    print("\nSaved outputs:")
    print(f"  {OUTPUT_DIR / f'cluster_analysis_R{suffix}.png'}")
    print(f"  {OUTPUT_DIR / f'mutation_distributions{suffix}.png'}")
    print(f"  {OUTPUT_DIR / f'cluster_highlight_length_vs_snps{suffix}.png'}")
    print(f"  {OUTPUT_DIR / f'cluster_highlight_length_vs_snp_rate{suffix}.png'}")
    print(f"  {OUTPUT_DIR / f'sequence_analysis_results{suffix}.csv'}")
    print(f"  {OUTPUT_DIR / f'clustering_sensitivity{suffix}.csv'}")

if __name__ == "__main__":
    main()
