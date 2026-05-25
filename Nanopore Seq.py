#!/usr/bin/env python3

import argparse
import gzip
import math
import re
import shutil
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle


# ============================================================
# UTILS
# ============================================================

def run_cmd(cmd):
    cmd = [str(x) for x in cmd]
    subprocess.run(cmd, check=True)


def safe_name(name):
    return (
        str(name)
        .replace(" ", "_")
        .replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
    )


def count_fastq_reads(path):
    n_lines = 0
    path = str(path)

    if path.endswith(".gz"):
        with gzip.open(path, "rt") as f:
            for _ in f:
                n_lines += 1
    else:
        with open(path, "r") as f:
            for _ in f:
                n_lines += 1

    return n_lines // 4


def read_ref_length(cigar):
    total = 0
    for l, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
        if op in ["M", "D", "N", "=", "X"]:
            total += int(l)
    return total


def cigar_blocks(start, cigar):
    pos = start
    blocks = []

    for l, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
        l = int(l)

        if op in ["M", "=", "X"]:
            blocks.append((pos, pos + l))
            pos += l
        elif op in ["N", "D"]:
            pos += l
        else:
            # I, S, H, P do not consume reference
            pass

    return blocks


def interval_overlap(a_start, a_end, b_start, b_end):
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def any_block_overlaps_interval(blocks, start, end):
    for bs, be in blocks:
        if interval_overlap(bs, be, start, end) > 0:
            return True
    return False


def block_overlaps_any_exon(block, exon_blocks):
    bs, be = block
    for es, ee in exon_blocks:
        if interval_overlap(bs, be, es, ee) > 0:
            return True
    return False


def compute_n50(lengths):
    if not lengths:
        return 0
    lengths = sorted(lengths, reverse=True)
    total = sum(lengths)
    csum = 0
    for x in lengths:
        csum += x
        if csum >= total / 2:
            return x
    return 0


def copy_if_exists(src, dst_dir):
    src = Path(src)
    dst_dir = Path(dst_dir)
    if src.exists():
        shutil.copy2(src, dst_dir / src.name)


# ============================================================
# FASTQ COLLECTION
# ============================================================

def collect_fastqs(reads_dir):
    files = []
    for f in Path(reads_dir).rglob("*"):
        if f.is_file() and str(f).endswith((".fastq", ".fq", ".fastq.gz", ".fq.gz")):
            files.append(f)
    return sorted(files)


# ============================================================
# REFERENCE PREP
# ============================================================

def extract_chr(genome_fa, chrom, outdir):
    out_chr = Path(outdir) / f"chr{chrom}.fa"

    run_cmd(["samtools", "faidx", genome_fa, chrom])

    with open(out_chr, "w") as f:
        subprocess.run(
            ["samtools", "faidx", genome_fa, chrom],
            stdout=f,
            check=True
        )

    return out_chr


# ============================================================
# ALIGN ISOFORM
# ============================================================

def align_isoform(chr_fa, isoform_fa, outdir):
    sam = Path(outdir) / "iso.sam"
    bam = Path(outdir) / "iso.bam"

    with open(sam, "w") as f:
        subprocess.run(
            ["minimap2", "-ax", "splice", str(chr_fa), str(isoform_fa)],
            stdout=f,
            check=True
        )

    run_cmd(["samtools", "sort", str(sam), "-o", str(bam)])
    run_cmd(["samtools", "index", str(bam)])

    lines = subprocess.check_output(["samtools", "view", str(bam)], text=True).splitlines()
    if not lines:
        raise RuntimeError("The isoform reference did not align to the selected chromosome.")

    f = lines[0].split("\t")
    chrom = f[2]
    start = int(f[3])
    mapq = int(f[4])
    cigar = f[5]

    end = start + read_ref_length(cigar)
    blocks = cigar_blocks(start, cigar)

    try:
        sam.unlink()
    except Exception:
        pass

    return {
        "chrom": chrom,
        "start": start,
        "end": end,
        "mapq": mapq,
        "cigar": cigar,
        "blocks": blocks,
    }


# ============================================================
# ALIGN READS PER RUN
# ============================================================

def align_reads_per_run(chr_fa, fastqs, outdir):
    run_bams = {}
    run_fastq_map = {}

    for i, fq in enumerate(fastqs, start=1):
        run_name = f"Run-{i}"
        rdir = Path(outdir) / run_name
        rdir.mkdir(parents=True, exist_ok=True)

        sam = rdir / f"{run_name}.sam"
        bam = rdir / f"{run_name}.bam"

        with open(sam, "w") as f:
            subprocess.run(
                ["minimap2", "-ax", "map-ont", str(chr_fa), str(fq)],
                stdout=f,
                check=True
            )

        run_cmd(["samtools", "sort", str(sam), "-o", str(bam)])
        run_cmd(["samtools", "index", str(bam)])

        try:
            sam.unlink()
        except Exception:
            pass

        run_bams[run_name] = bam
        run_fastq_map[run_name] = Path(fq)

    return run_bams, run_fastq_map


# ============================================================
# READ EXTRACTION
# ============================================================

def get_reads_for_region(run_bams, region):
    """
    Returns:
      dict[run_name] = list of read dicts
    """
    runs = defaultdict(list)

    for run_name, bam in run_bams.items():
        out = subprocess.check_output(["samtools", "view", str(bam), region], text=True)

        for line in out.splitlines():
            f = line.split("\t")
            qname = f[0]
            chrom = f[2]
            start = int(f[3])
            mapq = int(f[4])
            cigar = f[5]
            seq = f[9] if len(f) > 9 else "*"

            blocks = cigar_blocks(start, cigar)
            end = start + read_ref_length(cigar)
            read_len = len(seq) if seq != "*" else 0

            runs[run_name].append({
                "qname": qname,
                "chrom": chrom,
                "start": start,
                "end": end,
                "mapq": mapq,
                "cigar": cigar,
                "blocks": blocks,
                "read_len": read_len,
            })

    return runs


# ============================================================
# STRICT ISOFORM SUPPORT
# ============================================================

def isoform_junctions(exon_blocks):
    juncs = []
    for i in range(len(exon_blocks) - 1):
        left_exon_end = exon_blocks[i][1]
        right_exon_start = exon_blocks[i + 1][0]
        juncs.append((left_exon_end, right_exon_start))
    return juncs


def read_junctions(read_blocks):
    juncs = []
    if len(read_blocks) < 2:
        return juncs

    for i in range(len(read_blocks) - 1):
        juncs.append((read_blocks[i][1], read_blocks[i + 1][0]))
    return juncs


def read_supports_isoform_strict(read_blocks, exon_blocks, junction_tolerance=20):
    """
    Strict support definition:
    1) The read must contain at least one splice junction (>=2 aligned blocks)
    2) Every aligned block must overlap at least one reference exon
    3) At least one read junction must match one reference isoform junction
       within junction_tolerance bp on both sides
    """
    if len(read_blocks) < 2:
        return False

    # Every block must overlap a reference exon
    for block in read_blocks:
        if not block_overlaps_any_exon(block, exon_blocks):
            return False

    iso_juncs = isoform_junctions(exon_blocks)
    rj = read_junctions(read_blocks)

    for rs, re_ in rj:
        for is_, ie_ in iso_juncs:
            if abs(rs - is_) <= junction_tolerance and abs(re_ - ie_) <= junction_tolerance:
                return True

    return False


def read_overlaps_207_exons(read_blocks, exon_blocks):
    for block in read_blocks:
        if block_overlaps_any_exon(block, exon_blocks):
            return True
    return False


# ============================================================
# COVERAGE
# ============================================================

def get_coverage(run_bams, region):
    cov = defaultdict(int)

    for bam in run_bams.values():
        out = subprocess.check_output(
            ["samtools", "depth", "-a", "-r", region, str(bam)],
            text=True
        )

        for line in out.splitlines():
            f = line.split("\t")
            pos = int(f[1])
            cov[pos] += int(f[2])

    x = sorted(cov.keys())
    y = [cov[p] for p in x]
    return x, y


# ============================================================
# SUMMARIES
# ============================================================

def build_alignment_summary(
    run_bams,
    run_fastq_map,
    run_reads_locus,
    exon_blocks,
    locus_start,
    locus_end,
    junction_tolerance=20,
):
    rows = []

    for run_name in sorted(run_bams.keys(), key=lambda s: int(s.split("-")[1])):
        bam = run_bams[run_name]
        fastq = run_fastq_map[run_name]

        total_fastq_reads = count_fastq_reads(fastq)
        mapped_chr6 = int(subprocess.check_output(
            ["samtools", "view", "-c", "-F", "4", str(bam)],
            text=True
        ).strip())

        reads_locus = run_reads_locus.get(run_name, [])

        n_casc15_locus = 0
        n_207_exon_overlap = 0
        n_207_strict = 0

        for r in reads_locus:
            blocks = r["blocks"]

            if any_block_overlaps_interval(blocks, locus_start, locus_end):
                n_casc15_locus += 1

            if read_overlaps_207_exons(blocks, exon_blocks):
                n_207_exon_overlap += 1

            if read_supports_isoform_strict(
                blocks,
                exon_blocks,
                junction_tolerance=junction_tolerance
            ):
                n_207_strict += 1

        pct_chr6_of_fastq = (mapped_chr6 / total_fastq_reads * 100) if total_fastq_reads else 0
        pct_casc15_of_chr6 = (n_casc15_locus / mapped_chr6 * 100) if mapped_chr6 else 0
        pct_207_strict_of_chr6 = (n_207_strict / mapped_chr6 * 100) if mapped_chr6 else 0

        rows.append({
            "run": run_name,
            "fastq_file": fastq.name,
            "total_reads_fastq": total_fastq_reads,
            "mapped_chr6": mapped_chr6,
            "aligned_casc15_locus": n_casc15_locus,
            "aligned_207_exon_overlap": n_207_exon_overlap,
            "strict_support_207": n_207_strict,
            "pct_chr6_of_fastq": pct_chr6_of_fastq,
            "pct_casc15_of_chr6": pct_casc15_of_chr6,
            "pct_207_strict_of_chr6": pct_207_strict_of_chr6,
        })

    total_reads_fastq = sum(r["total_reads_fastq"] for r in rows)
    total_mapped_chr6 = sum(r["mapped_chr6"] for r in rows)
    total_casc15 = sum(r["aligned_casc15_locus"] for r in rows)
    total_207_overlap = sum(r["aligned_207_exon_overlap"] for r in rows)
    total_207_strict = sum(r["strict_support_207"] for r in rows)

    total_row = {
        "run": "TOTAL",
        "fastq_file": "-",
        "total_reads_fastq": total_reads_fastq,
        "mapped_chr6": total_mapped_chr6,
        "aligned_casc15_locus": total_casc15,
        "aligned_207_exon_overlap": total_207_overlap,
        "strict_support_207": total_207_strict,
        "pct_chr6_of_fastq": (total_mapped_chr6 / total_reads_fastq * 100) if total_reads_fastq else 0,
        "pct_casc15_of_chr6": (total_casc15 / total_mapped_chr6 * 100) if total_mapped_chr6 else 0,
        "pct_207_strict_of_chr6": (total_207_strict / total_mapped_chr6 * 100) if total_mapped_chr6 else 0,
    }

    return rows, total_row


def build_read_length_summary(run_reads_plot, run_reads_locus):
    rows = []

    run_names = sorted(
        set(list(run_reads_plot.keys()) + list(run_reads_locus.keys())),
        key=lambda s: int(s.split("-")[1])
    )

    for run_name in run_names:
        reads_plot = run_reads_plot.get(run_name, [])
        reads_locus = run_reads_locus.get(run_name, [])

        lengths_plot = [r["read_len"] for r in reads_plot if r["read_len"] > 0]
        lengths_locus = [r["read_len"] for r in reads_locus if r["read_len"] > 0]

        rows.append({
            "run": run_name,
            "n_reads_plot_region": len(lengths_plot),
            "mean_length_plot_region": statistics.mean(lengths_plot) if lengths_plot else 0,
            "median_length_plot_region": statistics.median(lengths_plot) if lengths_plot else 0,
            "min_length_plot_region": min(lengths_plot) if lengths_plot else 0,
            "max_length_plot_region": max(lengths_plot) if lengths_plot else 0,
            "n50_plot_region": compute_n50(lengths_plot),
            "n_reads_locus": len(lengths_locus),
            "mean_length_locus": statistics.mean(lengths_locus) if lengths_locus else 0,
            "median_length_locus": statistics.median(lengths_locus) if lengths_locus else 0,
            "min_length_locus": min(lengths_locus) if lengths_locus else 0,
            "max_length_locus": max(lengths_locus) if lengths_locus else 0,
            "n50_locus": compute_n50(lengths_locus),
        })

    return rows


def build_coverage_summary(x, y, region_start, region_end):
    region_len = region_end - region_start + 1

    if not x or not y:
        return {
            "region_start": region_start,
            "region_end": region_end,
            "region_length_bp": region_len,
            "mean_coverage": 0,
            "median_coverage": 0,
            "max_coverage": 0,
            "covered_bases": 0,
            "percent_region_covered": 0,
        }

    covered_bases = sum(1 for d in y if d > 0)

    return {
        "region_start": region_start,
        "region_end": region_end,
        "region_length_bp": region_len,
        "mean_coverage": statistics.mean(y),
        "median_coverage": statistics.median(y),
        "max_coverage": max(y),
        "covered_bases": covered_bases,
        "percent_region_covered": covered_bases / region_len * 100 if region_len else 0,
    }


def build_exon_coverage(x, y, exon_blocks):
    cov_dict = dict(zip(x, y))
    rows = []

    for i, (s, e) in enumerate(exon_blocks, start=1):
        vals = [cov_dict.get(p, 0) for p in range(s, e)]
        rows.append({
            "exon": f"Exon-{i}",
            "start": s,
            "end": e,
            "mean_cov": statistics.mean(vals) if vals else 0,
            "max_cov": max(vals) if vals else 0,
        })

    return rows


# ============================================================
# FIGURES
# ============================================================

def plot_runs_original_style(runs_plot, region, exon_blocks, outpng, isoform_label, max_reads_plot=100):
    chrom, coords = region.split(":")
    start, end = map(int, coords.split("-"))

    run_names = sorted(runs_plot.keys(), key=lambda s: int(s.split("-")[1]))
    colors = plt.cm.tab10.colors

    n_rows = len(run_names) + 1
    fig_h = max(6, 1.6 + n_rows * 1.1)
    fig, axes = plt.subplots(n_rows, 1, figsize=(16, fig_h), sharex=True)

    if n_rows == 1:
        axes = [axes]

    # isoform
    ax_iso = axes[0]
    ax_iso.plot([start, end], [0.5, 0.5], color="red", linewidth=1.2)

    for s, e in exon_blocks:
        ax_iso.add_patch(Rectangle((s, 0.3), e - s, 0.4, color="red"))

    ax_iso.set_title(f"{isoform_label} reference and per-run read spans", fontsize=12, fontweight="bold")
    ax_iso.set_yticks([])
    ax_iso.set_ylim(0, 1)

    for i, run_name in enumerate(run_names):
        ax = axes[i + 1]
        reads = runs_plot[run_name]
        col = colors[i % 10]

        for j, r in enumerate(reads[:max_reads_plot]):
            ax.plot([r["start"], r["end"]], [j, j], color=col, linewidth=1)

        ax.set_ylabel(f"{run_name}\n(n={len(reads)})", rotation=0, labelpad=40, fontsize=8, va="center")
        ax.set_yticks([])

    axes[-1].set_xlabel(f"chr{chrom} genomic coordinate")
    plt.tight_layout()
    plt.savefig(outpng, dpi=300, bbox_inches="tight")
    plt.close()


def plot_cov(x, y, region, exon_blocks, outpng, isoform_label):
    chrom, coords = region.split(":")
    start, end = map(int, coords.split("-"))

    fig, ax = plt.subplots(figsize=(16, 4))

    if x and y:
        ax.plot(x, y, color="black", linewidth=1)
        ax.fill_between(x, y, alpha=0.3, color="black")

    iso_start = min(s for s, e in exon_blocks)
    iso_end = max(e for s, e in exon_blocks)

    ax.axvspan(iso_start, iso_end, color="red", alpha=0.1)
    ax.set_xlim(start, end)
    ax.set_xlabel(f"chr{chrom} position")
    ax.set_ylabel("Depth")
    ax.set_title(f"Coverage across the {isoform_label} region", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(outpng, dpi=300, bbox_inches="tight")
    plt.close()


def plot_alignment_summary(summary_rows, total_row, outpng, isoform_label):
    run_names = [r["run"] for r in summary_rows]
    chr6_vals = [r["mapped_chr6"] for r in summary_rows]
    casc15_vals = [r["aligned_casc15_locus"] for r in summary_rows]
    strict207_vals = [r["strict_support_207"] for r in summary_rows]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={"width_ratios": [2.6, 1.1]})

    # Panel A: per run
    ax = axes[0]
    x = np.arange(len(run_names))
    width = 0.25

    ax.bar(x - width, chr6_vals, width, label="Aligned to chr6")
    ax.bar(x, casc15_vals, width, label="Aligned to CASC15 locus")
    ax.bar(x + width, strict207_vals, width, label=f"Strict support for {isoform_label}")

    ax.set_xticks(x)
    ax.set_xticklabels(run_names, rotation=45, ha="right")
    ax.set_ylabel("Read count")
    ax.set_title("Per-run alignment summary", fontweight="bold")
    ax.legend(fontsize=8)

    # Panel B: total
    ax2 = axes[1]
    cats = ["chr6", "CASC15", isoform_label]
    vals = [
        total_row["mapped_chr6"],
        total_row["aligned_casc15_locus"],
        total_row["strict_support_207"],
    ]
    bars = ax2.bar(cats, vals)
    ax2.set_title("Total", fontweight="bold")
    ax2.set_ylabel("Read count")

    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height(), str(v), ha="center", va="bottom", fontsize=9)

    fig.suptitle(f"Nanopore read alignment summary for {isoform_label}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(outpng, dpi=300, bbox_inches="tight")
    plt.close()


def build_pixelart_matrix(runs_plot, region_start, region_end, n_bins=180):
    run_names = sorted(runs_plot.keys(), key=lambda s: int(s.split("-")[1]))
    bin_edges = np.linspace(region_start, region_end, n_bins + 1)
    matrix = np.zeros((len(run_names), n_bins), dtype=float)

    for i, run_name in enumerate(run_names):
        for r in runs_plot[run_name]:
            for block_start, block_end in r["blocks"]:
                if block_end < region_start or block_start > region_end:
                    continue

                start_bin = np.searchsorted(bin_edges, block_start, side="right") - 1
                end_bin = np.searchsorted(bin_edges, block_end, side="left")

                start_bin = max(0, start_bin)
                end_bin = min(n_bins - 1, end_bin)

                if end_bin < start_bin:
                    continue

                for b in range(start_bin, end_bin + 1):
                    left = bin_edges[b]
                    right = bin_edges[b + 1]
                    ov = interval_overlap(block_start, block_end, left, right)
                    if ov > 0:
                        matrix[i, b] += 1

    return run_names, matrix, bin_edges


def build_isoform_pixel_row(exon_blocks, bin_edges):
    n_bins = len(bin_edges) - 1
    row = np.zeros((1, n_bins), dtype=float)

    for b in range(n_bins):
        left = bin_edges[b]
        right = bin_edges[b + 1]

        for s, e in exon_blocks:
            if interval_overlap(s, e, left, right) > 0:
                row[0, b] = 1
                break

    return row


def plot_runs_pixelart(runs_plot, region, exon_blocks, outpng, isoform_label, n_bins=180):
    chrom, coords = region.split(":")
    reg_start, reg_end = map(int, coords.split("-"))

    if not runs_plot:
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.text(0.5, 0.5, "No reads found in region", ha="center", va="center")
        ax.axis("off")
        plt.tight_layout()
        plt.savefig(outpng, dpi=300, bbox_inches="tight")
        plt.close()
        return

    run_names, run_matrix, bin_edges = build_pixelart_matrix(runs_plot, reg_start, reg_end, n_bins)
    iso_row = build_isoform_pixel_row(exon_blocks, bin_edges)

    run_plot = np.log1p(run_matrix)

    n_runs = len(run_names)
    total_rows = n_runs + 2  # isoform + spacer + runs

    fig_h = max(4.5, 1.7 + total_rows * 0.34)
    fig, ax = plt.subplots(figsize=(13, fig_h))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("#F7F7F7")

    # Run matrix
    y_edges_runs = np.arange(2, 2 + n_runs + 1)
    X_runs, Y_runs = np.meshgrid(bin_edges, y_edges_runs)

    im = ax.pcolormesh(
        X_runs,
        Y_runs,
        run_plot,
        cmap="Blues",
        shading="flat",
        vmin=0
    )

    # Isoform row
    iso_masked = np.ma.masked_where(iso_row == 0, iso_row)
    X_iso, Y_iso = np.meshgrid(bin_edges, [0, 1])
    red_cmap = ListedColormap(["#9B0000"])

    ax.pcolormesh(
        X_iso,
        Y_iso,
        iso_masked,
        cmap=red_cmap,
        shading="flat",
        vmin=0,
        vmax=1
    )

    ax.set_xlim(reg_start, reg_end)
    ax.set_ylim(0, total_rows)
    ax.invert_yaxis()

    y_ticks = [0.5] + [2 + i + 0.5 for i in range(n_runs)]
    y_labels = ["Isoform"] + [f"{r} (n={len(runs_plot[r])})" for r in run_names]
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=8)

    xticks = np.linspace(reg_start, reg_end, 6, dtype=int)
    ax.set_xticks(xticks)
    ax.set_xticklabels([f"{x/1e6:.2f}" for x in xticks], fontsize=9)

    ax.set_xlabel(f"chr{chrom} position (Mb)", fontsize=10)
    ax.set_title(f"{isoform_label}: single-panel pixel-art view", fontsize=14, fontweight="bold", pad=12)

    for y in range(total_rows + 1):
        ax.axhline(y, color="white", linewidth=0.65, alpha=0.95)

    guide_positions = np.linspace(reg_start, reg_end, 8)
    for x in guide_positions:
        ax.axvline(x, color="white", linewidth=0.65, alpha=0.45)

    ax.axhline(1, color="#DDDDDD", linewidth=1.0)
    ax.axhline(2, color="#DDDDDD", linewidth=1.0)

    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("log1p(read block count per bin)", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    plt.tight_layout()
    plt.savefig(outpng, dpi=300, bbox_inches="tight")
    plt.close()


# ============================================================
# TABLE EXPORTS
# ============================================================

def save_run_fastq_map(run_fastq_map, outdir):
    with open(Path(outdir) / "run_fastq_map.tsv", "w") as f:
        f.write("run\tfastq_file\tfastq_path\n")
        for run_name in sorted(run_fastq_map.keys(), key=lambda s: int(s.split("-")[1])):
            fq = run_fastq_map[run_name]
            f.write(f"{run_name}\t{fq.name}\t{fq}\n")


def save_alignment_summary(summary_rows, total_row, outdir):
    with open(Path(outdir) / "alignment_summary.tsv", "w") as f:
        f.write(
            "run\tfastq_file\ttotal_reads_fastq\tmapped_chr6\taligned_casc15_locus\t"
            "aligned_207_exon_overlap\tstrict_support_207\tpct_chr6_of_fastq\t"
            "pct_casc15_of_chr6\tpct_207_strict_of_chr6\n"
        )
        for r in summary_rows + [total_row]:
            f.write(
                f"{r['run']}\t{r['fastq_file']}\t{r['total_reads_fastq']}\t{r['mapped_chr6']}\t"
                f"{r['aligned_casc15_locus']}\t{r['aligned_207_exon_overlap']}\t"
                f"{r['strict_support_207']}\t{r['pct_chr6_of_fastq']:.2f}\t"
                f"{r['pct_casc15_of_chr6']:.2f}\t{r['pct_207_strict_of_chr6']:.2f}\n"
            )


def save_reads_coordinates(run_reads_plot, locus_start, locus_end, exon_blocks, outdir, junction_tolerance=20):
    with open(Path(outdir) / "reads_coordinates.tsv", "w") as f:
        f.write(
            "run\tqname\tchrom\tstart\tend\tmapq\tcigar\tread_length\tn_blocks\t"
            "overlaps_casc15_locus\toverlaps_207_exons\tstrict_support_207\n"
        )

        run_names = sorted(run_reads_plot.keys(), key=lambda s: int(s.split("-")[1]))
        for run_name in run_names:
            for r in run_reads_plot[run_name]:
                overlaps_locus = any_block_overlaps_interval(r["blocks"], locus_start, locus_end)
                overlaps_207 = read_overlaps_207_exons(r["blocks"], exon_blocks)
                strict_207 = read_supports_isoform_strict(
                    r["blocks"],
                    exon_blocks,
                    junction_tolerance=junction_tolerance
                )

                f.write(
                    f"{run_name}\t{r['qname']}\t{r['chrom']}\t{r['start']}\t{r['end']}\t"
                    f"{r['mapq']}\t{r['cigar']}\t{r['read_len']}\t{len(r['blocks'])}\t"
                    f"{int(overlaps_locus)}\t{int(overlaps_207)}\t{int(strict_207)}\n"
                )


def save_read_length_summary(rows, outdir):
    with open(Path(outdir) / "read_length_summary.tsv", "w") as f:
        f.write(
            "run\tn_reads_plot_region\tmean_length_plot_region\tmedian_length_plot_region\t"
            "min_length_plot_region\tmax_length_plot_region\tn50_plot_region\t"
            "n_reads_locus\tmean_length_locus\tmedian_length_locus\t"
            "min_length_locus\tmax_length_locus\tn50_locus\n"
        )
        for r in rows:
            f.write(
                f"{r['run']}\t{r['n_reads_plot_region']}\t{r['mean_length_plot_region']:.2f}\t"
                f"{r['median_length_plot_region']:.2f}\t{r['min_length_plot_region']}\t"
                f"{r['max_length_plot_region']}\t{r['n50_plot_region']}\t"
                f"{r['n_reads_locus']}\t{r['mean_length_locus']:.2f}\t"
                f"{r['median_length_locus']:.2f}\t{r['min_length_locus']}\t"
                f"{r['max_length_locus']}\t{r['n50_locus']}\n"
            )


def save_exon_coverage(rows, outdir):
    with open(Path(outdir) / "exon_coverage.tsv", "w") as f:
        f.write("exon\tstart\tend\tmean_cov\tmax_cov\n")
        for r in rows:
            f.write(
                f"{r['exon']}\t{r['start']}\t{r['end']}\t{r['mean_cov']:.2f}\t{r['max_cov']}\n"
            )


def save_coverage_summary(row, outdir):
    with open(Path(outdir) / "coverage_summary.tsv", "w") as f:
        f.write("metric\tvalue\n")
        for k, v in row.items():
            if isinstance(v, float):
                f.write(f"{k}\t{v:.4f}\n")
            else:
                f.write(f"{k}\t{v}\n")


def save_pipeline_log(args, iso_info, plot_region, locus_region, outdir, fastqs):
    with open(Path(outdir) / "pipeline_log.txt", "w") as f:
        f.write("CASC15 Nanopore Thesis Pipeline\n")
        f.write("=" * 50 + "\n")
        f.write(f"reads_dir: {args.reads_dir}\n")
        f.write(f"genome: {args.genome}\n")
        f.write(f"isoform: {args.isoform}\n")
        f.write(f"outdir: {args.outdir}\n")
        f.write(f"chromosome: {args.chrom}\n")
        f.write(f"padding: {args.padding}\n")
        f.write(f"max_reads_plot: {args.max_reads_plot}\n")
        f.write(f"pixel_bins: {args.pixel_bins}\n")
        f.write(f"junction_tolerance: {args.junction_tolerance}\n")
        f.write(f"n_fastq_files: {len(fastqs)}\n")
        f.write(f"isoform_mapped_region: {iso_info['chrom']}:{iso_info['start']}-{iso_info['end']}\n")
        f.write(f"plot_region: {plot_region}\n")
        f.write(f"locus_region: {locus_region}\n")


# ============================================================
# NOTEBOOKLM EXPORT
# ============================================================

def write_notebooklm_master_summary(
    export_dir,
    isoform_label,
    iso_info,
    plot_region,
    locus_region,
    summary_rows,
    total_row
):
    with open(Path(export_dir) / "FIGURE_DATA_SUMMARY.md", "w") as f:
        f.write(f"# Figure data summary: {isoform_label}\n\n")
        f.write("## Reference transcript\n")
        f.write(f"- Isoform: {isoform_label}\n")
        f.write(f"- Mapped region: {iso_info['chrom']}:{iso_info['start']}-{iso_info['end']}\n")
        f.write(f"- Plot region: {plot_region}\n")
        f.write(f"- CASC15 locus region used for summary counts: {locus_region}\n")
        f.write(f"- Number of exon blocks: {len(iso_info['blocks'])}\n\n")

        f.write("## Alignment summary by run\n")
        f.write("| Run | Total FASTQ reads | Aligned to chr6 | Aligned to CASC15 locus | Strict support for isoform |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for r in summary_rows:
            f.write(
                f"| {r['run']} | {r['total_reads_fastq']} | {r['mapped_chr6']} | "
                f"{r['aligned_casc15_locus']} | {r['strict_support_207']} |\n"
            )

        f.write(
            f"| TOTAL | {total_row['total_reads_fastq']} | {total_row['mapped_chr6']} | "
            f"{total_row['aligned_casc15_locus']} | {total_row['strict_support_207']} |\n"
        )
        f.write("\n")

        f.write("## Definitions\n")
        f.write("- **Aligned to chr6**: mapped read in the chr6 BAM.\n")
        f.write("- **Aligned to CASC15 locus**: read overlaps the genomic span from the first to the last mapped exon block of the reference transcript.\n")
        f.write("- **Strict support for isoform**: read has at least one splice junction matching a reference isoform junction within the selected tolerance, and all aligned blocks overlap reference exons.\n")


def write_prompt_alignment_summary(export_dir, isoform_label, summary_rows, total_row):
    with open(Path(export_dir) / "PROMPT_01_ALIGNMENT_SUMMARY.md", "w") as f:
        f.write(f"""Create a clean scientific bar-chart figure summarizing Nanopore alignment results for {isoform_label}.

The figure should have two panels:

Panel A: grouped bars per run
- x-axis: Run-1, Run-2, etc.
- three bars per run:
  1. reads aligned to chromosome 6
  2. reads aligned to the CASC15 locus
  3. reads with strict support for {isoform_label}

Panel B: total counts
- show the total counts for the same three categories

Use the following exact per-run values:
""")
        for r in summary_rows:
            f.write(
                f"- {r['run']}: chr6={r['mapped_chr6']}, CASC15={r['aligned_casc15_locus']}, "
                f"{isoform_label} strict={r['strict_support_207']}\n"
            )

        f.write(f"""
Use the following total values:
- chr6 total = {total_row['mapped_chr6']}
- CASC15 total = {total_row['aligned_casc15_locus']}
- {isoform_label} strict total = {total_row['strict_support_207']}

Style:
- white background
- clean thesis-quality scientific style
- clear labels
- no invented values
- use the attached Python-generated figure only as a visual reference, not as a source of new data
""")


def write_prompt_runs(export_dir, isoform_label, plot_region):
    with open(Path(export_dir) / "PROMPT_02_RUNS.md", "w") as f:
        f.write(f"""Create a scientific figure showing Nanopore read alignments across the {isoform_label} region.

Requirements:
- Show the reference isoform at the top as red exon blocks
- Show each sequencing run below as separate horizontal tracks
- x-axis = genomic coordinates across {plot_region}
- Each run label should show the run name and the number of reads in the plotted region
- The style should be clean, readable, and suitable for a thesis figure
- Do not invent data values
- Use the attached Python-generated figure as a reference for structure
""")


def write_prompt_cov(export_dir, isoform_label, plot_region):
    with open(Path(export_dir) / "PROMPT_03_COVERAGE.md", "w") as f:
        f.write(f"""Create a scientific coverage plot for {isoform_label} across genomic region {plot_region}.

Requirements:
- x-axis = genomic position
- y-axis = read depth
- plot the aggregate Nanopore coverage across all runs
- highlight the reference isoform span with a light red background region
- use a clean black line with subtle fill
- thesis-quality style
- do not invent values
- use the attached Python-generated coverage figure as a structural reference
""")


def write_prompt_pixelart(export_dir, isoform_label, plot_region):
    with open(Path(export_dir) / "PROMPT_04_PIXELART.md", "w") as f:
        f.write(f"""Create a clean scientific single-panel pixel-art style figure for {isoform_label} using genomic region {plot_region}.

Requirements:
- The top row should show the reference isoform as red exon bins
- Below it, show each run as one blue row
- The isoform row and run rows must share the exact same x-axis alignment
- Blue intensity should represent read density per genomic bin
- Use a clean white or light-gray background, subtle separators, and a publication-quality scientific style
- Do not invent values
- Use the attached Python-generated pixel-art figure as a reference for the layout and exact alignment concept
""")


def export_notebooklm_pack(outdir, isoform_label, iso_info, plot_region, locus_region, summary_rows, total_row):
    export_dir = Path(outdir) / "NotebookLM_FigurePack"
    export_dir.mkdir(parents=True, exist_ok=True)

    # Copy all core figures
    for fig_name in [
        "FIG_RUNS.png",
        "FIG_COV.png",
        "FIG_RUNS_PIXELART.png",
        "FIG_ALIGNMENT_SUMMARY.png",
    ]:
        copy_if_exists(Path(outdir) / fig_name, export_dir)

    # Copy all core tables
    for table_name in [
        "run_fastq_map.tsv",
        "alignment_summary.tsv",
        "reads_coordinates.tsv",
        "read_length_summary.tsv",
        "exon_coverage.tsv",
        "coverage_summary.tsv",
        "pipeline_log.txt",
    ]:
        copy_if_exists(Path(outdir) / table_name, export_dir)

    # Write prompts + summary
    write_notebooklm_master_summary(
        export_dir,
        isoform_label,
        iso_info,
        plot_region,
        locus_region,
        summary_rows,
        total_row
    )
    write_prompt_alignment_summary(export_dir, isoform_label, summary_rows, total_row)
    write_prompt_runs(export_dir, isoform_label, plot_region)
    write_prompt_cov(export_dir, isoform_label, plot_region)
    write_prompt_pixelart(export_dir, isoform_label, plot_region)


# ============================================================
# MAIN
# ============================================================

def main():
    p = argparse.ArgumentParser(description="CASC15 Nanopore thesis pipeline")
    p.add_argument("--reads_dir", required=True, help="Folder containing FASTQ/FASTQ.GZ files")
    p.add_argument("--genome", required=True, help="Genome FASTA")
    p.add_argument("--isoform", required=True, help="Isoform FASTA (e.g. CASC15-207.fa)")
    p.add_argument("--outdir", required=True, help="Output folder")
    p.add_argument("--chrom", default="6", help="Chromosome to analyze (default: 6)")
    p.add_argument("--padding", type=int, default=50000, help="Plotting padding around isoform region (default: 50000)")
    p.add_argument("--max_reads_plot", type=int, default=100, help="Max reads per run in FIG_RUNS.png")
    p.add_argument("--pixel_bins", type=int, default=180, help="Number of bins for pixel-art figure")
    p.add_argument("--junction_tolerance", type=int, default=20, help="Tolerance (bp) for strict junction support")
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # 1. Collect FASTQs
    fastqs = collect_fastqs(args.reads_dir)
    if not fastqs:
        raise RuntimeError("No FASTQ files found in reads_dir.")

    # 2. Extract chr6 (or chosen chromosome)
    chr_fa = extract_chr(args.genome, args.chrom, outdir)

    # 3. Align isoform reference
    iso_info = align_isoform(chr_fa, args.isoform, outdir)
    exon_blocks = iso_info["blocks"]
    isoform_label = Path(args.isoform).stem

    locus_start = min(s for s, e in exon_blocks)
    locus_end = max(e for s, e in exon_blocks)

    plot_start = max(1, iso_info["start"] - args.padding)
    plot_end = iso_info["end"] + args.padding

    plot_region = f"{iso_info['chrom']}:{plot_start}-{plot_end}"
    locus_region = f"{iso_info['chrom']}:{locus_start}-{locus_end}"

    # 4. Align reads per run
    run_bams, run_fastq_map = align_reads_per_run(chr_fa, fastqs, outdir)

    # 5. Extract reads in regions
    run_reads_plot = get_reads_for_region(run_bams, plot_region)
    run_reads_locus = get_reads_for_region(run_bams, locus_region)

    # 6. Coverage
    x, y = get_coverage(run_bams, plot_region)

    # 7. Summaries
    summary_rows, total_row = build_alignment_summary(
        run_bams,
        run_fastq_map,
        run_reads_locus,
        exon_blocks,
        locus_start,
        locus_end,
        junction_tolerance=args.junction_tolerance,
    )

    read_length_rows = build_read_length_summary(run_reads_plot, run_reads_locus)
    exon_cov_rows = build_exon_coverage(x, y, exon_blocks)
    coverage_summary = build_coverage_summary(x, y, plot_start, plot_end)

    # 8. Figures
    plot_runs_original_style(
        run_reads_plot,
        plot_region,
        exon_blocks,
        outdir / "FIG_RUNS.png",
        isoform_label,
        max_reads_plot=args.max_reads_plot
    )

    plot_cov(
        x,
        y,
        plot_region,
        exon_blocks,
        outdir / "FIG_COV.png",
        isoform_label
    )

    plot_alignment_summary(
        summary_rows,
        total_row,
        outdir / "FIG_ALIGNMENT_SUMMARY.png",
        isoform_label
    )

    plot_runs_pixelart(
        run_reads_plot,
        plot_region,
        exon_blocks,
        outdir / "FIG_RUNS_PIXELART.png",
        isoform_label,
        n_bins=args.pixel_bins
    )

    # 9. Tables
    save_run_fastq_map(run_fastq_map, outdir)
    save_alignment_summary(summary_rows, total_row, outdir)
    save_reads_coordinates(
        run_reads_plot,
        locus_start,
        locus_end,
        exon_blocks,
        outdir,
        junction_tolerance=args.junction_tolerance
    )
    save_read_length_summary(read_length_rows, outdir)
    save_exon_coverage(exon_cov_rows, outdir)
    save_coverage_summary(coverage_summary, outdir)
    save_pipeline_log(args, iso_info, plot_region, locus_region, outdir, fastqs)

    # 10. NotebookLM export pack
    export_notebooklm_pack(
        outdir,
        isoform_label,
        iso_info,
        plot_region,
        locus_region,
        summary_rows,
        total_row
    )

    print("✅ Pipeline completed")
    print(f"Results saved in: {outdir}")


if __name__ == "__main__":
    main()