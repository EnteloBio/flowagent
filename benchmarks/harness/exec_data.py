"""Tiny, deterministic sequencing data for the execution benchmark.

Everything a plan needs to run for real in seconds: a 12 kb reference with
four genes, a transcriptome and GTF, four paired-end RNA-seq samples (two
conditions) and two paired-end DNA samples that carry planted SNPs. The
content is known, so outputs can be checked against it.
"""
from __future__ import annotations

import gzip
import random
from pathlib import Path
from typing import Dict, List

GENOME_LEN = 12_000
GENES = {"gene1": (1000, 1800), "gene2": (3500, 4300), "gene3": (6000, 6800), "gene4": (9000, 9800)}
READ_LEN = 75
ADAPTER = "AGATCGGAAGAGCACACGTC"
# planted homozygous SNPs (0-based position): shared by both DNA samples, or private to one
SNPS_SHARED = [520, 1210, 2750, 3900, 5105, 6420, 7333, 8800]
SNPS_A_ONLY = [1650, 4720, 9410, 10900]
SNPS_B_ONLY = [2210, 6090, 11200]
RNA_SAMPLES = ["ctrl_1", "ctrl_2", "treat_1", "treat_2"]
DNA_SAMPLES = ["sampleA", "sampleB"]
RNA_PAIRS = {"gene1": 500, "gene2": 500, "gene3": 500, "gene4": 500}
TREAT_FOLD = {"gene1": 0.5, "gene3": 4.0}
DNA_PAIRS = 2400

_COMP = str.maketrans("ACGT", "TGCA")


def revcomp(s: str) -> str:
    return s[::-1].translate(_COMP)


def genome(seed: int = 7) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice("ACGT") for _ in range(GENOME_LEN))


def _mutate(seq: str, positions: List[int]) -> str:
    s = list(seq)
    for p in positions:
        s[p] = {"A": "C", "C": "G", "G": "T", "T": "A"}[s[p]]
    return "".join(s)


def snp_positions(sample: str) -> List[int]:
    """1-based reference positions of the SNPs planted in a DNA sample."""
    own = SNPS_A_ONLY if sample == "sampleA" else SNPS_B_ONLY
    return sorted(p + 1 for p in SNPS_SHARED + own)


def _write_pairs(prefix: Path, source: Dict[str, str], pairs: Dict[str, int], rng: random.Random,
                 adapter_fraction: float = 0.0) -> int:
    n = 0
    with gzip.open(f"{prefix}_R1.fastq.gz", "wt") as r1, gzip.open(f"{prefix}_R2.fastq.gz", "wt") as r2:
        for name, k in pairs.items():
            seq = source[name]
            for _ in range(k):
                frag = rng.randint(180, 300)
                start = rng.randint(0, len(seq) - frag)
                f = seq[start:start + frag]
                a, b = f[:READ_LEN], revcomp(f)[:READ_LEN]
                if adapter_fraction and rng.random() < adapter_fraction:      # short insert: read runs into the adapter
                    keep = rng.randint(45, 60)
                    a = (a[:keep] + ADAPTER)[:READ_LEN]; b = (b[:keep] + ADAPTER)[:READ_LEN]
                q = "I" * READ_LEN
                r1.write(f"@read{n}/1\n{a}\n+\n{q[:len(a)]}\n"); r2.write(f"@read{n}/2\n{b}\n+\n{q[:len(b)]}\n")
                n += 1
    return n


def build(workdir: Path, needs: List[str], seed: int = 7) -> Dict[str, object]:
    """Write the inputs named in ``needs`` (any of: reference, annotation,
    transcriptome, rna, dna, dna_adapters) under ``workdir``; return facts
    about them for the validators."""
    workdir = Path(workdir); g = genome(seed); facts: Dict[str, object] = {"genes": list(GENES), "files": []}
    ref = workdir / "reference"; data = workdir / "data"; ref.mkdir(parents=True, exist_ok=True); data.mkdir(parents=True, exist_ok=True)
    tx = {name: g[a:b] for name, (a, b) in GENES.items()}
    if "reference" in needs:
        (ref / "genome.fa").write_text(">chr1\n" + "\n".join(g[i:i + 60] for i in range(0, len(g), 60)) + "\n"); facts["files"].append("reference/genome.fa")
    if "annotation" in needs:
        lines = []
        for name, (a, b) in GENES.items():
            attr = f'gene_id "{name}"; transcript_id "{name}.t1"; gene_name "{name}";'
            for feat in ("gene", "transcript", "exon"):
                lines.append("\t".join(["chr1", "synthetic", feat, str(a + 1), str(b), ".", "+", ".", attr]))
        (ref / "genes.gtf").write_text("\n".join(lines) + "\n"); facts["files"].append("reference/genes.gtf")
    if "transcriptome" in needs:
        (ref / "transcripts.fa").write_text("".join(f">{k}\n{v}\n" for k, v in tx.items())); facts["files"].append("reference/transcripts.fa")
    if "rna" in needs:
        facts["rna_pairs"] = {}
        for i, s in enumerate(RNA_SAMPLES):
            pairs = {k: int(v * (TREAT_FOLD.get(k, 1.0) if s.startswith("treat") else 1.0)) for k, v in RNA_PAIRS.items()}
            facts["rna_pairs"][s] = _write_pairs(data / s, tx, pairs, random.Random(seed * 100 + i))
            facts["files"] += [f"data/{s}_R1.fastq.gz", f"data/{s}_R2.fastq.gz"]
    for key, samples, frac in (("dna", DNA_SAMPLES, 0.0), ("dna_single", DNA_SAMPLES[:1], 0.0), ("dna_adapters", DNA_SAMPLES[:1], 0.35)):
        if key in needs:
            facts["dna_pairs"] = {}; facts["snps"] = {}
            for i, s in enumerate(samples):
                own = SNPS_A_ONLY if s == "sampleA" else SNPS_B_ONLY
                sg = _mutate(g, SNPS_SHARED + own)
                facts["dna_pairs"][s] = _write_pairs(data / s, {"chr1": sg}, {"chr1": DNA_PAIRS}, random.Random(seed * 1000 + i), adapter_fraction=frac)
                facts["snps"][s] = snp_positions(s)
                facts["files"] += [f"data/{s}_R1.fastq.gz", f"data/{s}_R2.fastq.gz"]
    facts["files"] = sorted(set(facts["files"]))
    return facts
