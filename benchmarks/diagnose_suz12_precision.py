"""Why is SUZ12 precision low? Precision of called peaks by rank and by distance.

For repeat 1 of the clean re-run (e56d07e), counts called peaks that lie within
W bp of an ENCODE IDR reference peak, for all called peaks and for the
strongest N by MACS q-value. W = 0 is the overlap rule the fidelity score uses.
Writes one row per (subset, window) to a results table.

  python diagnose_suz12_precision.py        (default python; bedtools from the fidelity env)
"""
import asyncio, os, subprocess, tempfile
from pathlib import Path
import qualia

HERE = Path(__file__).resolve().parent
PEAKS = HERE / "results/fidelity_nonrna_e56d07e_claude-opus-5-5/encsr000euq_suz12_h1/rep1/results/encsr000euq_chipseq/peaks/SUZ12_ENCSR000EUQ_q0.05.narrowPeak"
REF = HERE / "references/encsr000euq_suz12_idr_peaks.narrowPeak"
MM = [os.path.expanduser("~/bin/micromamba"), "run", "-n", "fidelity"]
ENV = {**os.environ, "MAMBA_ROOT_PREFIX": os.path.expanduser("~/micromamba")}


def bedtools(*args: str) -> int:
    out = subprocess.run([*MM, "bedtools", *args], capture_output=True, text=True, check=True, env=ENV).stdout
    return sum(1 for line in out.splitlines() if line.strip())


async def main() -> None:
    called = sorted((l.split("\t") for l in PEAKS.read_text().splitlines() if l.strip()), key=lambda f: -float(f[8]))
    n_ref = sum(1 for l in REF.read_text().splitlines() if l.strip())
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        ref_bed = Path(tmp) / "ref.bed"
        ref_bed.write_text("".join("\t".join(l.split("\t")[:3]) + "\n" for l in REF.read_text().splitlines() if l.strip()))
        for label, n in (("strongest 1,000", 1000), ("strongest 2,000", 2000), (f"strongest {n_ref:,} (reference size)", n_ref),
                         (f"all {len(called):,}", len(called))):
            sub = Path(tmp) / "sub.bed"
            sub.write_text("".join("\t".join(f[:3]) + "\n" for f in called[:n]))
            for w in (0, 1000, 10000):
                hit = bedtools("window", "-u", "-w", str(w), "-a", str(sub), "-b", str(ref_bed))
                rows.append({"called_subset": label, "n_called": float(n), "window_bp": float(w), "n_near_reference": float(hit),
                             "fraction_near_reference": round(hit / n, 4), "n_reference": float(n_ref)})
                print(f"{label:38s} W={w:6d}  {hit:5d} / {n} = {hit / n:.3f}")
    table = qualia.table("suz12-precision-by-rank-e56d07e", title="SUZ12 called peaks near a reference peak, by rank and window", replace_own=True)
    receipt = await table.write(rows); await table.flush()
    print("table", receipt.get("table_id") if isinstance(receipt, dict) else receipt)


if __name__ == "__main__":
    asyncio.run(main())
