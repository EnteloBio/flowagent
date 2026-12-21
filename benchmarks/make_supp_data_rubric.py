"""Evidence for each proposed revision of the tool-inference rubric.

For every candidate revision (A1-K) this applies the revision on its own to the
pre-specified rubric, rescores the 4,554 stored plans, and records which plans
change, in how many models, and one example plan. It also lists every plan whose
score changes when all adopted revisions are applied together.

Writes (under results/rerun_2026-12/manuscript/):
  Supplementary_Data_1_rubric_revisions.json   per-revision evidence (input to the Word file)
  Supplementary_Data_2_rescored_plans.tsv      every plan whose score changed

  python make_supp_data_rubric.py
"""
from __future__ import annotations
import collections, copy, csv, json, sys
from pathlib import Path
import yaml
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "results" / "rerun_2026-12"))
from harness.metrics import score_plan
from rubric_review import CHANGES
R = HERE / "results" / "rerun_2026-12"; OUT = R / "manuscript"
NOT_ADOPTED = {"B3": "Bowtie2 is a weaker choice than Bowtie for reads of 18-25 nt, and the plans that used it gave no reason for the choice.",
               "J": "Species-level abundance from Kraken2 alone is less accurate than Kraken2 followed by Bracken, which the prompt's request for abundance estimates calls for."}
META = {  # id -> (revision, reasoning, kind, published method the revision admits)
 "A1": ("bcftools removed from the forbidden tools", "The plans call somatic variants with Mutect2 and use bcftools only to filter, normalise or summarise the calls. One of the pre-specified acceptable tool sets itself contains bcftools, so the rubric contradicted itself.", "removes an internal contradiction", "Mutect2 (Benjamin et al. 2019); bcftools (Danecek et al. 2021)"),
 "A2": ("bcftools removed from the forbidden tools", "As A1: the prompt names Mutect2, and bcftools is used after calling, not in place of it.", "removes an internal contradiction", "bcftools (Danecek et al. 2021)"),
 "B1": ("Any read trimmer accepted before miRDeep2 or miRge3", "The prompt does not name a trimmer, and cutadapt, fastp, Trim Galore and Trimmomatic are interchangeable for adapter removal.", "removes a requirement the prompt does not make", "miRDeep2 (Friedlander et al. 2012); miRge3.0 (Patil and Halushka 2021)"),
 "B2": ("Trimming followed by Bowtie alignment to miRBase accepted", "Alignment of trimmed reads to miRBase hairpins or mature sequences with Bowtie, followed by counting, is a standard way to quantify known miRNAs.", "adds an established alternative", "Bowtie (Langmead et al. 2009); miRBase (Kozomara et al. 2019)"),
 "B3": ("Trimming followed by Bowtie2 alignment to miRBase accepted", "Considered because ten plans used it.", "candidate, not adopted", "Bowtie2 (Langmead and Salzberg 2012)"),
 "C": ("HiCExplorer accepted, with BWA or Bowtie2", "HiCExplorer builds, corrects and analyses contact matrices and is an established alternative to pairtools with cooler.", "adds an established alternative", "HiCExplorer (Ramirez et al. 2018)"),
 "D": ("ichorCNA/HMMcopy, WisecondorX or DNAcopy accepted", "These are established methods for copy-number analysis of low-pass and cell-free DNA sequencing.", "adds an established alternative", "ichorCNA (Adalsteinsson et al. 2017); WisecondorX (Raman et al. 2019); DNAcopy (Olshen et al. 2004)"),
 "E": ("csaw, or DESeq2/edgeR on consensus-peak counts, accepted", "Differential binding is commonly tested by counting reads in windows or consensus peaks and applying a count model; DiffBind itself wraps DESeq2 and edgeR.", "adds an established alternative", "csaw (Lun and Smyth 2016); DESeq2 (Love et al. 2014); edgeR (Robinson et al. 2010)"),
 "F1": ("Picard made optional; any read trimmer accepted", "samtools markdup removes duplicates as Picard MarkDuplicates does, and the prompt does not name a trimmer.", "removes a requirement the prompt does not make", "samtools (Danecek et al. 2021)"),
 "F2": ("BWA accepted as the aligner", "BWA-MEM is in common use for ATAC-seq alongside Bowtie2; the pre-specified rubric forbade it.", "adds an established alternative", "BWA-MEM (Li 2013)"),
 "G": ("Contiguity statistics from gfatools, seqkit or assembly-stats accepted alongside BUSCO", "The prompt asks for contiguity and completeness. Contiguity statistics such as N50 do not require QUAST.", "removes a requirement the prompt does not make", "SeqKit (Shen et al. 2016); BUSCO (Manni et al. 2021)"),
 "H1": ("STAR --quantMode GeneCounts accepted", "STAR produces per-gene read counts directly, so a separate counting tool is not needed.", "adds an established alternative", "STAR (Dobin et al. 2013)"),
 "H2": ("MultiQC not required", "The prompts ask for alignment and gene-level counts and do not ask for a quality-control report.", "removes a requirement the prompt does not make", ""),
 "I": ("DADA2 without MultiQC accepted", "The prompt asks for amplicon sequence variants and taxonomy and does not ask for a quality-control report.", "removes a requirement the prompt does not make", "DADA2 (Callahan et al. 2016)"),
 "J": ("Kraken2 without Bracken accepted", "Considered because seven plans used it.", "candidate, not adopted", "Kraken2 (Wood et al. 2019); Bracken (Lu et al. 2017)"),
 "K": ("wget removed from the forbidden tools on the 64 prompts that listed it", "The ban encoded a convention of FlowAgent's own planner, which is told to use curl because wget is absent on macOS. Systems that were not given that instruction use wget legitimately, so the rule scored a house convention and not correctness.", "removes a rule that encoded a convention of our own planner", ""),
}


def tools_line(cmd: str) -> str:
    return " ".join((cmd or "").split())[:170]


def main():
    with open(HERE / "corpus/prompts.yaml", encoding="utf-8") as fh: base = {p["id"]: p for p in yaml.safe_load(fh)["prompts"]}
    with open(R / "figures_input/planning/2026-12-06T00-00-00/results.json", encoding="utf-8") as fh: rows = json.load(fh)
    key = lambda r: (r["model"], r["input_id"], r["replicate"])
    def passes(P, subset):
        return {key(r): (not r.get("error")) and bool(score_plan(r["plan"], P[r["input_id"]])["overall_pass"]) for r in subset}
    b_all = passes(base, rows); byk = {key(r): r for r in rows}
    out = []; allP = copy.deepcopy(base); per_plan = collections.defaultdict(list)
    for name, fn in CHANGES.items():
        rid = name.split()[0]; P = copy.deepcopy(base); fn(P)
        changed = [pid for pid in base if P[pid] != base[pid]]
        sub = [r for r in rows if r["input_id"] in changed]
        a = passes(P, sub); gained = sorted(k for k in a if a[k] and not b_all[k]); lost = [k for k in a if b_all[k] and not a[k]]
        adopted = rid not in NOT_ADOPTED
        if adopted: fn(allP)
        for k in gained: per_plan[k].append(rid)
        ex = None
        if gained:
            k = min(gained, key=lambda k: (len(byk[k]["plan"].get("steps") or []), k))
            ex = {"model": k[0], "prompt": k[1], "replicate": k[2], "commands": [tools_line(s.get("command")) for s in byk[k]["plan"].get("steps") or [] if (s.get("command") or "").strip()]}
        prompts = changed if rid != "K" else []
        entry = {"id": rid, "label": name, "revision": META[rid][0], "reasoning": META[rid][1], "kind": META[rid][2], "method_refs": META[rid][3],
                 "adopted": adopted, "not_adopted_reason": NOT_ADOPTED.get(rid, ""), "n_prompts_changed": len(changed),
                 "plans_newly_passing": len(gained), "plans_newly_failing": len(lost), "models_affected": len({k[0] for k in gained}),
                 "prompts": [{"id": pid, "text": " ".join(base[pid]["prompt"].split()), "tier": base[pid].get("tier"),
                              "prespecified_sets": base[pid].get("acceptable_tool_sets"), "prespecified_tools": base[pid].get("expected_tools"),
                              "prespecified_forbidden": base[pid].get("forbidden_tools"), "revised_sets": P[pid].get("acceptable_tool_sets"), "revised_forbidden": P[pid].get("forbidden_tools"),
                              "n_plans": sum(1 for r in sub if r["input_id"] == pid), "pass_before": sum(b_all[key(r)] for r in sub if r["input_id"] == pid), "pass_after": sum(a[key(r)] for r in sub if r["input_id"] == pid)}
                             for pid in prompts],
                 "example": ex}
        if rid == "K":
            byp = collections.Counter(k[1] for k in gained); entry["k_by_prompt"] = byp.most_common(8); entry["k_tiers"] = dict(collections.Counter(base[k[1]].get("tier") for k in gained))
        out.append(entry); print(f"{rid:3} prompts {len(changed):2d}  newly passing {len(gained):3d}  newly failing {len(lost)}  models {entry['models_affected']:2d}  adopted {adopted}")
    a_all = passes(allP, rows)
    gained = sorted(k for k in a_all if a_all[k] and not b_all[k]); lost = [k for k in a_all if b_all[k] and not a_all[k]]
    print("all adopted revisions together: newly passing", len(gained), "newly failing", len(lost))
    OUT.mkdir(exist_ok=True)
    with open(OUT / "Supplementary_Data_1_rubric_revisions.json", "w", encoding="utf-8") as fh:
        json.dump({"revisions": out, "combined_newly_passing": len(gained), "combined_newly_failing": len(lost), "n_plans": len(rows), "n_models": len({r['model'] for r in rows})},
                  fh, indent=1)
    with open(OUT / "Supplementary_Data_2_rescored_plans.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t"); w.writerow(["model", "prompt", "replicate", "tier", "pass_prespecified", "pass_revised", "revisions_that_alone_change_the_score", "n_steps", "leading_tools"])
        for k in gained:
            steps = byk[k]["plan"].get("steps") or []
            tools = [((s.get("command") or "").strip().split() or [""])[0] for s in steps]
            w.writerow([k[0], k[1], k[2], "tool inference" if base[k[1]].get("tier") == "inference" else "explicit tool", "no", "yes", ",".join(per_plan.get(k, [])) or "combination", len(steps), " ".join(dict.fromkeys(t for t in tools if t))])
    print("wrote", OUT / "Supplementary_Data_1_rubric_revisions.json", "and Supplementary_Data_2_rescored_plans.tsv")


if __name__ == "__main__":
    main()
