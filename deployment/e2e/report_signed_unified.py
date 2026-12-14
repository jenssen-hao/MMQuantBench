"""Verify recorded generation runs and recompute the per-column median table."""
import argparse
import csv
import json
from pathlib import Path
import statistics

LABELS={"bf16":"native BF16","qig":"QIG","mbq":"MBQ","mquant":"MQuant",
        "masquant_split":"MASQuant-Split","masquant_cmc":"MASQuant-CMC"}
METRICS={"prefill_ms":"prefill_forward_ms","ttft_ms":"ttft_ms","tpot_ms":"tpot_ms",
         "generation_gpu_ms":"generation_gpu_ms","generation_wall_ms":"generation_wall_ms"}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    records=[json.loads(line) for line in a.runs.read_text().splitlines() if line.strip()]
    if not records:raise ValueError("No measurements")
    groups={method:[r for r in records if r["variant"]==method] for method in LABELS}
    expected=None
    for method,rows in groups.items():
        if not rows:raise ValueError(f"Missing {method}")
        keys={(r["sample_id"],r["repeat"]) for r in rows}
        if len(keys)!=len(rows):raise ValueError(f"Duplicate runs for {method}")
        if expected is None:expected=keys
        if keys!=expected:raise ValueError("Methods must use the same samples and repeats")
        for row in rows:
            if row["output_tokens"]!=16 or row["model_forward_calls"]!=16 or row["graph_replay_calls"]!=15 or row["graph_capture_calls"]!=0 or row["fallback"] or row["dispatch_proof"]["fallback"]:
                raise ValueError(f"Invalid generation protocol for {method}")
            if abs((row["generation_gpu_ms"]-row["ttft_ms"])/15-row["tpot_ms"])>1e-8:
                raise ValueError("TPOT does not match the generation measurements")
    result=[]
    for method,rows in groups.items():
        item={"method":LABELS[method],"measurements":len(rows)}
        item.update({name:statistics.median(r[field] for r in rows) for name,field in METRICS.items()})
        item["decode_tokens_per_second"]=statistics.median(r["decode_tokens_per_second"] for r in rows)
        item["peak_allocated_gib"]=statistics.median(r["peak_allocated_bytes"] for r in rows)/2**30
        result.append(item)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    print(json.dumps(result,indent=2))

if __name__=="__main__":main()
