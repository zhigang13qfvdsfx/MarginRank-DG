"""Development-only nested sensitivity after removing two redundant accessions.

Run with experiment 36 and the released transsurv-pdac code available. This
script reads prepared v4 development inputs and writes only aggregate metrics.
"""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

def load_v4(experiment):
    spec = importlib.util.spec_from_file_location("v4_sensitivity_module", experiment)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module

def score_candidate(v4, candidate, train, test, domains, z_table, split_cache):
    scores, _ = v4.fit_candidate(candidate, train, test, domains, z_table, split_cache)
    time = np.concatenate([domains[name].time for name in train])
    event = np.concatenate([domains[name].event for name in train])
    held = domains[test]
    return {
        "candidate": candidate.name,
        "harrell_c": v4.harrell_c(held.time, held.event, scores),
        "uno_c": v4.uno_c(time, event, held.time, held.event, scores),
    }

def main():
    if len(sys.argv) != 4:
        raise SystemExit("Usage: python script.py V4_ANALYSIS_SCRIPT PREPARED_DATA_DIR OUTPUT_DIR")
    experiment, data, out = map(Path, sys.argv[1:])
    out.mkdir(parents=True, exist_ok=True)
    v4 = load_v4(experiment)
    v4.DATA = data
    domains, genes = v4.load_domains()
    assert len(genes) == 11681
    omitted = {"GSE62452": "GSE183795", "GSE85916": "E-MTAB-6134"}
    for a, b in omitted.items():
        left, right = domains[a], domains[b]
        def normalize(frame):
            x = frame.to_numpy(dtype=np.float64, copy=True)
            x -= x.mean(axis=1, keepdims=True)
            return x / np.linalg.norm(x, axis=1, keepdims=True)
        corr = normalize(left.x) @ normalize(right.x).T
        nearest = np.argmax(corr, axis=1)
        similarity = corr[np.arange(len(nearest)), nearest]
        time_equal = np.abs(left.time - right.time[nearest]) < 0.005
        event_equal = left.event == right.event[nearest]
        match = dict(earlier=a, expanded=b, earlier_n=len(left.time),
                     unique_rank_neighbours=int(len(set(nearest))),
                     concordant_time_and_event=int(np.sum(time_equal & event_equal)),
                     rank_correlation_min=float(min(similarity)),
                     rank_correlation_median=float(np.median(similarity)),
                     rank_correlation_max=float(max(similarity)),
                     next_best_correlation_max=float(np.sort(corr, axis=1)[:,-2].max()),
                     mutual_nearest=int(np.sum(np.argmax(corr,axis=0)[nearest]==np.arange(len(nearest)))))
        print(f"Source-match audit {match}", flush=True)
        (out / f"match_{a}.json").write_text(json.dumps(match, indent=2), encoding="utf-8")
    v4.PRIMARY = [name for name in v4.PRIMARY if name not in omitted]
    keep = {name: domains[name] for name in [*v4.PRIMARY, v4.AUXILIARY]}
    z_table = v4.precompute_domain_z(keep, genes)
    candidates = {x.name: x for x in v4.CANDIDATES}
    chosen_arch = candidates["anchor_g40_p0__pooled_ridge_a1__aux"]
    domain_names = list(v4.PRIMARY)
    assert len(domain_names) == 8 and len(candidates) == 56
    outer_rows = []
    inner_rows = []
    for outer in domain_names:
        train = [x for x in domain_names if x != outer]
        metrics = []
        for inner in train:
            subtrain = [x for x in train if x != inner]
            split_cache = {}
            for candidate in candidates.values():
                metrics.append({"outer": outer, "inner": inner, **score_candidate(v4, candidate, subtrain, inner, keep, z_table, split_cache)})
        ranked = v4.selection_ranking(metrics, expected_folds=len(train))
        assert len(ranked) == len(candidates), len(ranked)
        chosen = candidates[ranked.iloc[0]["candidate"]]
        outer_row = score_candidate(v4, chosen, train, outer, keep, z_table, {})
        fixed = score_candidate(v4, chosen_arch, train, outer, keep, z_table, {})
        outer_rows.append({"cohort": outer, "n": len(keep[outer].time),
                           "events": int(keep[outer].event.sum()),
                           **outer_row, "fixed_harrell": fixed["harrell_c"], "fixed_uno": fixed["uno_c"]})
        inner_rows.extend(metrics)
        pd.DataFrame(outer_rows).to_csv(out / "overlap_sensitivity_outer.csv", index=False)
        print("Completed", outer, f"nested Uno {outer_row['uno_c']:.5f}, selected {chosen.name}, fixed Uno {fixed['uno_c']:.5f}", flush=True)
    frame = pd.DataFrame(outer_rows)
    assert frame["n"].sum() == 1037 and frame["events"].sum() == 662
    print(frame[["harrell_c","uno_c","fixed_uno"]].agg(["mean","min","max"]).to_string(), flush=True)

if __name__ == "__main__":
    main()
