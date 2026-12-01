"""The tracks pilot's tables (docs/decode/tracks-plan.md): every arm's scores gathered from the job folders.

    python collect.py DIR       DIR holding <job>/{trk_*.json, trk2_*.json, movie.json, pairs_*.json}

Prints markdown: the standard score on the static and moving sets, the tracks scorer by state, pairs and
association, the movie test's links, and the static pair rule.
"""
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])


def load(job, name):
    f = root / job / name
    return json.loads(f.read_text()) if f.exists() else None


def fmt(v, d=3):
    return "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))


jobs = sorted(p.name for p in root.iterdir() if p.is_dir())
for two_d in (False, True):
    sets = ("B7g", "M7g", "X7g") if two_d else ("B7", "M7", "X7")
    js = [j for j in jobs if (j.endswith(("g_s0", "g_s1", "g_s2")) == two_d) and any(
        load(j, f"trk_{s}.json") or load(j, f"trk2_{s}.json") for s in sets)]
    if not js:
        continue
    print(f"\n### {'2D (Gaussian PSF)' if two_d else '3D (astigmatic)'}\n")
    print("| job | " + " | ".join(f"{s} J / lat / mod" for s in sets) + " |")
    print("|---" * (len(sets) + 1) + "|")
    for j in js:
        cells = []
        for s in sets:
            r = load(j, f"trk_{s}.json")
            cells.append("-" if r is None else f"{r['jaccard']:.3f} / {r['rmse_lat_nm']:.1f} / {r['pixel_mod']:.3f}")
        print(f"| {j} | " + " | ".join(cells) + " |")
    mv = sets[1:]
    print("\n| job | set | recall still blink / tracked / walk / diff | lat RMSE still / walk / diff | "
          "pairs both 0-100 / 100-200 / 200-300 | assoc all / moving / pairs | offset RMSE moving / still | state acc |")
    print("|---|---|---|---|---|---|---|---|")
    for j in js:
        for s in mv:
            r = load(j, f"trk2_{s}.json")
            if r is None:
                continue
            print(f"| {j} | {s} | {fmt(r['recall_still_blink'],2)} / {fmt(r['recall_still_tracked'],2)} / "
                  f"{fmt(r['recall_walking'],2)} / {fmt(r['recall_diffusing'],2)} | "
                  f"{fmt(r['rmse_lat_still_tracked'],1)} / {fmt(r['rmse_lat_walking'],1)} / {fmt(r['rmse_lat_diffusing'],1)} | "
                  f"{fmt(r['pairs_both_0_100'],2)} / {fmt(r['pairs_both_100_200'],2)} / {fmt(r['pairs_both_200_300'],2)} | "
                  f"{fmt(r['assoc_all'],3)} / {fmt(r['assoc_moving'],3)} / {fmt(r['assoc_pairs'],3)} | "
                  f"{fmt(r.get('offset_rmse_nm_moving'),1)} / {fmt(r.get('offset_rmse_nm_still'),1)} | "
                  f"{fmt(r.get('state_accuracy'),3)} |")
    print("\n| job | movie J | nearest 2.5 px: P / R (enc. P / R) | nearest 0.75 px | offsets | sigma-gated offsets |")
    print("|---|---|---|---|---|---|")
    for j in js:
        r = load(j, "movie.json")
        if r is None:
            continue
        cell = lambda m: (f"{m['link_precision']:.3f} / {m['link_recall']:.3f} ({m['encounter_precision']:.3f} / "
                          f"{m['encounter_recall']:.3f})") if m else "-"
        print(f"| {j} | {r['jaccard']:.3f} | {cell(r.get('nearest'))} | {cell(r.get('nearest@0.75'))} | "
              f"{cell(r.get('offsets'))} | {cell(r.get('gated'))} |")
    pj = [j for j in js if load(j, f"pairs_{sets[0]}.json")]
    if pj:
        print(f"\n| job | static pairs on {sets[0]}: both 0-100 / 100-200 / 200-300 | singles split | pixel_mod |")
        print("|---|---|---|---|")
        for j in pj:
            r = load(j, f"pairs_{sets[0]}.json")
            pb = r["pairs_both"]
            print(f"| {j} | {pb['0-100']['all']:.3f} / {pb['100-200']['all']:.3f} / {pb['200-300']['all']:.3f} | "
                  f"{r['singles_split']:.4f} | {r['pixel_mod']:.3f} |")
