"""Build and score the E574 blinded human precision review HTML packet.

E574 requires a blinded human precision check on a random sample of kept and
dropped FCOS mitosis candidates before Stage 2 fitting.

Usage:
  # 1. Build blinded offline single-file HTML from Stage 1 shard review folders
  uv run python -m scripts.ml.build_e574_precision_review_html build \\
      --review-dirs /path/to/shard-00/review_packet ... \\
      --output outputs/e574-blinded-review.html \\
      --key-out outputs/e574-review-key.private.json \\
      --per-bucket 50

  # 2. Score exported rater JSON against the private key
  uv run python -m scripts.ml.build_e574_precision_review_html score \\
      --ratings rater_export.json \\
      --key outputs/e574-review-key.private.json
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import math
from pathlib import Path

from scipy.stats import fisher_exact


BUCKETS = (
    "kept_all",
    "dropped_epithelium_only",
    "dropped_dust_or_contour",
    "dropped_residual",
)


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    if total <= 0:
        return [0.0, 0.0]
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return [max(0.0, center - half), min(1.0, center + half)]


def load_review_items(review_dirs: list[Path]) -> list[dict]:
    items = []
    seen = set()
    for rdir in review_dirs:
        key_file = rdir / "review_key.private.jsonl"
        if not key_file.is_file():
            continue
        for line in key_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            code = rec["code"]
            crop = rdir / "crops" / f"{code}.png"
            if code in seen or not crop.is_file():
                continue
            seen.add(code)
            rec["crop_path"] = str(crop)
            items.append(rec)
    return items


def select_blinded_sample(
    items: list[dict], per_bucket: int = 50, seed: str = "e574-blinded-20261211"
) -> list[dict]:
    """Select up to ``per_bucket`` candidates per bucket, then shuffle blindly by hash."""
    chosen: list[dict] = []
    for bucket in BUCKETS:
        pool = [it for it in items if it["bucket"] == bucket]
        pool.sort(
            key=lambda it: hashlib.sha256(f"{seed}:pick:{it['code']}".encode()).hexdigest()
        )
        chosen.extend(pool[:per_bucket])
    # Assign opaque display order independent of bucket or slide_id
    chosen.sort(
        key=lambda it: hashlib.sha256(f"{seed}:order:{it['code']}".encode()).hexdigest()
    )
    return chosen


def render_html(selected: list[dict]) -> str:
    """Render a self-contained, fully blinded HTML precision review tool.

    No bucket names, filter flags, slide IDs, or detector scores appear anywhere
    in the rendered HTML.
    """
    cards = []
    for idx, item in enumerate(selected, start=1):
        png_b64 = base64.b64encode(Path(item["crop_path"]).read_bytes()).decode("ascii")
        code = html.escape(item["code"])
        cards.append(
            f"""
            <div class="card" data-code="{code}">
              <div class="meta">#{idx:03d} &middot; <code>{code}</code></div>
              <div class="img-wrap">
                <img src="data:image/png;base64,{png_b64}" alt="Candidate {code}" width="256" height="256" />
                <div class="reticle"></div>
              </div>
              <div class="btns">
                <button type="button" data-val="mitosis" onclick="rate('{code}','mitosis',this)">Mitosis (1)</button>
                <button type="button" data-val="non_mitosis" onclick="rate('{code}','non_mitosis',this)">Not mitosis (2)</button>
                <button type="button" data-val="unsure" onclick="rate('{code}','unsure',this)">Unsure (3)</button>
              </div>
            </div>"""
        )
    cards_html = "\n".join(cards)
    total = len(selected)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>E574 Blinded Mitosis Candidate Precision Review</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 20px; background: #14161a; color: #eceef2; }}
  h1 {{ margin-top: 0; font-size: 1.35rem; }}
  .bar {{ position: sticky; top: 0; z-index: 10; background: #1e222a; padding: 12px 16px; border-radius: 8px; margin-bottom: 18px; display: flex; gap: 16px; align-items: center; flex-wrap: wrap; border: 1px solid #303746; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 16px; }}
  .card {{ background: #1e222a; border: 1px solid #303746; border-radius: 8px; padding: 12px; display: flex; flex-direction: column; align-items: center; gap: 10px; }}
  .card.done {{ border-color: #3f7d58; }}
  .meta {{ font-size: 0.85rem; color: #aab2c0; width: 100%; display: flex; justify-content: space-between; }}
  .img-wrap {{ position: relative; width: 256px; height: 256px; border: 1px solid #444d5e; }}
  .img-wrap img {{ display: block; image-rendering: pixelated; }}
  .reticle {{ position: absolute; left: 98px; top: 98px; width: 60px; height: 60px; border: 1px dashed rgba(255,230,0,0.8); pointer-events: none; box-sizing: border-box; }}
  .btns {{ display: flex; gap: 6px; width: 100%; }}
  button {{ flex: 1; padding: 7px 6px; border-radius: 5px; border: 1px solid #444d5e; background: #2a303c; color: #eceef2; cursor: pointer; font-size: 0.8rem; }}
  button.active[data-val="mitosis"] {{ background: #266a42; border-color: #4cc37a; }}
  button.active[data-val="non_mitosis"] {{ background: #7a2929; border-color: #e06666; }}
  button.active[data-val="unsure"] {{ background: #6b5820; border-color: #e0bf55; }}
  .export {{ flex: none; padding: 8px 14px; background: #2c5aa0; border-color: #5b8fe0; font-weight: 600; }}
</style>
</head>
<body>
<h1>E574 Blinded Mitosis Candidate Precision Review</h1>
<div class="bar">
  <span id="progress">Rated: 0 / {total}</span>
  <span>Yellow dashed box marks the centered 30 px L0 ROI (~7.5 &mu;m) inside a 128 px L0 crop.</span>
  <button type="button" class="export" onclick="exportRatings()">Export ratings JSON</button>
</div>
<div class="grid">
{cards_html}
</div>
<script>
const STORAGE_KEY = "e574_blinded_ratings_v1";
const ratings = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{{}}");
function syncUI() {{
  document.querySelectorAll(".card").forEach(card => {{
    const code = card.dataset.code;
    const val = ratings[code];
    card.classList.toggle("done", Boolean(val));
    card.querySelectorAll("button[data-val]").forEach(b => {{
      b.classList.toggle("active", b.dataset.val === val);
    }});
  }});
  document.getElementById("progress").textContent = "Rated: " + Object.keys(ratings).length + " / {total}";
}}
function rate(code, val, btn) {{
  ratings[code] = val;
  localStorage.setItem(STORAGE_KEY, JSON.stringify(ratings));
  syncUI();
}}
function exportRatings() {{
  const blob = new Blob([JSON.stringify({{ratings}}, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "e574-blinded-ratings.json";
  a.click();
}}
syncUI();
</script>
</body>
</html>
"""


def score_ratings(ratings: dict[str, str], key_records: list[dict]) -> dict:
    """Evaluate kept vs dropped human precision with Wilson 95% CIs and Fisher test."""
    by_code = {rec["code"]: rec for rec in key_records}
    per_bucket = {}
    for bucket in BUCKETS:
        b_recs = [r for r in key_records if r["bucket"] == bucket]
        rated = [ratings[r["code"]] for r in b_recs if r["code"] in ratings]
        decided = [v for v in rated if v in ("mitosis", "non_mitosis")]
        tp = sum(v == "mitosis" for v in decided)
        n_dec = len(decided)
        per_bucket[bucket] = {
            "sampled": len(b_recs),
            "rated": len(rated),
            "unsure": sum(v == "unsure" for v in rated),
            "decided": n_dec,
            "mitosis": tp,
            "precision": (tp / n_dec) if n_dec else None,
            "wilson_95_ci": wilson_ci(tp, n_dec) if n_dec else None,
        }

    kept_tp = per_bucket["kept_all"]["mitosis"]
    kept_fp = per_bucket["kept_all"]["decided"] - kept_tp
    drop_tp = sum(per_bucket[b]["mitosis"] for b in BUCKETS if b != "kept_all")
    drop_fp = sum(per_bucket[b]["decided"] - per_bucket[b]["mitosis"] for b in BUCKETS if b != "kept_all")
    all_tp = kept_tp + drop_tp
    all_n = kept_tp + kept_fp + drop_tp + drop_fp
    kept_n = kept_tp + kept_fp
    drop_n = drop_tp + drop_fp

    p_val = None
    if kept_n > 0 and drop_n > 0:
        _, p_val = fisher_exact([[kept_tp, kept_fp], [drop_tp, drop_fp]], alternative="greater")
        p_val = float(p_val)

    kept_prec = (kept_tp / kept_n) if kept_n else None
    drop_prec = (drop_tp / drop_n) if drop_n else None
    unfilt_prec = (all_tp / all_n) if all_n else None
    gate_passes = bool(
        kept_prec is not None
        and drop_prec is not None
        and kept_prec > drop_prec
        and (p_val is not None and p_val < 0.05)
    )
    return {
        "rated_total": sum(code in by_code for code in ratings),
        "per_bucket": per_bucket,
        "kept_precision": kept_prec,
        "kept_wilson_95_ci": wilson_ci(kept_tp, kept_n) if kept_n else None,
        "dropped_precision": drop_prec,
        "dropped_wilson_95_ci": wilson_ci(drop_tp, drop_n) if drop_n else None,
        "pooled_sample_precision": unfilt_prec,
        "fisher_one_sided_p": p_val,
        "precision_gate_passes": gate_passes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_build = sub.add_parser("build")
    p_build.add_argument("--review-dirs", type=Path, nargs="+", required=True)
    p_build.add_argument("--output", type=Path, required=True)
    p_build.add_argument("--key-out", type=Path, required=True)
    p_build.add_argument("--per-bucket", type=int, default=50)

    p_score = sub.add_parser("score")
    p_score.add_argument("--ratings", type=Path, required=True)
    p_score.add_argument("--key", type=Path, required=True)
    args = parser.parse_args()

    if args.cmd == "build":
        items = load_review_items(args.review_dirs)
        selected = select_blinded_sample(items, per_bucket=args.per_bucket)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render_html(selected), encoding="utf-8")
        key_clean = [{k: v for k, v in rec.items() if k != "crop_path"} for rec in selected]
        args.key_out.parent.mkdir(parents=True, exist_ok=True)
        args.key_out.write_text(json.dumps(key_clean, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {len(selected)} blinded crops to {args.output}")
    else:
        ratings_payload = json.loads(args.ratings.read_bytes())
        ratings = ratings_payload.get("ratings", ratings_payload)
        key_records = json.loads(args.key.read_bytes())
        print(json.dumps(score_ratings(ratings, key_records), indent=2))


if __name__ == "__main__":
    main()
