"""Print the README results section from the measured files in results/.
Usage: python3 scripts/results_table.py   (paste the output into README.md)"""
import json
from pathlib import Path

R = Path(__file__).resolve().parent.parent / "results"


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


base, tuned, train, agent = (load(n) for n in
                             ("base.summary.json", "tuned.summary.json", "training.json", "agent_tasks.json"))
rows = [("Overall", "overall"), ("Mobile, text", "mobile_text"), ("Mobile, icon", "mobile_icon"),
        ("Desktop, text", "desktop_text"), ("Desktop, icon", "desktop_icon"),
        ("Web, text", "web_text"), ("Web, icon", "web_icon")]


def cell(s, key):
    a = s and s["accuracy"].get(key)
    return f"{a['accuracy']:.1f}% ({a['correct']}/{a['n']})" if a else "–"


print("ScreenSpot-v2, share of clicks inside the target box, both models at "
      f"{(tuned or base)['image_edge']} px:\n")
print("| Split | Base model | Fine-tuned |\n|---|---|---|")
for label, key in rows:
    print(f"| {label} | {cell(base, key)} | {cell(tuned, key)} |")
if base and tuned:
    print(f"\nAnswers in the click format: base {base['parse_rate']}%, fine-tuned {tuned['parse_rate']}%. "
          f"Median time per answer on the GPU: base {base['median_ms']} ms, fine-tuned {tuned['median_ms']} ms.")
if train:
    b = train["best_checkpoint"]
    print(f"\nTraining: {train['updates']:,} weight updates over {train['screenshots_seen']:,} screenshots, "
          f"{train['hours']:.2f} h on an {train['gpu']}, peak {train['peak_vram_mb'] / 1024:.1f} GB. "
          f"Chosen checkpoint (update {b['update']}): {100 * b['within_0.05']:.1f}% of held-out validation "
          f"clicks within 5% of the target.")
if agent:
    print(f"\nBrowser agent on the demo site (fixed steps, only the clicking is done by the model): "
          f"{agent['passed']} of {agent['runs']} runs passed "
          f"({agent['tasks']} tasks x {agent['repeats']} repeats).")
