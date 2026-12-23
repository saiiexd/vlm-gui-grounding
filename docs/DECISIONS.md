# Decisions

Short record of choices made while finishing the project, newest last.

## 23 Dec 2026: licences

Checked on 23 Dec 2026 (Hugging Face API `cardData.license`, dataset cards, GitHub licence API):

| Item | Finding | Source |
|---|---|---|
| SmolVLM2-500M-Video-Instruct | Apache-2.0 | https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct |
| ScreenSpot-v2, original | Apache-2.0 | https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2 |
| ScreenSpot-v2, copy the scripts download | no licence field; card says "adapted from the original version of ScreenSpot-v2 at OS-Copilot/ScreenSpot-v2" | https://huggingface.co/datasets/HongxinLi/ScreenSpot_v2 |
| ScreenSpot (v1) / SeeClick | Apache-2.0 (code repository licence) | https://github.com/njucckevin/SeeClick/blob/main/LICENSE |
| AGUVIS stage 1, original | Apache-2.0 | https://huggingface.co/datasets/xlangai/aguvis-stage1 |
| AGUVIS stage 1, copy the scripts download | no licence field on the card | https://huggingface.co/datasets/smolagents/aguvis-stage-1 |

`OS-Copilot/ScreenSpot` (v1) is not publicly readable on Hugging Face (the API answers
with an authentication error), so the v1 check used the SeeClick repository.

Own check: the 1,272 (file name, instruction) pairs in `data/processed/screenspot_v2.jsonl`
are the same as the three annotation files of the Apache-2.0 original, so the copy
used here is the same benchmark.

Decisions:
- Code is MIT.
- The adapter is shared under Apache-2.0, the licence of its base model.
- Benchmark screenshots may be shown (README images, online demo) in reduced size with
  the source and licence named. Reason: the original dataset is Apache-2.0, which allows
  redistribution with attribution. Open point: the screenshots show third-party apps and
  websites, which a dataset licence cannot clear. This is normal practice for research
  demos, but it is the owner's call.
- No training data is redistributed.

## 23 Dec 2026: GPU lock name

The scripts' default lock file is now `/tmp/screenagent-gpu.lock` (`GPU_LOCK` still
overrides). The old default named an unrelated local project.

## 23 Dec 2026: pre-public scan

All tracked files and every commit were searched for personal paths, secrets, e-mail
addresses and tool attribution. Nothing was found besides the lock name above. The only
e-mail-like strings are `maya@example.com` and `name@company.com` (the demo site) and
raw base-model answers in `results/base.predictions.jsonl` that the model made up
(`gog@gmail.com`). The release archive holds
only the adapter, its config and the training logs; its base model reference is the
Hugging Face id, not a local path. No history rewrite was needed.

## 23 Dec 2026: online demo (GitHub Pages)

- The online demo is the same interface in a static mode (`data-mode="static"` on the
  page): it reads exported JSON instead of the API. No second interface to maintain.
- `site/` is made locally by `scripts/export_static.py` and committed, because the
  export needs `data/processed` and `runs/`, which are not in git. The workflow only
  joins `web/` and `site/` and deploys.
- All 727 benchmark screenshots are included at 360 px and 1200 px wide (WebP, about
  35 MB together), so the Benchmark page hides nothing. Full-size files are not hosted.
- Playground shows recorded answers for 9 benchmark items picked by a fixed rule
  (every 97th wide item), hits and misses alike. It does not pretend to run a model.
- Agent replays one recorded run per task. The export refuses to write a recording
  whose clicks or outcome differ from `results/agent_tasks.json`; all 5 matched.
- Small-screen layout fixes (page no longer wider than the screen) apply to the local
  app too.

## 23 Dec 2026: project name

- The project is now called "VLM GUI Grounding" (subtitle: "LoRA fine-tuning
  SmolVLM2-500M to predict screenshot clicks"), and the repository is
  `saiiexd/vlm-gui-grounding`. The name says what the work is: grounding with a
  vision-language model. The agent is one part of it.
- GitHub redirects the old repository address. The online demo lives only at
  https://saiiexd.github.io/vlm-gui-grounding/.
- The Python package stays `screenagent`, and the module commands, the release file name
  `screen-agent-adapter-first.tar.gz` and local folder names stay as they are. Renaming
  them would be churn with no benefit and would break the tested quick start.

## 23 Dec 2026: first deploy had no data files

The first two Pages deploys served the interface and screenshots but no `data/*.json`:
the ignore rule `data/` also matched `site/data/`, so those files were never committed.
The rule is now `/data/` (top-level folder only), and `scripts/build_site.sh` stops with
an error when a data file is missing, so a build like that can no longer deploy.
