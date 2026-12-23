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

`OS-Copilot/ScreenSpot` (v1) does not exist as a public Hugging Face dataset (the API
answers with an authentication error), so the v1 check used the SeeClick repository.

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
e-mail-like strings are `maya@example.com` (a demo task) and two raw base-model answers
in `results/base.predictions.jsonl` that the model made up. The release archive holds
only the adapter, its config and the training logs; its base model reference is the
Hugging Face id, not a local path. No history rewrite was needed.
