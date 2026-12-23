"""Fine-tune the model to answer "where do I click?" with LoRA adapters.

What happens in one training step
1. Take a screenshot and a few (instruction -> click) pairs for it.
2. Write them as a chat: user asks, assistant answers ``click(x=..., y=...)``.
3. The model predicts every next token. The loss is counted ONLY on the assistant's
   answers, so the model is graded on the coordinates and not on repeating the question.
4. Backpropagate into the small LoRA matrices. The original weights never change.

The GPU is shared with other work on this laptop, so a run can be done in pieces:
``--chunk-hours 1`` stops cleanly after an hour and saves its position; the same command
with ``--resume`` continues from there (same data order, same learning-rate schedule).

Run:  python -m screenagent.train --run first --epochs 1 --chunk-hours 1 [--resume]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .actions import build_prompt, format_click
from .evaluate import read_jsonl, score_val
from .model import Loaded, load
from .paths import PROCESSED, RUNS

# LoRA goes on the attention and feed-forward layers of the language model and on the
# attention layers of the vision encoder. Grounding needs the vision side to adapt too:
# the base model was never asked to report positions.
_LAYERS = r"(q_proj|k_proj|v_proj|o_proj|out_proj|gate_proj|up_proj|down_proj)"
_CONNECTOR = r".*connector.*\.proj"  # the layer that maps image features into the language model
LORA_SCOPES = {
    "all": rf"(.*\.{_LAYERS}|{_CONNECTOR})",               # language model + vision encoder + connector
    "text": rf"(.*text_model.*\.{_LAYERS}|{_CONNECTOR})",  # vision encoder stays frozen
}


class ClickData(Dataset):
    """One item = one screenshot with up to `turns` instruction/click pairs."""

    def __init__(self, rows: list[dict], turns: int, seed: int = 0):
        self.rows, self.turns, self.rng = rows, turns, random.Random(seed)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        img = Image.open(PROCESSED / r["image"]).convert("RGB")
        targets = self.rng.sample(r["targets"], min(self.turns, len(r["targets"])))
        return {"image": img, "targets": targets}


def build_messages(targets: list[dict]) -> list[dict]:
    """The screenshot is attached once, to the first question."""
    messages = []
    for k, t in enumerate(targets):
        content = [{"type": "text", "text": build_prompt(t["instruction"])}]
        if k == 0:
            content.insert(0, {"type": "image"})
        messages.append({"role": "user", "content": content})
        messages.append({"role": "assistant",
                         "content": [{"type": "text", "text": format_click(t["x"], t["y"])}]})
    return messages


class Collator:
    """Turns items into tensors and builds the labels (answers only)."""

    def __init__(self, processor):
        self.p = processor
        tok = processor.tokenizer
        self.assistant_ids = tok("Assistant:", add_special_tokens=False)["input_ids"]
        self.end_id = tok.convert_tokens_to_ids("<end_of_utterance>")
        self.pad_id = tok.pad_token_id

    def answer_mask(self, ids: list[int]) -> list[bool]:
        """True for the tokens after each 'Assistant:' up to and including the end marker."""
        mask, n, k = [False] * len(ids), len(self.assistant_ids), 0
        while k < len(ids):
            if ids[k:k + n] == self.assistant_ids:
                j = k + n
                while j < len(ids):
                    mask[j] = True
                    if ids[j] == self.end_id:
                        break
                    j += 1
                k = j
            k += 1
        return mask

    def __call__(self, items: list[dict]) -> dict:
        texts = [self.p.apply_chat_template(build_messages(it["targets"]), add_generation_prompt=False)
                 for it in items]
        batch = self.p(text=texts, images=[[it["image"]] for it in items],
                       return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()
        for row in range(labels.shape[0]):
            keep = torch.tensor(self.answer_mask(batch["input_ids"][row].tolist()))
            labels[row, ~keep] = -100
        labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


def add_lora(model, rank: int, four_bit: bool, scope: str = "all"):
    if four_bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    cfg = LoraConfig(r=rank, lora_alpha=2 * rank, lora_dropout=0.05, target_modules=LORA_SCOPES[scope],
                     init_lora_weights="gaussian")
    # Everything that is trained is a LoRA adapter, so saving the adapter saves all of it.
    return get_peft_model(model, cfg)


class ResumableOrder(torch.utils.data.Sampler):
    """Visits every screenshot once per epoch in a shuffled order that depends only on
    (seed, epoch), and can start in the middle. That makes a stopped run continue with
    exactly the screenshots it had not seen yet."""

    def __init__(self, n: int, seed: int, start: int):
        self.n, self.seed, self.start = n, seed, start

    def __iter__(self):
        pos = self.start
        while True:
            epoch, offset = divmod(pos, self.n)
            order = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed + epoch)).tolist()
            for i in order[offset:]:
                yield i
                pos += 1


def cosine_lr(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="name of the folder under runs/")
    ap.add_argument("--model", default="500m")
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--image-edge", type=int, default=None)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--scope", choices=["all", "text"], default="all", help="where LoRA is attached")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8, help="steps to add up before one weight update")
    ap.add_argument("--turns", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--chunk-hours", type=float, default=None,
                    help="stop cleanly after this much time; continue later with --resume")
    ap.add_argument("--resume", action="store_true", help="continue a stopped run")
    ap.add_argument("--eval-every", type=int, default=400, help="in weight updates")
    ap.add_argument("--val-items", type=int, default=150)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--grad-checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    run_dir = RUNS / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    state_path = run_dir / "state.json"
    state = {"update": 0, "micro": 0, "seconds": 0.0, "best": -1.0, "chunks": 0, "peak_vram_mb": 0}
    if args.resume and state_path.exists():
        state = json.loads(state_path.read_text())
        if (run_dir / "done.json").exists():
            print("this run is already finished", flush=True)
            return
    else:
        (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    loaded = load(args.model, four_bit=args.four_bit, image_edge=args.image_edge)
    if state["update"] > 0:
        # Continue from the adapter saved at the end of the previous piece.
        from peft import PeftModel
        if args.four_bit:
            loaded.model = prepare_model_for_kbit_training(loaded.model, use_gradient_checkpointing=True)
        model = PeftModel.from_pretrained(loaded.model, run_dir / "last", is_trainable=True)
    else:
        model = add_lora(loaded.model, args.rank, args.four_bit, args.scope)
    if args.grad_checkpoint and not args.four_bit:
        model.gradient_checkpointing_enable()
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"trainable parameters: {n_train / 1e6:.1f}M of {n_all / 1e6:.0f}M "
          f"({100 * n_train / n_all:.2f}%)", flush=True)

    rows = read_jsonl(PROCESSED / "train.jsonl")
    if args.max_train:
        rows = rows[: args.max_train]
    data = ClickData(rows, args.turns, args.seed + state["chunks"])
    order = ResumableOrder(len(rows), args.seed, state["micro"] * args.batch)
    loader = DataLoader(data, batch_size=args.batch, sampler=order, num_workers=2,
                        collate_fn=Collator(loaded.processor), drop_last=True)
    total_updates = int(len(rows) / args.batch * args.epochs / args.accum)
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))
    opt_path = run_dir / "optimizer.pt"
    if state["update"] > 0 and opt_path.exists():
        # Keep AdamW's running averages across pieces, so a resume does not restart cold.
        opt.load_state_dict(torch.load(opt_path, map_location="cuda"))

    log = open(run_dir / "log.jsonl", "a")
    evals = open(run_dir / "evals.jsonl", "a")
    best, update, micro = state["best"], state["update"], state["micro"]
    t0, loss_sum, before = time.time(), 0.0, state["seconds"]
    hours = lambda: (before + time.time() - t0) / 3600  # training time over all pieces
    torch.cuda.reset_peak_memory_stats()
    eval_view = Loaded(model, loaded.processor, loaded.name, loaded.image_edge)

    def checkpoint_and_eval() -> None:
        nonlocal best
        model.eval()
        s = score_val(eval_view, args.val_items)
        model.train()
        s.update({"update": update, "hours": round(hours(), 3)})
        evals.write(json.dumps(s) + "\n")
        evals.flush()
        model.save_pretrained(run_dir / "last")
        # Checkpoint choice uses validation screenshots only, never the benchmark.
        if s["within_0.05"] > best:
            best = s["within_0.05"]
            model.save_pretrained(run_dir / "best")
            (run_dir / "best.json").write_text(json.dumps(s, indent=2))
        print("eval", json.dumps(s), flush=True)

    def save_state() -> None:
        model.save_pretrained(run_dir / "last")
        torch.save(opt.state_dict(), opt_path)
        state.update(update=update, micro=micro, seconds=before + time.time() - t0, best=best,
                     chunks=state["chunks"] + 1,
                     peak_vram_mb=max(state["peak_vram_mb"], round(torch.cuda.max_memory_allocated() / 2**20)))
        state_path.write_text(json.dumps(state, indent=2))

    done = finished = update >= total_updates
    while not done:
        for batch in loader:
            batch = {k: v.to("cuda") for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch).loss
            (loss / args.accum).backward()
            loss_sum += loss.item()
            micro += 1
            if micro % args.accum:
                continue
            lr = cosine_lr(update, total_updates, max(20, total_updates // 30), args.lr)
            for g in opt.param_groups:
                g["lr"] = lr
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            update += 1
            if update % 10 == 0:
                rec = {"update": update, "loss": round(loss_sum / (10 * args.accum), 4), "lr": lr,
                       "hours": round(hours(), 4),
                       "screenshots": micro * args.batch,
                       "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 2**20)}
                loss_sum = 0.0
                log.write(json.dumps(rec) + "\n")
                log.flush()
                if update % 50 == 0:
                    print(json.dumps(rec), flush=True)
            if update % args.eval_every == 0:
                checkpoint_and_eval()
            finished = update >= total_updates
            out_of_time = args.chunk_hours and (time.time() - t0) / 3600 >= args.chunk_hours
            if finished or out_of_time:
                done = True
                break
    if finished and update % args.eval_every:
        checkpoint_and_eval()
    save_state()
    if not finished:
        print(f"paused at update {update} of {total_updates}; run again with --resume", flush=True)
        return
    (run_dir / "done.json").write_text(json.dumps({
        "updates": update, "screenshots_seen": micro * args.batch,
        "hours": round(hours(), 3), "best_within_0.05": best,
        "peak_vram_mb": state["peak_vram_mb"], "pieces": state["chunks"],
        "trainable_params": n_train}, indent=2))
    print("finished", flush=True)


if __name__ == "__main__":
    main()
