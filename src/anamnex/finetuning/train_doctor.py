#!/usr/bin/env python3
"""
Fine-tuning LoRA di un modello piccolo (default google/gemma-4-E2B-it) come MEDICO dell'arena,
sulle conversazioni di un modello forte preparate da build_doctor_dataset.py.

DATI
    train.jsonl / val.jsonl con "messages" (system = prompt del medico di clinical_sim, poi user/assistant
    alternati esattamente come li vede il medico) e "train_mask" (un booleano per messaggio assistant).
    Ogni conversazione è UN esempio: la loss è calcolata su tutte le azioni del medico con
    train_mask = true (domande, esami, diagnosi finale) e su nient'altro. Le azioni con train_mask
    false (formato non valido, esame non disponibile, richieste ripetute) restano nel contesto.
    I token di ogni azione si trovano renderizzando con il chat template del modello i prefissi della
    conversazione, quindi funziona con qualsiasi template che non riscrive la storia (Gemma 3/4, Qwen...).
    Le conversazioni oltre --max-length token vengono scartate.
    Il thinking di Gemma 4 resta spento (nessun <|think|> nel system prompt), come in clinical_sim.

LOSS
    Logit calcolati solo nelle posizioni delle azioni (logits_to_keep): il vocabolario è di 262k token.

CHECKPOINT E HUGGING FACE (repo privati)
    <hub-repo>-lora   a ogni checkpoint: checkpoints/checkpoint-<step>/ (solo adapter) e
                      last-checkpoint/ (stato completo, per riprendere); storico compresso dopo ogni
                      caricamento. A fine training, nella root, l'adapter migliore (eval_loss minima).
    <hub-repo>        modello completo (adapter fuso) con processor e README. Saltabile con --no-merge.
    Se lo rilanci, riprende dall'ultimo checkpoint locale o, se non c'è, da last-checkpoint su HF.

USO
    hf auth login   # token con permesso di scrittura
    python train_doctor.py --data doctor_sft --hub-repo hx2dx-doctor-gemma-4-e2b --attn sdpa
"""
import argparse
import json
import math
import os
import re
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoTokenizer, Trainer, TrainerCallback, TrainingArguments
from transformers.trainer_utils import get_last_checkpoint

LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
ADAPTER_PATTERNS = ["adapter_model.safetensors", "adapter_config.json", "README.md"]


def load_model(name, **kw):
    """Gemma 4 si carica con AutoModelForMultimodalLM; ripiega sulle altre classi auto."""
    import transformers
    errs = []
    for cls in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"):
        auto = getattr(transformers, cls, None)
        if auto is None:
            continue
        try:
            return auto.from_pretrained(name, **kw)
        except (ValueError, KeyError) as e:
            errs.append(f"{cls}: {e}")
    raise RuntimeError("Impossibile caricare il modello:\n" + "\n".join(errs))


def lora_targets(model):
    """Proiezioni lineari della sola parte di linguaggio (niente encoder di immagini e audio)."""
    names = [n for n, m in model.named_modules()
             if isinstance(m, torch.nn.Linear) and n.split(".")[-1] in LINEAR_NAMES
             and not re.search(r"vision|audio|image|embed", n)]
    lm = [n for n in names if "language_model" in n]
    return lm or names


def is_main() -> bool:
    return int(os.environ.get("RANK", "0")) == 0


def log(*a):
    if is_main():
        print(*a, flush=True)


# ------------------------------------------------------------------ dati

def load_jsonl(path: Path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def render(tok, msgs, gen=False):
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)


def tokenize_example(tok, rec, max_length):
    """input_ids + labels: loss solo sulle azioni del medico con train_mask true."""
    msgs = [{"role": m["role"], "content": m["content"]} for m in rec["messages"]]
    mask = list(rec.get("train_mask") or [True] * sum(m["role"] == "assistant" for m in msgs))
    full = render(tok, msgs)
    spans, k = [], 0
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        train = mask[k]
        k += 1
        if not train:
            continue
        pre = render(tok, msgs[:i], gen=True)
        upto = render(tok, msgs[:i + 1])
        if not (full.startswith(pre) and full.startswith(upto) and len(upto) > len(pre)):
            raise ValueError(f"{rec.get('id')}: il template non rende i prefissi in modo coerente")
        end = len(upto)
        while end > len(pre) and upto[end - 1].isspace():   # niente "\n" finale dopo la fine turno
            end -= 1
        spans.append((len(pre), end))
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids = enc["input_ids"]
    if len(ids) > max_length:
        return None
    labels, j = [-100] * len(ids), 0
    for t, (a, _) in enumerate(enc["offset_mapping"]):
        while j < len(spans) and a >= spans[j][1]:
            j += 1
        if j < len(spans) and spans[j][0] <= a < spans[j][1]:
            labels[t] = ids[t]
    if all(l == -100 for l in labels):
        return None
    return {"input_ids": ids, "labels": labels, "id": rec.get("id")}


class ListDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class PadCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), self.pad_id, dtype=torch.long)
        lab = torch.full((len(batch), n), -100, dtype=torch.long)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"])
            lab[i, :L] = torch.tensor(b["labels"])
            att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


# ------------------------------------------------------------------ loss su logit ridotti

class DoctorTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs["labels"]
        target = labels[:, 1:]
        # posizioni t i cui logit predicono un token di un'azione del medico (unione sul batch)
        keep = (target != -100).any(dim=0).nonzero(as_tuple=True)[0]
        model_inputs = {k: v for k, v in inputs.items() if k != "labels"}
        out = model(**model_inputs, logits_to_keep=keep, use_cache=False)
        logits = out.logits.float()                      # (B, P, V)
        tgt = target[:, keep]                            # (B, P)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1),
                               ignore_index=-100, reduction="sum")
        if num_items_in_batch is not None:
            loss = loss / num_items_in_batch
        else:
            loss = loss / (tgt != -100).sum().clamp(min=1)
        return (loss, {"loss": loss}) if return_outputs else loss


# ------------------------------------------------------------------ push dei checkpoint

class HubCheckpointPusher(TrainerCallback):
    """Dopo ogni salvataggio, in un thread separato e in ordine:
       1. adapter del checkpoint -> checkpoints/checkpoint-<step>/   (resta per sempre)
       2. stato completo         -> last-checkpoint/                 (sovrascritto, per riprendere)
       3. compressione dello storico del repo, così le versioni vecchie di last-checkpoint
          (ottimizzatore incluso) non si accumulano nello spazio occupato su HF."""

    def __init__(self, repo_id):
        from concurrent.futures import ThreadPoolExecutor
        from huggingface_hub import HfApi
        self.api, self.repo_id = HfApi(), repo_id
        self.pool, self.futures = ThreadPoolExecutor(max_workers=1), []
        self.api.create_repo(repo_id, private=True, exist_ok=True)

    def _push(self, ck: Path, step: int):
        try:
            self.api.upload_folder(folder_path=str(ck), repo_id=self.repo_id,
                                   path_in_repo=f"checkpoints/checkpoint-{step}",
                                   allow_patterns=ADAPTER_PATTERNS + ["trainer_state.json"],
                                   commit_message=f"adapter checkpoint-{step}")
            self.api.upload_folder(folder_path=str(ck), repo_id=self.repo_id, path_in_repo="last-checkpoint",
                                   delete_patterns=["*"], commit_message=f"stato di training step {step}")
            self.api.super_squash_history(repo_id=self.repo_id)
            print(f"[hub] checkpoint-{step} caricato su {self.repo_id}", flush=True)
        except Exception as e:  # un push fallito non deve far perdere il training
            print(f"[ATTENZIONE] push di checkpoint-{step} fallito: {e}", flush=True)

    def on_save(self, args, state, control, **kw):
        if not state.is_world_process_zero:
            return
        ck = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        if ck.is_dir():
            # copia: il Trainer può cancellare la cartella (save_total_limit) prima che l'upload finisca
            import shutil, tempfile
            tmp = Path(tempfile.mkdtemp(prefix="hubpush-", dir=args.output_dir))
            shutil.copytree(ck, tmp / ck.name)
            def job(step=state.global_step, src=tmp / ck.name, tmp=tmp):
                self._push(src, step)
                shutil.rmtree(tmp, ignore_errors=True)
            self.futures.append(self.pool.submit(job))

    def push_final(self, folder, note):
        self.wait()
        self.api.upload_folder(folder_path=str(folder), repo_id=self.repo_id,
                               allow_patterns=ADAPTER_PATTERNS + ["tokenizer*", "chat_template*", "special_tokens*"],
                               commit_message=note)
        self.api.super_squash_history(repo_id=self.repo_id)

    def wait(self):
        for f in self.futures:
            f.result()
        self.futures = []


def resume_from_hub(repo_id, output_dir):
    """Scarica last-checkpoint/ dal repo -lora, se esiste. Restituisce il path o None."""
    from huggingface_hub import HfApi, snapshot_download
    try:
        files = HfApi().list_repo_files(repo_id)
    except Exception:
        return None
    if not any(f.startswith("last-checkpoint/") for f in files):
        return None
    local = snapshot_download(repo_id, allow_patterns=["last-checkpoint/*"],
                              local_dir=str(Path(output_dir) / "hub-resume"))
    return str(Path(local) / "last-checkpoint")


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="doctor_sft", help="cartella con train.jsonl e val.jsonl")
    ap.add_argument("--model", default="google/gemma-4-E2B-it")
    ap.add_argument("--hub-repo", required=True,
                    help="nome del repo HF per il modello fuso ('utente/nome' o solo 'nome')")
    ap.add_argument("--output-dir", default=None, help="default: runs/<nome repo>")
    ap.add_argument("--max-length", type=int, default=16384)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--global-batch", type=int, default=16)
    ap.add_argument("--per-device-batch", type=int, default=1)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--evals-per-epoch", type=int, default=4,
                    help="quante volte per epoca valutare, salvare e caricare un checkpoint")
    ap.add_argument("--eval-examples", type=int, default=0,
                    help="casi di validation per le valutazioni intermedie (0 = tutti); "
                         "la valutazione finale usa sempre tutta la validation")
    ap.add_argument("--attn", default="sdpa", help="sdpa (default) oppure eager")
    ap.add_argument("--no-merge", action="store_true", help="non fondere né caricare il modello completo")
    ap.add_argument("--n-samples", type=int, default=40,
                    help="azioni di validation da far generare a fine training per il controllo (0 = nessuna)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from huggingface_hub import whoami
    repo = args.hub_repo if "/" in args.hub_repo else f"{whoami()['name']}/{args.hub_repo}"
    lora_repo = f"{repo}-lora"
    out_dir = args.output_dir or f"runs/{repo.split('/')[-1]}"

    # ---- dati
    tok = AutoTokenizer.from_pretrained(args.model)
    data = Path(args.data)
    sets = {}
    for split in ("train", "val"):
        recs = load_jsonl(data / f"{split}.jsonl")
        kept, bad = [], 0
        for r in recs:
            try:
                x = tokenize_example(tok, r, args.max_length)
            except ValueError as e:
                bad += 1
                if bad <= 3:
                    log(f"[ATTENZIONE] {e}")
                continue
            if x is not None:
                kept.append(x)
        sets[split] = kept
        lens = sorted(len(x["input_ids"]) for x in kept)
        n_lab = sum(sum(l != -100 for l in x["labels"]) for x in kept)
        log(f"{split}: {len(kept)} conversazioni tenute, {len(recs) - len(kept) - bad} scartate (> {args.max_length} token), "
            f"{bad} con template incoerente; token con loss {n_lab}; "
            f"lunghezza mediana {lens[len(lens) // 2] if lens else 0}, max {lens[-1] if lens else 0}")
    train_ds, val_ds = ListDataset(sets["train"]), ListDataset(sets["val"])
    eval_ds = val_ds
    if 0 < args.eval_examples < len(val_ds):
        import random
        sub = sorted(random.Random(0).sample(range(len(val_ds)), args.eval_examples))
        eval_ds = ListDataset([val_ds.items[i] for i in sub])
        log(f"valutazioni intermedie su {len(eval_ds)} casi di validation (fissi), finale su {len(val_ds)}")

    world = int(os.environ.get("WORLD_SIZE", "1"))
    grad_acc = max(1, args.global_batch // (world * args.per_device_batch))
    steps_per_epoch = math.ceil(len(train_ds) / (world * args.per_device_batch * grad_acc))
    every = max(1, steps_per_epoch // args.evals_per_epoch)
    log(f"GPU {world} | batch globale {world * args.per_device_batch * grad_acc} | "
        f"{steps_per_epoch} step/epoca | valutazione e checkpoint ogni {every} step")

    # ---- modello + LoRA (solo sul modello linguistico, la parte visiva resta intatta)
    from peft import LoraConfig, get_peft_model
    model = load_model(args.model, dtype=torch.bfloat16, attn_implementation=args.attn)
    model.config.use_cache = False
    targets = lora_targets(model)
    log(f"LoRA su {len(targets)} moduli lineari (es. {targets[0]})")
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        target_modules=targets, task_type="CAUSAL_LM"))
    if is_main():
        model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=out_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=max(1, round(0.05 * steps_per_epoch * args.epochs)),
        weight_decay=0.0,
        per_device_train_batch_size=args.per_device_batch,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=grad_acc,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=torch.cuda.is_available(),
        use_cpu=not torch.cuda.is_available(),
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=every,
        save_strategy="steps",
        save_steps=every,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        dataloader_num_workers=2,
        report_to="none",
        seed=args.seed,
    )

    pusher = HubCheckpointPusher(lora_repo) if is_main() else None
    trainer = DoctorTrainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=eval_ds,
                            data_collator=PadCollator(tok.pad_token_id), processing_class=tok,
                            callbacks=[pusher] if pusher else [])

    # ---- ripresa: checkpoint locale, altrimenti last-checkpoint su HF
    resume = get_last_checkpoint(out_dir) if os.path.isdir(out_dir) else None
    if resume is None and is_main():
        resume = resume_from_hub(lora_repo, out_dir)
    if world > 1:
        import torch.distributed as dist
        obj = [resume]
        dist.broadcast_object_list(obj, src=0)
        resume = obj[0]
    log(f"Riprendo da: {resume}" if resume else "Training da zero")

    trainer.train(resume_from_checkpoint=resume)
    metrics = trainer.evaluate(eval_dataset=val_ds)
    best = trainer.state.best_model_checkpoint
    log(f"Checkpoint migliore: {best} | eval_loss finale {metrics.get('eval_loss'):.4f}")

    if not is_main():
        return
    # adapter migliore nella root del repo -lora
    best_dir = Path(out_dir) / "best-adapter"
    trainer.model.save_pretrained(best_dir)
    tok.save_pretrained(best_dir)
    pusher.push_final(best_dir, f"adapter migliore ({Path(best).name if best else 'finale'})")

    summary = {"best_checkpoint": Path(best).name if best else None,
               "eval_loss": metrics.get("eval_loss"),
               "train_examples": len(train_ds), "val_examples": len(val_ds),
               "base_model": args.model, "lora_r": args.lora_r, "epochs": args.epochs,
               "log_history": [h for h in trainer.state.log_history if "eval_loss" in h]}
    Path(out_dir, "training_summary.json").write_text(json.dumps(summary, indent=2))

    if args.no_merge:
        return

    # ---- fusione dell'adapter migliore e push del modello completo
    merged = trainer.model.merge_and_unload()
    merged.config.use_cache = True
    final_dir = Path(out_dir) / "final"
    merged.save_pretrained(final_dir, safe_serialization=True)
    try:
        from transformers import AutoProcessor
        AutoProcessor.from_pretrained(args.model).save_pretrained(final_dir)
    except Exception:
        pass
    tok.save_pretrained(final_dir)
    Path(final_dir, "training_summary.json").write_text(json.dumps(summary, indent=2))

    # ---- controllo: il modello fuso genera la prossima azione in punti a caso della validation
    samples = []
    if args.n_samples > 0:
        import random
        merged.eval()
        rng = random.Random(0)
        val_recs = load_jsonl(data / "val.jsonl")
        points = []
        for r in val_recs:
            idx = [i for i, m in enumerate(r["messages"]) if m["role"] == "assistant"]
            mask = r.get("train_mask") or [True] * len(idx)
            points += [(r, i) for i, k in zip(idx, mask) if k]      # solo azioni "buone" come riferimento
        gc_eos = merged.generation_config.eos_token_id
        stop = sorted({tok.eos_token_id, *(gc_eos if isinstance(gc_eos, list) else [gc_eos] if gc_eos is not None else [])}
                      - {None})
        for r, i in rng.sample(points, min(args.n_samples, len(points))):
            prompt = render(tok, r["messages"][:i], gen=True)
            ids = tok(prompt, add_special_tokens=False, return_tensors="pt").to(merged.device)
            with torch.no_grad():
                gen = merged.generate(**ids, max_new_tokens=300, do_sample=False, eos_token_id=stop)
            text = tok.decode(gen[0, ids.input_ids.shape[1]:], skip_special_tokens=True).strip()
            ref = r["messages"][i]["content"]
            kind = lambda x: x.split(":", 1)[0].strip().upper() if ":" in x[:12] else "INVALID"
            samples.append({"id": r["id"], "turn": i, "reference": ref, "generated": text,
                            "valid": kind(text) in ("ASK", "TEST", "DIAGNOSIS", "PASS"),
                            "same_action_type": kind(text) == kind(ref)})
        valid = sum(s_["valid"] for s_ in samples)
        same = sum(s_["same_action_type"] for s_ in samples)
        log(f"Controllo su {len(samples)} azioni di validation: formato valido {valid}, stesso tipo di azione {same}")
        Path(out_dir, "val_samples.jsonl").write_text(
            "\n".join(json.dumps(s_, ensure_ascii=False) for s_ in samples) + "\n")
        Path(final_dir, "val_samples.jsonl").write_text(Path(out_dir, "val_samples.jsonl").read_text())

    ok = sum(s_["valid"] for s_ in samples)
    Path(final_dir, "README.md").write_text(f"""---
base_model: {args.model}
library_name: transformers
tags: [lora-merged, clinical-simulation, doctor-agent]
---
# {repo.split('/')[-1]}

{args.model} fine-tunato (LoRA r={args.lora_r}, fuso) come medico dell'arena diagnostica:
fa domande (ASK:), chiede esami (TEST:) e conclude (DIAGNOSIS: ... || DIFFERENTIAL: ... || REASONING: ...).
Addestrato sulle conversazioni corrette di modelli più forti, con lo stesso prompt di clinical_sim.

- Conversazioni: {len(train_ds)} train / {len(val_ds)} validation
- Checkpoint scelto: {summary['best_checkpoint']} (eval_loss {summary['eval_loss']:.4f})
- Azioni di prova con formato valido: {ok}/{len(samples)}
- Adapter e checkpoint: `{lora_repo}`
""")

    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    api.upload_folder(folder_path=str(final_dir), repo_id=repo,
                      commit_message=f"modello fuso ({summary['best_checkpoint']})")
    api.super_squash_history(repo_id=repo)
    log(f"Modello completo caricato su https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
