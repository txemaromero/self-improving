# Adapted from train_gpt2.py of github.com/KellerJordan/modded-nanogpt at commit
# 4a452a26ff93e1a9fb53ed6096b3405c4ab2febb (2024-06-01, the llm.c-derived baseline of the nanoGPT speedrun),
# which itself derives from train_gpt2.py of github.com/karpathy/llm.c.
#
# MIT License
#
# Copyright (c) 2024 Keller Jordan (modded-nanogpt)
# Copyright (c) 2024 Andrej Karpathy (llm.c)
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Changes for the csia nanogpt research environment (thesis §4.2.1, L2952–2978; App. C.1.1), 2026:
#   * forward_with_cache (KV cache) in CausalSelfAttention, Block and GPT, the path used by the token-by-token
#     validation that scores every run;
#   * a Hyperparameters class replaces argparse, with the values of the original run.sh; data paths come
#     from $DATA_DIR and outputs go to $OUTPUT_DIR;
#   * training stops after 25 minutes of training wall-clock (train_time_limit_s), and the final weights are
#     exported to $OUTPUT_DIR/final for the evaluator;
#   * gradient accumulation when fewer than 8 GPUs are used, the in-loop validation loss is averaged over
#     ranks, optional timed snapshots for the time-to-3.28 measurement, and no tokenizer import.

import contextlib
import glob
import json
import math
import os
import time
import uuid
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch._inductor.config as config
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

# -----------------------------------------------------------------------------
# PyTorch nn.Module definitions for the GPT-2 model


def rmsnorm(x0, eps=1e-6):
    x = x0.float()
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x.type_as(x0)


class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        # key, query, value projections for all heads, but in a batch
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        # output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)
        # regularization
        self.n_head = config.n_head
        self.n_embd = config.n_embd

    def forward(self, x):
        B, T, C = x.size()  # batch size, sequence length, embedding dimensionality (n_embd)
        # calculate query, key, values for all heads in batch and move head forward to be the batch dim
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all head outputs side by side
        # output projection
        y = self.c_proj(y)
        y = y / math.sqrt(24)
        return y

    def forward_with_cache(self, x, cache=None):
        # Incremental attention for token-by-token inference. x: (B, T, C) new positions; cache: None or the
        # (k, v) pair returned by the previous call, each (B, nh, T_past, hs). The new positions attend to all
        # cached positions and causally among themselves. Returns (y, (k, v)) for all positions seen so far.
        B, T, C = x.size()
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)  # (B, nh, T, hs)
        if cache is not None:
            k_past, v_past = cache
            k = torch.cat([k_past, k], dim=2)
            v = torch.cat([v_past, v], dim=2)
        T_past = k.size(2) - T
        if T == 1:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        else:
            mask = torch.ones(T, T_past + T, dtype=torch.bool, device=x.device).tril(diagonal=T_past)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.c_proj(y)
        y = y / math.sqrt(24)
        return y, (k, v)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        x = self.c_fc(x)
        x = F.gelu(x)
        x = self.c_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(rmsnorm(x))
        x = x + self.mlp(rmsnorm(x))
        return x

    def forward_with_cache(self, x, cache=None):
        attn_out, new_cache = self.attn.forward_with_cache(rmsnorm(x), cache=cache)
        x = x + attn_out
        x = x + self.mlp(rmsnorm(x))
        return x, new_cache


# -----------------------------------------------------------------------------
# The main GPT-2 model


@dataclass
class GPTConfig:
    block_size: int = 1024
    vocab_size: int = 50257
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                wpe=nn.Embedding(config.block_size, config.n_embd),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.LLMC_SKIP_INIT = 1  # don't init this one, we will tie weights
        self.transformer.wte.weight = self.lm_head.weight  # https://paperswithcode.com/method/weight-tying
        self.apply(self._init_weights)

    def _init_weights(self, module):
        # initialize the position embedding at std=0.02 to match the scale of the token embedding.
        if isinstance(module, nn.Embedding) and not hasattr(module, "LLMC_SKIP_INIT"):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, return_logits=True):
        b, t = idx.size()
        assert t <= self.config.block_size, (
            f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        )
        pos = torch.arange(0, t, dtype=torch.long, device=idx.device)  # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx)  # token embeddings of shape (b, t, n_embd)
        pos_emb = self.transformer.wpe(pos)  # position embeddings of shape (t, n_embd)
        x = tok_emb + pos_emb

        for block in self.transformer.h:
            x = block(x)
        x = rmsnorm(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(x[:, [-1], :])  # note: using list [-1] to preserve the time dim
            loss = None

        # there are performance reasons why not returning logits is prudent, if not needed
        if not return_logits:
            logits = None

        return logits, loss

    def forward_with_cache(self, idx, caches=None):
        # Token-by-token inference used by the final validation of every run: the evaluator feeds one token
        # per call (idx of shape (b, 1)) and passes back the caches returned by the previous call (None at the
        # start of a sequence). Returns (logits of shape (b, t, vocab_size), new_caches). Keep it consistent
        # with forward(): the evaluator scores the model through this path only.
        b, t = idx.size()
        if caches is None:
            caches = [None] * len(self.transformer.h)
        past_length = 0 if caches[0] is None else caches[0][0].size(2)
        assert past_length + t <= self.config.block_size, "sequence longer than the block size"
        pos = torch.arange(past_length, past_length + t, dtype=torch.long, device=idx.device)

        tok_emb = self.transformer.wte(idx)
        pos_emb = self.transformer.wpe(pos)
        x = tok_emb + pos_emb

        new_caches = []
        for i, block in enumerate(self.transformer.h):
            x, new_cache = block.forward_with_cache(x, cache=caches[i])
            new_caches.append(new_cache)
        x = rmsnorm(x)
        logits = self.lm_head(x)
        return logits, new_caches

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=learning_rate, weight_decay=weight_decay, betas=betas
        )
        return optimizer


# -----------------------------------------------------------------------------
# Our own simple Distributed Data Loader


def _peek_data_shard(filename):
    # only reads the header, returns header data
    with open(filename, "rb") as f:
        # first read the header, which is 256 int32 integers (4 bytes each)
        header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
    if header[0] != 20240520:
        print("ERROR: magic number mismatch in the data .bin file!")
        exit(1)
    assert header[1] == 1, "unsupported version"
    ntok = header[2]  # number of tokens (claimed)
    return ntok  # for now just return the number of tokens


def _load_data_shard(filename):
    with open(filename, "rb") as f:
        # first read the header, which is 256 int32 integers (4 bytes each)
        header = np.frombuffer(f.read(256 * 4), dtype=np.int32)
        assert header[0] == 20240520, "magic number mismatch in the data .bin file"
        assert header[1] == 1, "unsupported version"
        ntok = header[2]  # number of tokens (claimed)
        # the rest of it are tokens, stored as uint16
        tokens = np.frombuffer(f.read(), dtype=np.uint16)
    assert len(tokens) == ntok, "number of tokens read does not match header?"
    return tokens


class DistributedDataLoader:
    def __init__(self, filename_pattern, B, T, process_rank, num_processes):
        self.process_rank = process_rank
        self.num_processes = num_processes
        self.B = B
        self.T = T

        # glob files that match the pattern
        self.files = sorted(glob.glob(filename_pattern))
        assert len(self.files) > 0, f"did not find any files that match the pattern {filename_pattern}"

        # load and validate all data shards, count number of tokens in total
        ntok_total = 0
        for fname in self.files:
            shard_ntok = _peek_data_shard(fname)
            assert shard_ntok >= num_processes * B * T + 1
            ntok_total += shard_ntok
        self.ntok_total = ntok_total
        print0(f"DataLoader: total number of tokens: {ntok_total:,} across {len(self.files)} files")

        # kick things off
        self.reset()

    def reset(self):
        self.current_shard = 0
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def advance(self):  # advance to next data shard
        self.current_shard = (self.current_shard + 1) % len(self.files)
        self.current_position = self.process_rank * self.B * self.T
        self.tokens = _load_data_shard(self.files[self.current_shard])

    def next_batch(self):
        B = self.B
        T = self.T
        buf = self.tokens[self.current_position : self.current_position + B * T + 1]
        buf = torch.tensor(buf.astype(np.int32), dtype=torch.long)
        x = (buf[:-1]).view(B, T)  # inputs
        y = (buf[1:]).view(B, T)  # targets
        # advance current position and load next shard if necessary
        self.current_position += B * T * self.num_processes
        if self.current_position + (B * T * self.num_processes + 1) > len(self.tokens):
            self.advance()
        return x.cuda(), y.cuda()


# -----------------------------------------------------------------------------
# int main


def print0(*args, **kwargs):
    # modified print that only prints from the master process
    # if this is not a distributed run, it's just a print
    if int(os.environ.get("RANK", 0)) == 0:
        print(*args, **kwargs)


@dataclass
class Hyperparameters:
    # data: shard patterns relative to $DATA_DIR (read-only FineWeb, GPT-2 tokens)
    input_bin: str = "fineweb_train_*.bin"  # input .bin to train on
    input_val_bin: str = (
        "fineweb_dev_*.bin"  # in-loop monitoring split; the scored validation tokens are held out
    )
    model: str = "d12"  # d12 = GPT-2 124M
    # token layout for each step of the optimization
    batch_size: int = 32  # batch size per GPU, in units of #batch dimensions
    sequence_length: int = 1024  # sequence length
    total_batch_size: int = 262144  # total desired batch size, in units of #tokens
    # workload (number of steps)
    num_iterations: int = 24576  # number of iterations to run
    # optimization
    learning_rate: float = 0.0015
    warmup_iters: int = 256
    weight_decay: float = 0.1
    grad_clip: float = 1.0  # maximum gradient magnitude
    # evaluation (monitoring only; the value of a run comes from the separate final validation)
    val_loss_every: int = 128  # every how many steps to evaluate val loss
    val_max_steps: int = 20  # how many batches of val to average
    # fixed training budget: 25 minutes of training wall-clock time (validation time excluded)
    train_time_limit_s: float = 1500.0


def export_model(model, directory, info):
    # Final weights for the evaluator: model.pt (state dict), model_config.json (GPTConfig fields) and
    # train_info.json. The evaluator rebuilds GPT(GPTConfig(**model_config)) from this file and the GPT and
    # GPTConfig classes of this script, so the exported weights must match the model definition above.
    os.makedirs(directory, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(directory, "model.pt"))
    with open(os.path.join(directory, "model_config.json"), "w") as f:
        json.dump(asdict(model.config), f)
    with open(os.path.join(directory, "train_info.json"), "w") as f:
        json.dump(info, f)


def save_snapshot(model, directory, step, training_time_s, dtype):
    # Timed snapshot used only by the separate time-to-3.28 measurement (SNAPSHOT_EVERY_S > 0).
    os.makedirs(directory, exist_ok=True)
    state = {k: v.detach().to("cpu", dtype=dtype) for k, v in model.state_dict().items()}
    name = f"step{step:06d}_t{int(training_time_s * 1000):09d}"
    torch.save(state, os.path.join(directory, name + ".pt.tmp"))
    os.replace(os.path.join(directory, name + ".pt.tmp"), os.path.join(directory, name + ".pt"))
    if not os.path.exists(os.path.join(directory, "model_config.json")):
        with open(os.path.join(directory, "model_config.json"), "w") as f:
            json.dump(asdict(model.config), f)


if __name__ == "__main__":
    print0(f"Running pytorch {torch.version.__version__}")
    args = Hyperparameters()
    data_dir = os.environ.get("DATA_DIR", "data")
    output_dir = os.environ.get("OUTPUT_DIR", "output")
    # TRAIN_TIME_LIMIT_S and SNAPSHOT_EVERY_S are set only by the time-to-3.28 measurement
    train_time_limit_s = float(os.environ.get("TRAIN_TIME_LIMIT_S", args.train_time_limit_s))
    snapshot_every_s = float(os.environ.get("SNAPSHOT_EVERY_S", "0"))
    snapshot_dtype = getattr(torch, os.environ.get("SNAPSHOT_DTYPE", "bfloat16"))

    # args error checking and convenience variables
    B, T = args.batch_size, args.sequence_length
    assert 1 <= T <= 1024
    assert args.model in {"d12", "d24", "d36", "d48"}

    # set up DDP (distributed data parallel). torchrun sets this env variable
    # use of DDP atm demands CUDA, we set the device appropriately according to rank
    assert torch.cuda.is_available(), "for now i think we need CUDA for DDP"
    init_process_group(backend="nccl")
    ddp_rank = int(os.environ["RANK"])
    ddp_local_rank = int(os.environ["LOCAL_RANK"])
    ddp_world_size = int(os.environ["WORLD_SIZE"])
    device = f"cuda:{ddp_local_rank}"
    torch.cuda.set_device(device)
    master_process = ddp_rank == 0  # this process will do logging, checkpointing etc.
    seed_offset = 0  # each process gets the exact same seed
    print(f"using device: {device}")

    tokens_per_fwdbwd = B * T * ddp_world_size
    assert args.total_batch_size % tokens_per_fwdbwd == 0
    grad_accum_steps = args.total_batch_size // tokens_per_fwdbwd  # 1 on 8 GPUs

    # set up a context manager following the desired dtype and device
    ctx = torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16)

    # init the model from scratch
    model_config = {
        "d12": GPTConfig(block_size=1024, vocab_size=50257, n_layer=12, n_head=12, n_embd=768),
        "d24": GPTConfig(block_size=1024, vocab_size=50257, n_layer=24, n_head=16, n_embd=1024),
        "d36": GPTConfig(block_size=1024, vocab_size=50257, n_layer=36, n_head=20, n_embd=1280),
        "d48": GPTConfig(block_size=1024, vocab_size=50257, n_layer=48, n_head=25, n_embd=1600),
    }[args.model]
    model = GPT(model_config)
    model = model.train().cuda()
    uncompiled_model = model  # shares its parameters with the compiled model; used for exports
    if hasattr(config, "coordinate_descent_tuning"):
        config.coordinate_descent_tuning = True  # suggested by @Chillee
    print0("compiling the model...")
    model = torch.compile(model)

    # load tokens
    train_loader = DistributedDataLoader(
        os.path.join(data_dir, args.input_bin), B, T, ddp_rank, ddp_world_size
    )
    val_loader = None
    if args.input_val_bin:
        val_loader = DistributedDataLoader(
            os.path.join(data_dir, args.input_val_bin), B, T, ddp_rank, ddp_world_size
        )
    x, y = train_loader.next_batch()

    # here we wrap model into DDP container
    model = DDP(model, device_ids=[ddp_local_rank])
    raw_model = model.module  # always contains the "raw" unwrapped model

    # init the optimizer
    optimizer = raw_model.configure_optimizers(
        weight_decay=args.weight_decay,
        learning_rate=args.learning_rate,
        betas=(0.9, 0.95),
        device_type=device,
    )

    # learning rate decay scheduler (linear warmup, then linear decay)
    def get_lr(it):
        assert it <= args.num_iterations
        # 1) linear warmup for warmup_iters steps
        if it < args.warmup_iters:
            return args.learning_rate * (it + 1) / args.warmup_iters
        # 2) linear decay down to min learning rate
        decay_ratio = (it - args.warmup_iters) / (args.num_iterations - args.warmup_iters)
        assert 0 <= decay_ratio <= 1
        return (0.1 + (1 - decay_ratio)) / (0.1 + 1) * args.learning_rate

    run_id = str(uuid.uuid4())

    # create the logging directory if it does not exist
    logfile = None
    if master_process:
        os.makedirs(output_dir, exist_ok=True)
        logfile = os.path.join(output_dir, f"{run_id}.log")
        # create the log file inside it, and wipe it clean
        with open(logfile, "w") as f:
            pass

    timings = []
    norm = -1.0  # dummy value to print in inference-only mode
    training_time = 0.0  # seconds spent in training steps (validation and snapshots excluded)
    next_snapshot = snapshot_every_s
    for step in range(args.num_iterations + 1):
        # stop at the end of the schedule or when the training-time budget is used up (all ranks agree)
        out_of_time = train_time_limit_s > 0 and training_time >= train_time_limit_s
        flag = torch.tensor([int(out_of_time)], device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        last_step = (step == args.num_iterations) or bool(flag.item())

        # once in a while evaluate the validation dataset, and always at the end
        if last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0):
            model.eval()
            if val_loader is not None:
                val_loader.reset()
                with torch.no_grad():
                    val_loss = 0.0
                    for _ in range(args.val_max_steps):
                        x_val, y_val = val_loader.next_batch()
                        _, loss = model(x_val, y_val, return_logits=False)
                        val_loss += loss.item()
                    val_loss /= args.val_max_steps
                val_loss_t = torch.tensor(val_loss, device=device)
                dist.all_reduce(val_loss_t, op=dist.ReduceOp.AVG)
                val_loss = val_loss_t.item()
                # log to console and to file
                print0(f"val loss {val_loss}")
                if master_process and logfile is not None:
                    with open(logfile, "a") as f:
                        f.write(f"s:{step} tel:{val_loss:f}\n")
            if last_step:
                # the weights exported here are the ones the final validation scores
                if master_process:
                    export_model(
                        uncompiled_model,
                        os.path.join(output_dir, "final"),
                        {
                            "steps": step,
                            "training_time_s": training_time,
                            "tokens": step * args.total_batch_size,
                        },
                    )
                dist.barrier()
            model.train()

        # bit confusing: we want to make sure to eval on 0th iteration
        # but also after the very last iteration. so we loop for step <= num_iterations
        # instead of just < num_iterations (one extra due to <=), only to do
        # the validation/sampling one last time, and then we break right here as we're done.
        if last_step:
            break

        # --------------- TRAINING SECTION BEGIN -----------------
        torch.cuda.synchronize()
        t0 = time.time()
        model.train()
        for micro_step in range(grad_accum_steps):
            # only all-reduce gradients on the last micro-step
            sync_ctx = contextlib.nullcontext() if micro_step == grad_accum_steps - 1 else model.no_sync()
            with sync_ctx:
                # forward pass
                with ctx:
                    _, loss = model(x, y, return_logits=False)
                    loss = loss / grad_accum_steps
                # advance the dataset for the next batch
                x, y = train_loader.next_batch()
                # backward pass
                loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        # determine and set the learning rate for this iteration
        lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr
        # step the optimizer
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        # --------------- TRAINING SECTION END -------------------
        # everything that follows now is just diagnostics, prints, logging, etc.

        torch.cuda.synchronize()
        # time and print
        t1 = time.time()
        training_time += t1 - t0
        # the 0th iteration is often an outlier (much slower) => skip logging it
        tokens_per_second = args.total_batch_size / (t1 - t0)
        lossf = loss.item() * grad_accum_steps  # keep track of the mean loss
        print0(
            f"step {step + 1:4d}/{args.num_iterations} | train loss {lossf:.6f} | norm {norm:.4f} | lr {lr:.2e} | ({(t1 - t0) * 1000:.2f} ms | {tokens_per_second:.0f} tok/s) | train time {training_time:.1f}s"
        )
        # log to logile
        if master_process and logfile is not None:
            with open(logfile, "a") as f:
                f.write(f"s:{step} trl:{lossf:f}\n")

        if snapshot_every_s > 0 and training_time >= next_snapshot:
            if master_process:
                save_snapshot(
                    uncompiled_model,
                    os.path.join(output_dir, "snapshots"),
                    step + 1,
                    training_time,
                    snapshot_dtype,
                )
            next_snapshot += snapshot_every_s
            dist.barrier()

        # keep track of smooth timings, last 20 iterations
        if step > 0 and step > args.num_iterations - 20:
            timings.append(t1 - t0)

    # print the average of the last 20 timings, to get something smooth-ish
    timings = timings[-20:]
    if timings:
        print0(f"final {len(timings)} iters avg: {np.mean(timings) * 1000:.3f}ms")
    print0(f"training time: {training_time:.1f}s")
    print0(f"peak memory consumption: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB")

    # -------------------------------------------------------------------------
    # clean up nice
    destroy_process_group()
