import asyncio
from dataclasses import dataclass, field
from mlx_lm import load
from typing import Any
from mlx_lm.models.cache import KVCache, make_prompt_cache
import mlx.core as mx
import time
import traceback
import os

from server.jobs_api import SYS_PROMPT

USE_PREFIX_CACHE = os.environ.get("USE_PREFIX_CACHE","1") == "1"


MAX_BATCH = 32 
model, tokenizer = load('mlx-community/Qwen3-4B-Instruct-2507-4bit')

request_queue: asyncio.Queue = asyncio.Queue()

@dataclass
class Request:
    prompt_tokens: list[int]
    max_tokens: int
    out_queue: asyncio.Queue = field(default_factory=asyncio.Queue)
    generated: list[int] = field(default_factory=list)
    cache: Any = None

def copy_prefix_cache(prefix_cache):
    copies = []
    for layer in prefix_cache:
        c = KVCache()
        c.keys = layer.keys[...,:layer.offset,:]
        c.values = layer.values[...,:layer.offset,:]
        c.offset = layer.offset
        copies.append(c)

    return copies

def build_prefix(): 
    # 1. Template the message
    prefix_token = tokenizer.apply_chat_template([{
        "role":"system", "content": SYS_PROMPT
    }])

    #2. Make the prefix cache
    prefix_cache = make_prompt_cache(model)
    model([mx.array(prefix_token)],cache=prefix_cache)
    mx.eval([c.keys, c.values] for c in prefix_cache)

    return prefix_token, prefix_cache

def report(stats,hit_miss,wall):
    busy = stats["prefills_s"] + stats["decode_s"]
    total = hit_miss["prefix_hits"] + hit_miss["prefix_misses"]
    share = stats["prefills_s"] / busy if busy else 0
    other = wall - stats["prefills_s"] - stats["decode_s"]
    print(f"steps={stats['steps']} "
                        f"avg_batch={stats["batch_sum"] / stats["steps"] if stats["steps"] else 0} "
                        f"prefills={stats['prefills']} "
                        f"prefill={stats['prefills_s']:.1f}s decode={stats['decode_s']:.1f}s "
                        f"prefill_share={share:.0%}")
    print(f"steps/s={stats['steps'] / wall:.1f}  other={other:.1f}s")
    print(f"Prefix Hit: {hit_miss["prefix_hits"]}")
    print(f"Prefix Misses: {hit_miss["prefix_misses"]}")
    print(f"prefix hits {hit_miss['prefix_hits']}/{total}")

# Endpoint Async

# THE CONTINUOUS BATCHING ENGINE!.
mx.set_cache_limit(1 * 1024**3)
async def engine_loop():
    try:
        active = [] # requests curently in the batch
        batch_cache = None # One Batched Cache, persists across iterations
        stats = {"steps":0, "batch_sum":0, "prefills":0, "prefills_s":0.0, "decode_s":0.0}
        hit_miss = {"prefix_hits": 0, "prefix_misses": 0}
        last_report = time.perf_counter()
        REPORT_EVERY = 10

        # PREFIX CACHE ----------------------|
        if USE_PREFIX_CACHE:
            prefix_tokens,prefix_cache = build_prefix()
            prefix_len = len(prefix_tokens)
            print(f"prefix caching: ON {prefix_len}")
        else:
            prefix_tokens = None
            prefix_len = None
            print(f"prefix caching: OFF {prefix_len}")

        while True:
            # ---------------------------------------------------------------
            # 1. ADMIT - pull waiting requests off the shared queue.
            new_requests = []
            if not active:
                new_requests.append(await request_queue.get())
            while len(new_requests) + len(active) < MAX_BATCH:
                try:
                    new_requests.append(request_queue.get_nowait())
                except asyncio.QueueEmpty:
                    break

            # ---------------------------------------------------------------
            # 2. Prefill -> new arrivals only.
            # Each arrival gets its own cache
            # Runs irs entire prompt and generates the firs token.
            # The only place where req.cache is used.
            prefill_start = time.perf_counter()
            for req in new_requests:
                input_ids = mx.array([req.prompt_tokens])
                if USE_PREFIX_CACHE and req.prompt_tokens[:prefix_len] == prefix_tokens:
                    req.cache = copy_prefix_cache(prefix_cache)
                    logits = model(input_ids[:,prefix_len:], cache=req.cache)
                    hit_miss['prefix_hits'] += 1
                else:
                    req.cache = make_prompt_cache(model)
                    logits = model(input_ids, cache=req.cache)
                    if USE_PREFIX_CACHE:
                        hit_miss['prefix_misses'] += 1

                
                next_logits = logits[:,-1,:]
                token = mx.argmax(next_logits, axis=-1).item()
                req.generated.append(token)
                req.out_queue.put_nowait({
                    "type":"token",
                    "text": tokenizer.decode([token])
                })
            prefill_end = time.perf_counter()
            total_prefill = prefill_end - prefill_start
            stats["prefills_s"] += total_prefill
            stats["prefills"] += len(new_requests)

            # ---------------------------------------------------------------
            # 3. JOIN - fold the new sequences caches into the batched one.
            # merge() stacks them, extend() appends them to what's already there,
            # handling the left-padding alignment.
            # active and cache rows must change together, right here.

            if new_requests:
                new_cache = [KVCache.merge(layers) for layers in zip(*[r.cache for r in new_requests])]
                if batch_cache is None:
                    batch_cache = new_cache
                else:
                    for layer, new_layer in zip(batch_cache,new_cache):
                        layer.extend(new_layer)
                active.extend(new_requests)
                for r in new_requests:
                    r.cache = None
            
            # ---------------------------------------------------------------
            # 4. DECODE -> One Forward Pass for the whole batch
            # Row i of the output belongs to active[i]. That ordering is the 
            # invariant everything else protects

            if active:
                decode_start = time.perf_counter()
                input_ids = mx.array([[r.generated[-1]] for r in active])
                batch_size = len(active)
                logits = model(input_ids, cache=batch_cache)
                tokens = mx.argmax(logits[:,-1,:],axis=-1)
                for req, token in zip(active, tokens):
                    token = token.item()
                    req.generated.append(token)
                    if token in tokenizer.eos_token_ids:
                        continue
                    req.out_queue.put_nowait({
                        "type":"token",
                        "text": tokenizer.decode([token])
                    })
                decode_end = time.perf_counter()
                decode_total = decode_end - decode_start
                stats["decode_s"] += decode_total
                stats["steps"] += 1
                stats["batch_sum"] += batch_size


            
            # --------------------------------------------------------------- 
            # 5. Evict - Finished sequences leave. Collect survivor indices
            # in the same pass, then filter() the cache to match. Nothing 
            # leaves active without a done marker first.

            still_active, survivors = [], []
            for i, req in enumerate(active):
                hit_eos = req.generated and req.generated[-1] in tokenizer.eos_token_ids
                hit_limit = len(req.generated) >= req.max_tokens
                if hit_eos or hit_limit:
                    req.out_queue.put_nowait({
                        "type":"done",
                        "generation_tokens": len(req.generated),
                        "finish_reason": "stop" if hit_eos else "length"
                    })

                else:
                    still_active.append(req)
                    survivors.append(i)
            if len(still_active) != len(active):
                active = still_active
                if active:
                    for layer in batch_cache:
                        layer.filter(survivors)
                else:   
                    batch_cache = None
            
            now = time.perf_counter()
            wall = now - last_report
            window_done = wall >= REPORT_EVERY
            batch_drained = not active
            if stats['steps'] and (window_done or batch_drained):
                report(stats,hit_miss,wall)
                stats = {k: 0 for k in stats}
                last_report = now
            
            await asyncio.sleep(0)
    except Exception:
        traceback.print_exc()
        raise






# THE ENGINE
# async def engine_loop():
#     active = []
#     while True:
#         # Admit
#         if not active:
#             active.append(await request_queue.get())
#         while len(active) < MAX_BATCH:
#             try:
#                 active.append(request_queue.get_nowait())
#             except asyncio.QueueEmpty:
#                 break
        
#         # Active has 2 kinds of sequences: NEW, ONGOING
#         # NEW needs prefill
#         # ONGOING needs decode
#         # Can't do both in one single pass
#         to_prefill = [r for r in active if not r.generated]
#         to_decode = [r for r in active if r.generated]

#         # Prefill Section
#         for req in to_prefill:
#                 req.cache = make_prompt_cache(model)
#                 input_ids = mx.array([req.prompt_tokens]) # shape [1, prompt_len]
#                 logits = model(input_ids, cache=req.cache)
#                 c = req.cache[0]
#                 print(c.keys.shape, c.offset)
#                 print([m for m in dir(c) if not m.startswith('_')])
#                 new_token_logits = logits[:,-1,:] #[batch_size, sequence_length, vocab_size], we get last token
#                 token = mx.argmax(new_token_logits, axis=-1).item()
#                 req.generated.append(token)
#                 req.out_queue.put_nowait({
#                     "type": "token",
#                     "text": tokenizer.decode([token]),
#                 })
        
#         if to_decode:
#             input_ids = mx.array([[r.generated[-1]] for r in to_decode])
#             print(input_ids.shape)
#             batch_cache = KVCache.merge([r.cache for r in to_decode])
#             logits = model(input_ids,cache=batch_cache) # [batch,seq_len,vocab]
#             nxt_logits = logits[:,-1,:] #[batch,vocab]
#             tokens = mx.argmax(nxt_logits,axis=-1)

#             # Sending the tokens to respective requests
#             for req,token in zip(to_decode,tokens):
#                 tok = token.item()
#                 req.generated.append(tok)
#                 if tok in tokenizer.eos_token_ids:
#                     continue
#                 req.out_queue.put_nowait({
#                     "type": "token",
#                     "text": tokenizer.decode([tok])
#                 })


#         # Eviction
#         still_active = []
#         for req in active:
#             hit_eos = req.generated and req.generated[-1] in tokenizer._eos_token_ids
#             hit_limit = len(req.generated) >= req.max_tokens
#             if hit_eos or hit_limit:
#                 req.out_queue.put_nowait({
#                     "type": "done", # Nothing leaves active without a done marker.
#                     "generation_tokens": len(req.generated),
#                     "finish_reason": "stop" if hit_eos else "length",
#                 })
#             else:
#                 still_active.append(req)
#         active = still_active
        # await asyncio.sleep(0)

