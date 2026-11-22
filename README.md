Local LLM Inference Server + Issue Triage

An LLM inference server built from scratch on a Mac Mini M4, plus a batch triage service that uses it to sort the open-issue backlog of a real open-source project.

No vLLM, no Ollama. The model runs in my own process through MLX, and the HTTP API, streaming, scheduler, batching, and job system are all hand-written.

Model: Qwen3-4B-Instruct (4-bit, MLX)
Hardware: Mac Mini M4, ~120 GB/s unified memory bandwidth
Workload: langchain-ai/langchain, 594 open issues

What it does  
Serves a language model over HTTP, with streaming and an OpenAI-compatible API. The official OpenAI SDK works by changing only base_url.  
Batches concurrent requests through one shared forward pass per step (continuous batching).  
Triages GitHub issues in bulk. You submit a job, background workers send every issue through the model, and each one comes back with a type, component, severity, and one-line summary, validated against a schema.  
How it works  
POST /v1/jobs ──► SQLite (jobs + items) ──► 10 async workers  
                                                │  
                                   OpenAI-compatible API  
                                                │  
                                         request queue  
                                                │  
                               engine loop (one thread, one model)  
                                 admit → prefill → join batch  
                                 → decode step for everyone → evict  
Engine. 

A single loop owns the model. Requests join the batch mid-flight and leave as soon as they finish. Each step generates one token for every active sequence in a single forward pass.

API layer. HTTP handlers don’t generate anything. They drop a request in a queue and wait for tokens to come back.

Job layer. Jobs and their items live in SQLite, so a crash mid-job loses nothing: on restart, interrupted items go back to pending and the job picks up where it left off.  
Results

1. Batching: 6.3× throughput

Same prompt, 200 tokens per request, measured with my own async load tester.

concurrent users	naive (mlx-lm per request)	my engine, batched  
1	                                   35.7 tok/s	                           37.6 tok/s  
2	                                   38.7		                           73.8  
5	                                  42.6		                           124.0  
10	                                  42.6		                           132.4  
30	                                  —		                                    267.8

Why the naive version is stuck at ~42 tok/s: decoding is memory-bound. Every token requires reading all ~2 GB of model weights. Ten users means ten separate weight reads for ten tokens. At 42 tok/s that’s ~84 GB/s, about 70% of the machine’s memory bandwidth, so adding users just splits a fixed amount of work.

Why batching breaks it: the weights are the same for every user, so the engine reads them once and pushes all users’ tokens through together. Same memory traffic, many more tokens.

A second user is now almost free: at 2 users, per-request time went from 5.31 s to 5.42 s.

2. Two different ceilings

batch size	what limits it
small (1–10)	memory bandwidth: reading the weights for every token
large (30+)	memory capacity: every sequence carries its own KV cache

Throughput peaked at 268 tok/s at 30 concurrent users. At 40 it dropped to 204, and it never recovered, even at 60. A sharp drop like that is what running out of memory looks like. A compute limit would level off smoothly instead.

Streaming Time until the first text appears

Non-streaming	5.15 s  
Streaming	         0.66 s

Same total work. Streaming changes when the user sees something, not how fast the work finishes.



4. Triage on a real backlog

issues processed	181 (first full job run)
workers	10
wall clock	10 min 42 s, about 15 issues/min
first pass	161 done, 20 failed
why they failed	all 20 named a package outside the allowed list
after fix	181 / 181 done

Every item ends either done or explicitly failed with a stored reason. Nothing is silently dropped.

Early accuracy, 10 issues, not a proper held-out test:

field	model	always-guess-the-most-common
component	8/9	6/9
type	9/10	9/10

The type number means nothing yet. Almost every issue in the sample was a bug, and the model predicted “bug” every time. A balanced, held-out evaluation is still to do.

Where it broke, and what I changed

The benchmark said 132 tok/s at 10 users. The real workload got ~35.
I added per-step timing to the engine and found that about 70% of its time went to prefill, processing each new request’s prompt. Benchmark prompts were 15 tokens long. Real issues are ~600 tokens. Prefill runs one request at a time, and while it runs, every other sequence in the batch waits. With a new request arriving every couple of seconds, the batch spent most of its time frozen.

per 10 seconds of engine time	
prefill	6–9 s
decode	2–4 s
everything else	0.1 s

Fix in progress: prefix caching. Every request starts with the same 239-token system prompt, which is 40% of a typical prompt. The engine now computes it once at startup and gives each request a copy. Before measuring speed, I checked correctness: outputs match full prefill up to bf16 rounding. Two of three test issues matched exactly over 50 tokens. The third diverged at token 29, where the model’s top two choices were 0.125 apart, one bf16 rounding step. Speedup: not yet measured.

Memory looked like it was running out. It wasn’t.
The server’s memory grew by ~0.7 GB per request and reached 11 GB. Splitting MLX’s “active” memory from its “cached” memory showed active use flat at ~2.8 GB. The growth was MLX keeping freed buffers for reuse and never releasing them. Capping that pool at 1 GB fixed it: memory now holds steady at ~4 GB no matter how many issues run.

The model’s input leaked the answer.
LangChain’s issue template has checkboxes where the reporter ticks the issue type and package. Feeding raw issue text would have let the model read the answer instead of working it out. I parse the template into sections and keep only the description and error output. That also cut a typical issue from ~5,200 characters to ~1,500.

Smaller bugs, each found by testing a failure path on purpose:

An admission cap caused a fake latency tail. At 10 users, p95 time-to-first-token was 45.8 s while p50 was 0.7 s. Two requests couldn’t get a batch slot and waited. Raising the cap fixed it.
A database update silently matched zero rows because its parameters were in the wrong order, leaving items stuck at running forever. Switched to named parameters, and added a check that each update hits exactly one row.
Timing stats overwrote instead of adding up (= instead of +=), which produced impossible numbers. Caught by comparing them with what the hardware can physically do.
Retries couldn’t help: greedy decoding gives the same answer every time, so retrying the same prompt repeats the same mistake. Fixed by mapping out-of-list components to other before validation.
Known gaps
Prefill runs one request at a time, not batched.
Greedy decoding only. temperature is accepted but ignored.
If a client disconnects, the engine keeps generating for it.
Severity is predicted but can’t be graded, because the repo has no severity labels.
Accuracy so far comes from a small, non-held-out sample.

End to end, 10 issues with caching on vs off: all 30 classification fields identical; 8/10 results byte-identical; 2 differed only in summary wording due to bf16 near-ties.