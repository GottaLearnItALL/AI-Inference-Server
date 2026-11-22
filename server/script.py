from server.engine import model, tokenizer, copy_prefix_cache, build_prefix, SYS_PROMPT
from triage.db import DB_PATH
from triage.git_triage import build_text
import sqlite3
import mlx.core as mx
from mlx_lm.models.cache import make_prompt_cache



prefix_token, prefix_cache = build_prefix()
#Check 1
copy_cache = copy_prefix_cache(prefix_cache)
# print(copy_cache[0].offset)
# print(copy_cache[0].keys.shape == ((1, 8, 239, 128)))

with sqlite3.connect(DB_PATH) as conn:
    issue_query = "SELECT title,body FROM issues LIMIT 3"
    rows = conn.execute(issue_query).fetchall()
    

# write issue 1 into copy A, snapshot A's new positions
# a = copy_prefix_cache(prefix_cache)
# model(mx.array([tokens_1]),cache=a)
# mx.eval([layer.keys for layer in a])
# snap_a = [mx.array(layer.keys[..., 239:, :]) for layer in a]


# b = copy_prefix_cache(prefix_cache)
# model(mx.array([tokens_2]), cache=b)
# mx.eval([layer.keys for layer in b])

# a_unchanged = all(
#     mx.array_equal(snap, mx.array(layer.keys[..., 239:, :]))
#     for snap, layer in zip(snap_a, a)
# )

# print("A untouched by B:", a_unchanged)
# print("prefix offset:", prefix_cache[0].offset)          # expect 239
# print("A offset:", a[0].offset, "expected", 239 + len(tokens_1))
# print("B offset:", b[0].offset, "expected", 239 + len(tokens_2))


# TEST 2
# FULL PROMPT

def decode(cache,input_tokens,n):
    logits = model(mx.array([input_tokens]), cache=cache)
    next_logits = logits[:,-1,:]
    generated,step_logits = [],[]
    for i in range(n):
        step_logits.append(next_logits)
        token = mx.argmax(next_logits,axis=1).item()
        generated.append(token)
        logits = model(mx.array([[token]]),cache=cache)
        next_logits = logits[:,-1,:]
    return generated,step_logits

def top2_gap(lg):
    s = mx.sort(lg[0])            # ascending
    return (s[-1] - s[-2]).item()
    
for title, body in rows:
    prompt = tokenizer.apply_chat_template([
        {"role": "system", "content": SYS_PROMPT},
        {"role": "user", "content": build_text(title, body)},
    ],
    add_generation_prompt=True,
)
    gen_a, step_a = decode(make_prompt_cache(model), prompt, 50)
    gen_b, step_b = decode(copy_prefix_cache(prefix_cache), prompt[239:], 50)

    print("match:", gen_a == gen_b,
          "first-token diff:", mx.abs(step_a[0] - step_b[0]).max().item())

    if gen_a != gen_b:
        i = next(k for k, (a, b) in enumerate(zip(gen_a, gen_b)) if a != b)
        print("  diverges at token", i)
        print("  A gap:", top2_gap(step_a[i]), "B gap:", top2_gap(step_b[i]))
        print("  A chose", repr(tokenizer.decode([gen_a[i]])),
              "| B chose", repr(tokenizer.decode([gen_b[i]])))