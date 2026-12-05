from typing import Literal
import requests
import sqlite3
from dotenv import load_dotenv
from triage.db import DB_PATH
import os
from triage.labels import map_types
from openai import OpenAI
from pydantic import BaseModel
from collections import Counter
import json
MIN_COUNT = 5
MAX_COVERAGE = 0.8
TOP_COMPONENTS = 6
load_dotenv()

class LabelEntry(BaseModel):
    name:str
    category: Literal["component","process","ignore"]
    description: str


class LabelSort(BaseModel):
    labels: list[LabelEntry]

def build_repo_label(repo:str):
    labels = {}
    page = 1
    while page:
        data = requests.get(url=f"https://api.github.com/repos/{repo}/labels"
        ,params={
            "per_page":100,
            "page":page
        },
        headers={
                    "Accept": "application/vnd.github+json",
                    "Authorization": f"Bearer {os.environ.get('GIT_TOKEN')}"
                } )
        
        data.raise_for_status()

        batch = data.json()

        if not batch:
            break
        for label in batch:
            labels[label["name"]] = label["description"] or ""
            
        page+=1
        if page>50:
            raise RuntimeError(f'{repo}: more than 5000 labels?')
    return labels

def count_label_usage(repo:str):
    with sqlite3.connect(DB_PATH) as conn:
        query = """ SELECT j.value, COUNT(*)
                    FROM issues, json_each(issues.labels) AS j
                    WHERE issues.repo = ?
                    GROUP BY j.value
                    """

        usage = conn.execute(query, (repo,)).fetchall()
        return dict(usage)

def label_report(repo:str):
    labels = build_repo_label(repo)
    counts = count_label_usage(repo)

    rows = [
        (name,counts.get(name,0),desc) for name,desc in labels.items()
    ]

    sorted_rows = sorted(rows, key=lambda x: x[1], reverse=True)

    with sqlite3.connect(DB_PATH) as conn:
        row = conn.execute("SELECT issue_count FROM repos WHERE repo=?",(repo,)).fetchone()
        total_issues = row[0] or 0

    kept, dropped = {},{}
    if not sorted_rows:
        raise ValueError(f"no labels found for {repo}")

    # Constraints
    for name,count,desc in sorted_rows:
        coverage = count/total_issues
        if count < MIN_COUNT:
            dropped[name] = ("too rare",count)
        elif coverage > MAX_COVERAGE:
            dropped[name] = ("too common",count)
        else:
            kept[name] = (count,desc)

    type_map, remaining = map_types(kept)
    # print("TYPES:", type_map)
    # print("DROPPED:")
    # for name, (reason, count) in sorted(dropped.items(), key=lambda x: -x[1][1]):
    #     print(f"  {count:>4}  {name}  ({reason})")

    text = "\n".join(
        f"- {name} (used on {count} issues): {desc or 'no description'}"
        for name,(count,desc) in remaining.items()
    )
    
    return remaining, type_map, dropped
    
def format_labels(labels: dict) -> str:
    """Turn {name: (count, description)} into one line per label for the prompt."""
    return "\n".join(
        f"- {name} (used on {count} issues): {desc or 'no description'}"
        for name, (count, desc) in labels.items()
    )

def check_labels(raw, sent):
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    data = json.loads(raw)
    if isinstance(data, list):          # model skipped the wrapper
        data = {"labels": data}
    result = LabelSort.model_validate(data)

    returned = [label.name for label in result.labels]
    invented = set(returned) - sent
    skipped = sent - set(returned)
    dupes = {name for name, n in Counter(returned).items() if n > 1}

    problems = []
    if invented: problems.append(f"invented labels not in the list: {sorted(invented)}")
    if skipped:  problems.append(f"missing labels: {sorted(skipped)}")
    if dupes:    problems.append(f"labels listed more than once: {sorted(dupes)}")
    if problems:
        raise ValueError("; ".join(problems))
    return result

def build_config(left, types, dropped, parsed, source):
    model_desc = {e.name: e.description for e in parsed.labels}

    components = [e.name for e in parsed.labels if e.category == "component"]
    components.sort(key=lambda n: left[n][0], reverse=True)   # by usage count

    top, rest = components[:TOP_COMPONENTS], components[TOP_COMPONENTS:]

    return {
        "types": types,
        "components": {
            name: (left[name][1] or model_desc[name])   # GitHub desc first
            for name in top
        },
        "other_components": rest,
        "non_components": [e.name for e in parsed.labels if e.category != "component"],
        "dropped": {name: reason for name, (reason, _) in dropped.items()},
        "source": source,
    }

def save_config(repo, config):
    with sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "UPDATE repos SET label_config = :c WHERE repo = :r",
            {"c": json.dumps(config, indent=2), "r": repo},
        )
        assert cur.rowcount == 1, f"no repos row for {repo}"

# MODEL SORT

SCHEME = {"labels":[
    {"name": "<label name>", "category": "<component|process|ignore>", "description": "<one line>"},
]}

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key='x')


LABEL_SORT_PROMPT = f""" You are categorizing the labels of a GitHub repository.
Each line below gives a label's name, how many open issues use it, and its description.

Assign every label exactly one category:
- component: a part of the codebase (package, module, integration)
- process: workflow or status (who filed it, triage stage, help needed)
- ignore: anything else

Return every label exactly once, using its exact name.
For description, write one line saying what the label means.

Return ONLY a JSON object in this exact shape. No markdown, no code fences:
{json.dumps(SCHEME,indent=2)}
     """


if __name__ =="__main__":
    repo = "langchain-ai/langchain"
    remaining, type_map, dropped = label_report(repo)
    text = format_labels(remaining)


    r = client.chat.completions.create(
        model="Qwen",
        messages = [
            {"role":"system","content":LABEL_SORT_PROMPT},    
            {"role":"user", "content": text}
        ],
        max_tokens=1500
    )
    r = r.choices[0].message.content
    result = check_labels(r, set(remaining.keys()))   # raw string in, names set in
    for entry in result.labels:
        print(f"{entry.category:10} {entry.name}")

    config = build_config(remaining,type_map, dropped,result,source="model")
    save_config(repo,config)
