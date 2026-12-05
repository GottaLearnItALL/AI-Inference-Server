TYPE_ALIASES = {
    "bug":             ["bug", "kind/bug", "type: bug", "defect", "regression"],
    "feature request": ["feature request", "enhancement", "kind/feature", "type: feature"],
    "question":        ["question", "support", "kind/question"],
    "documentation":   ["documentation", "docs", "kind/docs", "type: docs"],
}


def normalize(label: str) -> str:
    """Lowercase, trim, and unify labels"""
    s = label.strip().lower()
    s = s.replace(" :", ":").replace(": ", ":")
    return " ".join(s.split())


LOOKUP = {
    normalize(spelling):utype
    for utype,spellings in TYPE_ALIASES.items()
    for spelling in spellings
}

def map_types(kept: dict) -> tuple[dict, dict]:
    """
    Split kept labels into type labels and everything else.

    kept:     {label_name: (count, description)}
    returns:  type_map  {universal_type: [repo_label, ...]}
              remaining {label_name: (count, description)}  -> for the model
    """
    type_map, remaining = {}, {}
    for name, info in kept.items():
        utype = LOOKUP.get(normalize(name))
        if utype:
            type_map.setdefault(utype, []).append(name)
        else:
            remaining[name] = info
    return type_map, remaining

