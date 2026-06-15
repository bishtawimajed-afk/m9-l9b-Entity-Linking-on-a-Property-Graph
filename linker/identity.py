"""Identity Mapping and Slugification for the recipe KG."""

import re


def canonical_id(label: str, name: str) -> str:
    """Generate a canonical id of the form '<label_lowercase>:<slug>'."""
    label_prefix = label.lower()
    
    # 1. Convert to lowercase, remove apostrophes
    slug = name.lower().replace("'", "")
    # 2. Replace sequences of non-alphanumeric chars with a single hyphen
    slug = re.sub(re.compile(r"[^a-z0-9]+"), "-", slug)
    # 3. Strip leading/trailing hyphens
    slug = slug.strip("-")
    
    return f"{label_prefix}:{slug}"


def merge_entity(label: str, name: str, extra_props: dict | None = None) -> tuple[str, dict]:
    """Build a parameterized Cypher MERGE statement for one entity node.

    Returns (cypher_string, params_dict). The caller invokes
    session.run(cypher_string, **params_dict).
    """
    node_id = canonical_id(label, name)
    
    params = {
        "id": node_id,
        "name": name
    }
    
    set_clauses = ["n.name = $name"]
    
    if extra_props:
        for key, value in extra_props.items():
            set_clauses.append(f"n.{key} = ${key}")
            params[key] = value
            
    cypher = f"MERGE (n:{label}:Entity {{id: $id}}) SET {', '.join(set_clauses)}"
    
    return cypher, params