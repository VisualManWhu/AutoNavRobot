"""Chinese / English object queries -> one of our object classes (ideas from EmbodiedAgent laptop/nl_parser.py:
alias table, longest alias first so short aliases never shadow longer ones)."""
from __future__ import annotations

ALIASES = {
    "chair": ["椅子", "凳子", "高脚凳", "扶手椅", "chair", "stool", "armchair"],
    "table": ["桌子", "餐桌", "茶几", "书桌", "床头柜", "边几", "table", "desk", "coffee table", "nightstand"],
    "sofa": ["沙发", "sofa", "couch"],
    "bed": ["床", "bed"],
    "cabinet": ["柜子", "衣柜", "橱柜", "书柜", "电视柜", "cabinet", "wardrobe", "cupboard", "closet", "bookshelf"],
    "tv": ["电视机", "电视", "tv", "television"],
    "plant": ["绿植", "盆栽", "植物", "花盆", "plant", "potted plant"],
    "lamp": ["台灯", "落地灯", "吊灯", "灯", "lamp", "light"],
    "toilet": ["马桶", "厕所", "toilet"],
    "refrigerator": ["冰箱", "fridge", "refrigerator"],
    "washing_machine": ["洗衣机", "washing machine", "washer"],
}
_PAIRS = sorted(((a.lower(), c) for c, al in ALIASES.items() for a in al), key=lambda p: -len(p[0]))


def parse_query(text: str):
    """'帮我找一下椅子' / 'find the sofa' -> 'chair' / 'sofa'; None if no known object is mentioned."""
    t = text.strip().lower()
    for alias, cls in _PAIRS:
        if alias in t:
            return cls
    return None
