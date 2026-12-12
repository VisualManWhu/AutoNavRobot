"""Instruction parsing for semantic navigation (no ROS): target class + optional anchor class (relation)."""
from __future__ import annotations

import re

from autonav.nav.nl_query import parse_query


def parse_instruction(text):
    """-> (target class, anchor class or None). '去沙发旁边的绿植' / 'go to the plant next to the sofa'."""
    t = text.strip().lower()
    m = re.search(r"(.+?)(?:旁边|附近|边上)的(.+)", t)
    if m:
        return parse_query(m.group(2)), parse_query(m.group(1))
    m = re.search(r"the (.+?) (?:next to|near|beside) (?:the )?(.+)", t)
    if m:
        return parse_query(m.group(1)), parse_query(m.group(2))
    return parse_query(t), None
