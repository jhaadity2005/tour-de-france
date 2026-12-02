"""Rider fuzzy identity resolution (alias table + manual review) and Team Lineage mapping."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass, field


def clean_name(name: str) -> str:
    if not name:
        return ""
    nfkd = unicodedata.normalize("NFKD", str(name))
    ascii_str = "".join(c for c in nfkd if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^a-zA-Z0-9\s]", " ", ascii_str).lower()).strip()


def jaro_winkler(s1: str, s2: str) -> float:
    if s1 == s2:
        return 1.0
    l1, l2 = len(s1), len(s2)
    if l1 == 0 or l2 == 0:
        return 0.0
    md = max(0, max(l1, l2) // 2 - 1)
    m1, m2 = [False] * l1, [False] * l2
    matches = 0
    for i in range(l1):
        for j in range(max(0, i - md), min(i + md + 1, l2)):
            if not m2[j] and s1[i] == s2[j]:
                m1[i] = m2[j] = True
                matches += 1
                break
    if matches == 0:
        return 0.0
    t = k = 0
    for i in range(l1):
        if m1[i]:
            while not m2[k]:
                k += 1
            if s1[i] != s2[k]:
                t += 1
            k += 1
    jaro = (matches / l1 + matches / l2 + (matches - t / 2.0) / matches) / 3.0
    pref = sum(1 for a, b in zip(s1[:4], s2[:4]) if a == b)
    return jaro + pref * 0.1 * (1.0 - jaro)


TEAM_LINEAGE_MAP = {
    "team sky": "lin_ineos",
    "sky": "lin_ineos",
    "team ineos": "lin_ineos",
    "ineos grenadiers": "lin_ineos",
    "rabobank": "lin_visma",
    "blanco": "lin_visma",
    "belkin": "lin_visma",
    "lottonl jumbo": "lin_visma",
    "jumbo visma": "lin_visma",
    "team visma lease a bike": "lin_visma",
    "reynolds": "lin_movistar",
    "banesto": "lin_movistar",
    "caisse d epargne": "lin_movistar",
    "movistar team": "lin_movistar",
    "lampre": "lin_uae",
    "uae team emirates": "lin_uae",
    "quick step": "lin_soudal",
    "deceuninck quick step": "lin_soudal",
    "soudal quick step": "lin_soudal",
    "us postal service": "lin_discovery",
    "discovery channel": "lin_discovery",
    "peugeot": "lin_peugeot",
    "renault elf": "lin_renault",
    "la vie claire": "lin_vieclaire",
    "france": "lin_nat_fra",
    "belgium": "lin_nat_bel",
    "italy": "lin_nat_ita",
    "spain": "lin_nat_esp",
}


def resolve_team_lineage(team_name: str) -> str:
    """Map historical sponsor renames to a canonical team lineage ID."""
    c = clean_name(team_name)
    if c in TEAM_LINEAGE_MAP:
        return TEAM_LINEAGE_MAP[c]
    for k, lin in TEAM_LINEAGE_MAP.items():
        if k in c:
            return lin
    digest = hashlib.sha1(c.encode("utf-8")).hexdigest()[:8]
    return f"lin_{digest}"


@dataclass
class RiderIdentityResolver:
    auto_merge_threshold: float = 0.93
    review_threshold: float = 0.85
    id_to_name: dict[str, str] = field(default_factory=dict)
    alias_to_id: dict[str, str] = field(default_factory=dict)
    id_to_aliases: dict[str, set[str]] = field(default_factory=dict)
    ambiguous_cases: list[dict] = field(default_factory=list)

    def resolve(self, raw_name: str) -> str:
        c = clean_name(raw_name)
        if not c:
            return "r_unknown"
        if c in self.alias_to_id:
            return self.alias_to_id[c]

        best_id, best_sim = None, 0.0
        for rid, cname in self.id_to_name.items():
            sim = jaro_winkler(c, clean_name(cname))
            if sim > best_sim:
                best_sim, best_id = sim, rid

        if best_id is not None and best_sim >= self.review_threshold:
            cname = self.id_to_name[best_id]
            if best_sim >= self.auto_merge_threshold:
                self.alias_to_id[c] = best_id
                if raw_name != cname:
                    self.id_to_aliases[best_id].add(raw_name)
                return best_id
            self.ambiguous_cases.append({
                "raw_name": raw_name,
                "candidate_id": best_id,
                "candidate_name": cname,
                "similarity": round(best_sim, 4),
                "reason": "Borderline fuzzy rider name match",
            })

        slug = re.sub(r"[^a-z0-9]+", "_", c).strip("_")[:20]
        rid = f"r_{slug}_{hashlib.sha1(c.encode()).hexdigest()[:6]}"
        self.id_to_name[rid] = raw_name
        self.alias_to_id[c] = rid
        self.id_to_aliases[rid] = set()
        return rid

    def aliases_json(self, rid: str) -> str:
        return json.dumps(sorted(self.id_to_aliases.get(rid, set())))
