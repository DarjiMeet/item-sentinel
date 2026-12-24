"""Reference retrieval with explicit unknown rejection.

Cosine similarity is not a probability. A candidate is never forced onto the
closest catalog entry: it must pass the acceptance threshold, beat the runner-up
by a margin, and come from a compatible detector category (or look the same so
strongly that the detector's label doesn't matter; see any_label_threshold).
"""
from __future__ import annotations

import numpy as np

from app.config import OTHER_CATEGORY, MatchingCfg
from app.models import MatchResult, MatchStatus


def build_groups(category_groups: list[list[str]] | None) -> dict[str, set[str]]:
    groups: dict[str, set[str]] = {}
    for g in category_groups or []:
        for c in g:
            groups.setdefault(c, set()).update(g)
    return groups


def _same_kind(a: str, b: str) -> bool:
    # Open-vocabulary labels overlap: a "blue water bottle" product may be detected as
    # "bottle" or "water bottle". One label's words being a subset of the other's counts.
    wa, wb = set(a.split()), set(b.split())
    return bool(wa) and bool(wb) and (wa <= wb or wb <= wa)


def categories_compatible(product_category: str, detected: str, groups: dict[str, set[str]]) -> bool:
    """Whether a detection labelled `detected` may be matched to a product described as `product_category`."""
    if product_category == OTHER_CATEGORY:
        return True
    return any(_same_kind(product_category, d) for d in {detected} | groups.get(detected, set()))


class ReferenceBank:
    def __init__(self, refs: dict[str, np.ndarray | list[np.ndarray]], product_categories: dict[str, str],
                 category_groups: list[list[str]] | None = None, cfg: MatchingCfg | None = None,
                 product_labels: dict[str, list[str]] | None = None):
        """refs: product_id -> (n_views, D) L2-normalized embeddings, or a list of such view sets.

        Each view set is scored on its own and a product takes its best set. Uploaded photos
        and views taught from the live camera are separate sets: close-up photos must not
        dilute an in-camera view of the same item, and vice versa.

        product_labels: detector labels a product was taught under ("book" for a remote that
        the detector calls a book); detections with those labels fit the product too.
        """
        self.cfg = cfg or MatchingCfg()
        self.product_labels = {p: set(ls) for p, ls in (product_labels or {}).items()}
        sets_by_pid = {p: [s for s in (e if isinstance(e, list) else [e]) if len(s)] for p, e in refs.items()}
        self.product_ids = [p for p, sets in sets_by_pid.items() if sets]
        self.product_categories = product_categories
        rows, view_sets, set_owner = [], [], []
        for idx, pid in enumerate(self.product_ids):
            for s in sets_by_pid[pid]:
                rows.append(s)
                view_sets.extend([len(set_owner)] * len(s))
                set_owner.append(idx)
        self.matrix = np.concatenate(rows).astype(np.float32) if rows else np.zeros((0, 1), np.float32)
        self.view_sets = np.array(view_sets, dtype=int)
        self.set_owner = np.array(set_owner, dtype=int)
        self._groups = build_groups(category_groups)

    def __len__(self) -> int:
        return len(self.product_ids)

    def compatible(self, product_id: str, category: str | None) -> bool:
        if category is None:
            return True
        pc = self.product_categories.get(product_id)
        if pc is None:
            return False
        return categories_compatible(pc, category, self._groups) or category in self.product_labels.get(product_id, ())

    def product_scores(self, q: np.ndarray) -> np.ndarray:
        """Per product, the best view set's mean of its top-k view similarities (more robust than a single max)."""
        sims = self.matrix @ q
        scores = np.full(len(self.product_ids), -1.0, dtype=np.float32)
        for set_idx, owner in enumerate(self.set_owner):
            s = np.sort(sims[self.view_sets == set_idx])[::-1][: self.cfg.top_k]
            scores[owner] = max(scores[owner], float(s.mean()))
        return scores

    def match(self, q: np.ndarray, category: str | None = None, quality_ok: bool = True) -> MatchResult:
        if not quality_ok:
            return MatchResult(MatchStatus.LOW_QUALITY, None, 0.0)
        if not self.product_ids:
            return MatchResult(MatchStatus.UNKNOWN, None, 0.0)
        scores = self.product_scores(q)
        order = np.argsort(scores)[::-1]
        best = int(order[0])
        best_id = self.product_ids[best]
        runner_id = self.product_ids[int(order[1])] if len(order) > 1 else None
        runner = float(scores[order[1]]) if len(order) > 1 else 0.0
        all_scores = {pid: float(s) for pid, s in zip(self.product_ids, scores)}
        res = MatchResult(MatchStatus.UNKNOWN, None, float(scores[best]), runner_id, runner, all_scores,
                          candidate_id=best_id)
        if res.score < self.cfg.accept_threshold:
            return res
        if not self.compatible(best_id, category) and res.score < self.cfg.any_label_threshold:
            res.wrong_label = True
            return res
        # The margin is measured against every product, not only compatible ones,
        # which is the conservative choice when detector categories are confused.
        if runner_id is not None and res.margin < self.cfg.margin:
            res.status = MatchStatus.AMBIGUOUS
            return res
        res.status = MatchStatus.ACCEPTED
        res.product_id = best_id
        return res
