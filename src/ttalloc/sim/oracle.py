"""Cheapest-first perfect-information upper bound on a recorded batch (PLAN A10)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from ttalloc.controller.budget import InfeasibleBudget
from ttalloc.controller.runner import BatchResult, Outcome
from ttalloc.features.events import KIND_CODES, LoggedChain
from ttalloc.types import Costs

POINT_KIND = {code: name for name, code in KIND_CODES.items()}


@dataclass(frozen=True)
class Candidate:
    correct: bool
    think: int
    prompt: int
    output: int
    index: int
    kind: str
    extracted: str | None

    @property
    def total(self) -> int:
        return self.think + self.prompt + self.output


def candidates(chain: LoggedChain) -> Iterable[Candidate]:
    for i in range(chain.n_points):
        yield Candidate(bool(chain.ans_correct[i]), int(chain.gen_end[i]), int(chain.ans_prompt[i]),
                        int(chain.ans_output[i]), i, POINT_KIND[int(chain.kind[i])], chain.ans_extracted[i])
    if chain.natural_end:
        yield Candidate(bool(chain.nat_correct), chain.chain_len, chain.nat_prompt_tokens, chain.nat_output_tokens,
                        chain.n_points - 1, "eos" if chain.end_reason == "eos" else "natural_end", chain.nat_extracted)


def run_oracle(chains: list[LoggedChain], budget: int) -> BatchResult:
    chosen: list[Candidate] = []
    upgrades: list[tuple[int, int, Candidate]] = []
    for i, chain in enumerate(chains):
        options = list(candidates(chain))
        cheapest = min(options, key=lambda c: (c.total, not c.correct))
        chosen.append(cheapest)
        if not cheapest.correct:
            correct = min((c for c in options if c.correct), key=lambda c: c.total, default=None)
            if correct is not None:
                upgrades.append((correct.total - cheapest.total, i, correct))
    minimum = sum(c.total for c in chosen)
    if minimum > budget:
        raise InfeasibleBudget(f"oracle: cần tối thiểu {minimum} token cho {len(chains)} câu, quỹ {budget}")
    slack = budget - minimum
    for difference, i, correct in sorted(upgrades, key=lambda upgrade: (upgrade[0], upgrade[1])):
        if difference > slack:
            break
        chosen[i] = correct
        slack -= difference
    spent = Costs()
    outcomes = []
    for chain, candidate in zip(chains, chosen, strict=True):
        cost = Costs(think=candidate.think, answer_prompt=candidate.prompt, answer_output=candidate.output)
        spent.add(cost)
        outcomes.append(Outcome(chain.key, candidate.correct, cost, candidate.index, candidate.kind, 0, 0,
                                candidate.extracted))
    return BatchResult(outcomes, spent, budget)
