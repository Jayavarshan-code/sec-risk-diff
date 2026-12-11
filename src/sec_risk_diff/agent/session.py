"""A chat session that answers through the agent graph instead of the fixed ask pipeline.

It reuses ChatSession's history, follow-up rewriting, commands and transcript saving, so
`chat` and `agent` behave alike and differ only in how a question is answered.
"""

from __future__ import annotations

from dataclasses import dataclass

from .. import ask as asking
from ..chat import SMALLTALK, ChatSession, Turn, rewrite_question
from .graph import Agent


@dataclass
class AgentSession(ChatSession):
    agent: Agent | None = None

    def ask(self, question: str) -> Turn:
        question = " ".join(question.split())
        if not question:
            raise ValueError("empty question")
        small = SMALLTALK.get(question.lower().strip(" .!?"))
        if small:
            return self._record(Turn(question, question, None, note=small))
        usable = [t for t in self.turns if t.answer is not None and t.answer.status != asking.ERROR]
        recent = usable[-self.history_turns:] if self.history_turns else []
        standalone, note = rewrite_question(question, recent, self.llm, self.ticker)
        try:
            result = self.agent.run(standalone, self.ticker)
        except Exception as exc:  # the session stays usable; the CLI shows the message
            return self._record(Turn(question, standalone, asking.Answer(standalone, asking.ERROR, error=str(exc), model=self.llm.name),
                                     note=note, rewritten=standalone != question))
        if result.answer is None:
            return self._record(Turn(question, standalone, None, note=result.text))
        return self._record(Turn(question, standalone, result.answer, note=note, rewritten=standalone != question, scope=result.scope))
