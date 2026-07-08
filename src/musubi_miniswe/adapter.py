from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from musubi.events import EventType, MusubiEvent
from musubi.harness import HarnessCapabilities


class MinisweAdapter:
    """Thin wrapper around mini-swe-agent DefaultAgent."""

    def __init__(self, llm: Any, workspace: Path) -> None:
        self.llm_config = llm
        self.workspace = Path(workspace)
        self._messages: list[dict] = []

    def capabilities(self) -> set[str]:
        return {HarnessCapabilities.BRANCH}

    async def run(self, task: str, *, run_id: str | None = None) -> AsyncIterator[MusubiEvent]:
        from minisweagent.agents.default import DefaultAgent
        from minisweagent.environments.local import LocalEnvironment
        from minisweagent.models.litellm_model import LitellmModel

        run_id = run_id or str(uuid.uuid4())
        yield MusubiEvent(type=EventType.RUN_START, run_id=run_id, payload={"task": task})

        model = LitellmModel(
            model_name=self.llm_config.model_id,
            model_kwargs=self.llm_config.to_litellm_kwargs(),
        )
        agent = DefaultAgent(model=model, env=LocalEnvironment(cwd=str(self.workspace)))

        loop = asyncio.get_event_loop()

        def _execute() -> None:
            agent.run(task)

        await loop.run_in_executor(None, _execute)

        for i, msg in enumerate(agent.messages):
            role = msg.get("role", "unknown")
            ev_type = EventType.AGENT_MESSAGE
            if role == "tool":
                ev_type = EventType.TOOL_RESULT
            elif msg.get("extra", {}).get("actions"):
                ev_type = EventType.TOOL_CALL
            yield MusubiEvent(
                type=ev_type,
                run_id=run_id,
                payload={"role": role, "content": msg.get("content", ""), "extra": msg.get("extra", {})},
                metadata={"index": i},
            )

        yield MusubiEvent(type=EventType.RUN_END, run_id=run_id, payload={"status": "finished"})

    async def branch(self, event_id: str, injection: str, *, parent_run_id: str) -> str:
        new_run_id = str(uuid.uuid4())
        async for _ in self.run(injection, run_id=new_run_id):
            pass
        return new_run_id

    async def steer(self, msg: str) -> None:
        raise NotImplementedError("mini-swe does not support steer")

    async def abort(self) -> None:
        pass
