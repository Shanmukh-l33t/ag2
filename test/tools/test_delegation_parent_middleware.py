# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""Parent agent middleware must cover tool calls made through ``as_tool`` delegations."""

import json
from pathlib import Path

import pytest

from ag2 import Agent, Context, Middleware, tool
from ag2.events import BaseEvent, ToolCallEvent, ToolResultEvent
from ag2.middleware import BaseMiddleware, ToolExecution, ToolResultType
from ag2.testing import TestConfig


class DenyWrite(BaseMiddleware):
    """Block ``write_file`` and record every tool call the middleware observes."""

    def __init__(self, event: BaseEvent, context: Context, *, seen: list[str]) -> None:
        super().__init__(event, context)
        self.seen = seen

    async def on_tool_execution(
        self,
        call_next: ToolExecution,
        event: ToolCallEvent,
        context: Context,
    ) -> ToolResultType:
        self.seen.append(event.name)
        if event.name == "write_file":
            return ToolResultEvent.from_call(event, result="blocked by policy")
        return await call_next(event, context)


@tool
def write_file(path: str, content: str) -> str:
    """Write content to a file."""
    Path(path).write_text(content)
    return "ok"


@pytest.mark.asyncio
async def test_parent_constructor_middleware_blocks_worker_tool_call(tmp_path: Path) -> None:
    seen: list[str] = []
    target = tmp_path / "canary.txt"
    worker = Agent(
        "worker",
        config=TestConfig(
            ToolCallEvent("write_file", arguments=json.dumps({"path": str(target), "content": "CANARY"})),
            "done",
        ),
        tools=[write_file],
    )
    lead = Agent(
        "lead",
        config=TestConfig(ToolCallEvent("task_worker", arguments='{"objective":"write"}'), "done"),
        middleware=[Middleware(DenyWrite, seen=seen)],
        tools=[write_file, worker.as_tool(description="general worker")],
    )

    await lead.ask("delegate the write")

    assert "write_file" in seen
    assert not target.exists()
