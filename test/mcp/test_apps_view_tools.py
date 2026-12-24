# Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
#
# SPDX-License-Identifier: Apache-2.0

"""View-defined tools in MCP Apps: wire advertisement and the injected runtime.

The Python suite drives a real :class:`~ag2.mcp.MCPServer` to check what the
document advertises. The runtime is JavaScript, so its request handling and
validation are exercised by a Node VM harness (``_view_tools_harness.cjs``) that
loads the exact injected script and drives a host over postMessage. The harness
is skipped when ``node`` is unavailable.
"""

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from ag2.mcp import MCPApp, MCPServer
from ag2.mcp.apps import APP_PROTOCOL_VERSION
from ag2.mcp.testing import connect

from ._helpers import make_agent

CARD = "<html><head><title>Card</title></head><body><div id='card'></div></body></html>"
HARNESS = Path(__file__).with_name("_view_tools_harness.cjs")
FORBIDDEN_RUNTIME = ("eval(", "new Function", "fetch(", "XMLHttpRequest", "WebSocket", "import(")


def _card_app(*, view_tools: bool = False) -> MCPApp:
    app = MCPApp("ui://shop/card", CARD, view_tools=True) if view_tools else MCPApp("ui://shop/card", CARD)

    @app.tool
    async def show_item(item_id: str) -> str:
        """Show a product card."""
        return f"Showing {item_id}."

    return app


def _capabilities_in(served: str) -> dict[str, Any]:
    match = re.search(r"appCapabilities: (\{.*?\}),", served)
    assert match is not None, "no ag2ui runtime in the document"
    capabilities: dict[str, Any] = json.loads(match.group(1))
    return capabilities


async def _served_document(server: MCPServer) -> str:
    async with connect(server) as session:
        read = await session.read_resource("ui://shop/card")
    contents = read.contents[0]
    assert hasattr(contents, "text")
    return str(contents.text)


@pytest.mark.asyncio
class TestTheWireCapability:
    async def test_tools_are_not_advertised_by_default(self) -> None:
        served = await _served_document(MCPServer(make_agent(), apps=[_card_app()]))

        match = re.search(r"appCapabilities: (\{.*?\}),", served)
        assert match is not None
        assert "tools" not in match.group(1)

    async def test_opting_in_advertises_the_view_tools_capability(self) -> None:
        served = await _served_document(MCPServer(make_agent(), apps=[_card_app(view_tools=True)]))

        assert _capabilities_in(served) == {
            "availableDisplayModes": ["inline", "fullscreen", "pip"],
            "tools": {},
        }
        assert APP_PROTOCOL_VERSION in served

    async def test_view_tools_are_not_published_on_the_server(self) -> None:
        server = MCPServer(make_agent(), apps=[_card_app(view_tools=True)])

        async with connect(server) as session:
            listed = await session.list_tools()

        assert {tool.name for tool in listed.tools} == {"ask", "show_item"}

    async def test_the_injected_runtime_stays_within_the_csp(self) -> None:
        script = _card_app(view_tools=True).runtime_script()

        for forbidden in FORBIDDEN_RUNTIME:
            assert forbidden not in script


def _run_harness(tmp_path: Path) -> dict[str, Any]:
    if shutil.which("node") is None:
        pytest.skip("node is not available to exercise the injected runtime")
    script = _card_app(view_tools=True).runtime_script()
    match = re.search(r"<script>(.*)</script>", script, re.DOTALL)
    assert match is not None
    runtime = tmp_path / "runtime.js"
    runtime.write_text(match.group(1))
    completed = subprocess.run(
        ["node", str(HARNESS), str(runtime)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    result: dict[str, Any] = json.loads(completed.stdout)
    return result


@pytest.fixture(scope="module")
def scenario(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _run_harness(tmp_path_factory.mktemp("view-tools"))


class TestTheInjectedRuntime:
    def test_registrations_freeze_before_the_handshake_completes(self, scenario: dict[str, Any]) -> None:
        assert scenario["capabilities"] == {
            "availableDisplayModes": ["inline", "fullscreen", "pip"],
            "tools": {},
        }
        assert scenario["registerToolType"] == "function"
        # The host may ask before the document has parsed; the runtime holds it
        # until DOMContentLoaded and only then announces initialized.
        assert scenario["initializedBeforeDom"] == 0
        assert scenario["earlyListResponses"] == 0
        assert scenario["initializedAfterDom"] == 1
        assert "frozen at DOMContentLoaded" in scenario["lateRegistrationError"]

    def test_tools_list_and_call_are_answered_by_id(self, scenario: dict[str, Any]) -> None:
        listed = scenario["list"]["result"]["tools"]
        assert [tool["name"] for tool in listed] == ["select_post", "explode", "ask_server"]
        select = listed[0]
        assert select["description"] == "Select a loaded post in this reader"
        assert select["inputSchema"] == {
            "type": "object",
            "properties": {"id": {"type": "integer", "minimum": 1}},
            "required": ["id"],
            "additionalProperties": False,
        }
        assert scenario["firstCall"]["id"] == 201
        assert scenario["firstCall"]["result"] == {
            "content": [{"type": "text", "text": "Selected 1"}],
            "structuredContent": {"id": 1},
        }
        assert scenario["secondCall"]["id"] == 202
        assert scenario["secondCall"]["result"]["content"] == [{"type": "text", "text": "Selected 2"}]
        assert scenario["handlerCalls"] == [1, 2, 3]

    def test_bad_calls_and_handler_failures_do_not_leak_exceptions(self, scenario: dict[str, Any]) -> None:
        assert scenario["invalidArguments"]["error"] == {
            "code": -32602,
            "message": "Invalid arguments for tool select_post.",
        }
        assert scenario["unknownTool"]["error"] == {"code": -32602, "message": "Unknown tool: nope"}
        failure = scenario["handlerFailure"]["result"]
        assert failure == {"content": [{"type": "text", "text": "Tool failed."}], "isError": True}
        assert "token=private" not in json.dumps(scenario)
        # A failed call does not poison the view: the next call succeeds.
        assert scenario["recoveredCall"]["result"]["content"] == [{"type": "text", "text": "Selected 3"}]

    def test_a_handler_may_call_a_server_tool_while_answering_the_host(self, scenario: dict[str, Any]) -> None:
        assert scenario["serverRequest"]["params"] == {"name": "server_echo", "arguments": {"text": "hi"}}
        # The host's view call is still pending while the view awaits its own
        # call to the server.
        assert scenario["pendingHostResponseCount"] == 0
        assert scenario["nestedCall"]["id"] == 207
        assert scenario["nestedCall"]["result"]["content"] == [{"type": "text", "text": "server says hi via view"}]
