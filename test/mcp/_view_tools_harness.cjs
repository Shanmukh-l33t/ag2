// Copyright (c) 2026, AG2ai, Inc., AG2ai open-source projects maintainers and core contributors
//
// SPDX-License-Identifier: Apache-2.0

// Exercises the injected ag2ui runtime in a Node VM with a minimal DOM shim.
// Usage: node _view_tools_harness.cjs <runtime-script.js>
// Prints one JSON object with the wire messages and scenario assertions.
"use strict";

const fs = require("fs");
const vm = require("vm");

const source = fs.readFileSync(process.argv[2], "utf8");
const docListeners = {};
const fromView = [];
const results = {};

const parent = {
  postMessage(message) {
    const copy = JSON.parse(JSON.stringify(message));
    fromView.push(copy);
    if (copy.method === "ui/initialize" && copy.id !== undefined) {
      deliver({ jsonrpc: "2.0", id: copy.id, result: initializeResult(copy) });
    }
  },
};

function initializeResult(message) {
  results.capabilities = message.params.appCapabilities;
  return {
    protocolVersion: message.params.protocolVersion,
    hostInfo: { name: "test-host", version: "1" },
    hostCapabilities: { serverTools: {} },
    hostContext: { availableDisplayModes: ["inline", "fullscreen", "pip"] },
  };
}

const window = {
  parent,
  console,
  __listeners: {},
  addEventListener(type, fn) {
    (window.__listeners[type] = window.__listeners[type] || []).push(fn);
  },
};
window.window = window;

const document = {
  readyState: "loading",
  documentElement: { scrollWidth: 10, scrollHeight: 10 },
  addEventListener(type, fn) {
    (docListeners[type] = docListeners[type] || []).push(fn);
  },
};

const context = vm.createContext({
  window,
  document,
  console,
  Object,
  Array,
  Math,
  Promise,
  String,
  Number,
  JSON,
  Error,
  setTimeout,
  clearTimeout,
});

function deliver(message) {
  const copy = JSON.parse(JSON.stringify(message));
  for (const fn of window.__listeners.message || []) {
    fn({ source: parent, data: copy });
  }
}

async function flush() {
  for (let i = 0; i < 8; i += 1) {
    await new Promise((resolve) => setImmediate(resolve));
  }
}

function responsesFor(id) {
  return fromView.filter((message) => message.id === id && message.method === undefined);
}

function lastResponse(id) {
  const matches = responsesFor(id);
  return matches[matches.length - 1];
}

function notifications(method) {
  return fromView.filter((message) => message.method === method);
}

async function main() {
  vm.runInContext(source, context, { filename: "runtime.js" });
  await flush();

  const ag2ui = window.ag2ui;
  results.initializedBeforeDom = notifications("ui/notifications/initialized").length;
  results.capabilitiesBeforeDom = results.capabilities;
  results.registerToolType = typeof ag2ui.registerTool;

  const calls = [];
  ag2ui.registerTool(
    "select_post",
    {
      description: "Select a loaded post in this reader",
      inputSchema: {
        type: "object",
        properties: { id: { type: "integer", minimum: 1 } },
        required: ["id"],
        additionalProperties: false,
      },
    },
    async ({ id }) => {
      calls.push(id);
      await Promise.resolve();
      return { content: [{ type: "text", text: `Selected ${id}` }], structuredContent: { id } };
    },
  );
  ag2ui.registerTool(
    "explode",
    { description: "Fails without leaking details." },
    async () => {
      throw new Error("handler failed with token=private");
    },
  );
  ag2ui.registerTool(
    "ask_server",
    { description: "Calls a server tool while answering the host." },
    async () => {
      const result = await ag2ui.callTool("server_echo", { text: "hi" });
      return { content: [{ type: "text", text: `${result.content[0].text} via view` }] };
    },
  );

  // A host request arriving before DOMContentLoaded must wait for the freeze.
  deliver({ jsonrpc: "2.0", id: 100, method: "tools/list", params: {} });
  await flush();
  results.earlyListResponses = responsesFor(100).length;

  for (const fn of docListeners.DOMContentLoaded || []) {
    fn();
  }
  await flush();

  results.initializedAfterDom = notifications("ui/notifications/initialized").length;
  results.earlyList = lastResponse(100);
  results.lateRegistrationError = "";
  try {
    ag2ui.registerTool("too_late", {}, async () => ({ content: [] }));
  } catch (error) {
    results.lateRegistrationError = error.message;
  }

  deliver({ jsonrpc: "2.0", id: 101, method: "tools/list", params: {} });
  await flush();
  results.list = lastResponse(101);

  deliver({ jsonrpc: "2.0", id: 201, method: "tools/call", params: { name: "select_post", arguments: { id: 1 } } });
  deliver({ jsonrpc: "2.0", id: 202, method: "tools/call", params: { name: "select_post", arguments: { id: 2 } } });
  await flush();
  results.firstCall = lastResponse(201);
  results.secondCall = lastResponse(202);
  results.handlerCalls = calls;

  deliver({ jsonrpc: "2.0", id: 203, method: "tools/call", params: { name: "select_post", arguments: { id: 0 } } });
  deliver({ jsonrpc: "2.0", id: 204, method: "tools/call", params: { name: "nope", arguments: {} } });
  deliver({ jsonrpc: "2.0", id: 205, method: "tools/call", params: { name: "explode", arguments: {} } });
  await flush();
  results.invalidArguments = lastResponse(203);
  results.unknownTool = lastResponse(204);
  results.handlerFailure = lastResponse(205);

  deliver({ jsonrpc: "2.0", id: 206, method: "tools/call", params: { name: "select_post", arguments: { id: 3 } } });
  await flush();
  results.recoveredCall = lastResponse(206);

  deliver({ jsonrpc: "2.0", id: 207, method: "tools/call", params: { name: "ask_server", arguments: {} } });
  await flush();
  const serverRequest = fromView.find(
    (message) => message.method === "tools/call" && message.params && message.params.name === "server_echo",
  );
  results.serverRequest = serverRequest || null;
  results.pendingHostResponseCount = responsesFor(207).length;
  if (serverRequest) {
    deliver({
      jsonrpc: "2.0",
      id: serverRequest.id,
      result: { content: [{ type: "text", text: "server says hi" }] },
    });
    await flush();
  }
  results.nestedCall = lastResponse(207);

  process.stdout.write(JSON.stringify(results));
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
