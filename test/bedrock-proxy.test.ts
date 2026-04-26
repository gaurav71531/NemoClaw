// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

import { describe, it, expect } from "vitest";
import { EventEmitter } from "node:events";
import { setImmediate } from "node:timers";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const proxy = require("../scripts/bedrock-proxy.js");

const {
  translateRequestBody,
  buildBedrockRequestOptions,
  resolveCredentials,
  applyAuth,
  tokenMatches,
  parseEventStreamFrames,
  eventStreamFrameToSse,
  createRequestHandler,
  BEDROCK_ANTHROPIC_VERSION,
} = proxy;

function encodeEventStreamHeaders(headers: Record<string, string>): Buffer {
  const parts: Buffer[] = [];
  for (const [name, value] of Object.entries(headers)) {
    const nameBuf = Buffer.from(name, "utf8");
    const valueBuf = Buffer.from(value, "utf8");
    const part = Buffer.alloc(1 + nameBuf.length + 1 + 2 + valueBuf.length);
    let off = 0;
    part.writeUInt8(nameBuf.length, off);
    off += 1;
    nameBuf.copy(part, off);
    off += nameBuf.length;
    part.writeUInt8(7, off);
    off += 1;
    part.writeUInt16BE(valueBuf.length, off);
    off += 2;
    valueBuf.copy(part, off);
    parts.push(part);
  }
  return Buffer.concat(parts);
}

function encodeEventStreamFrame(headers: Record<string, string>, payload: Buffer): Buffer {
  const headersBuf = encodeEventStreamHeaders(headers);
  const totalLen = 12 + headersBuf.length + payload.length + 4;
  const buf = Buffer.alloc(totalLen);
  buf.writeUInt32BE(totalLen, 0);
  buf.writeUInt32BE(headersBuf.length, 4);
  buf.writeUInt32BE(0, 8);
  headersBuf.copy(buf, 12);
  payload.copy(buf, 12 + headersBuf.length);
  buf.writeUInt32BE(0, totalLen - 4);
  return buf;
}

function encodeAnthropicChunkFrame(event: Record<string, unknown>): Buffer {
  const inner = JSON.stringify(event);
  const wrapper = JSON.stringify({ bytes: Buffer.from(inner, "utf8").toString("base64") });
  return encodeEventStreamFrame(
    {
      ":message-type": "event",
      ":event-type": "chunk",
      ":content-type": "application/json",
    },
    Buffer.from(wrapper, "utf8"),
  );
}

describe("translateRequestBody", () => {
  it("strips model and stream and injects bedrock anthropic_version", () => {
    const out = translateRequestBody({
      model: "anthropic.claude-sonnet-4-6-20250929-v1:0",
      max_tokens: 256,
      messages: [{ role: "user", content: "hi" }],
      stream: true,
    });
    expect(out.model).toBeUndefined();
    expect(out.stream).toBeUndefined();
    expect(out.anthropic_version).toBe(BEDROCK_ANTHROPIC_VERSION);
    expect(out.max_tokens).toBe(256);
    expect(out.messages).toEqual([{ role: "user", content: "hi" }]);
  });

  it("overwrites a caller-supplied anthropic_version with the bedrock value", () => {
    const out = translateRequestBody({
      model: "x",
      anthropic_version: "2023-06-01",
      messages: [],
    });
    expect(out.anthropic_version).toBe(BEDROCK_ANTHROPIC_VERSION);
  });

  it("passes tool definitions through unchanged", () => {
    const tools = [{ name: "search", description: "d", input_schema: { type: "object" } }];
    const out = translateRequestBody({ model: "x", tools, messages: [] });
    expect(out.tools).toBe(tools);
  });
});

describe("buildBedrockRequestOptions", () => {
  it("URL-encodes the model id and targets the regional Bedrock host", () => {
    const opts = buildBedrockRequestOptions({
      modelId: "anthropic.claude-sonnet-4-6-20250929-v1:0",
      region: "us-west-2",
      body: "{}",
    });
    expect(opts.host).toBe("bedrock-runtime.us-west-2.amazonaws.com");
    expect(opts.path).toBe("/model/anthropic.claude-sonnet-4-6-20250929-v1%3A0/invoke");
    expect(opts.method).toBe("POST");
    expect(opts.service).toBe("bedrock");
    expect(opts.region).toBe("us-west-2");
    expect(opts.headers["content-type"]).toBe("application/json");
    expect(opts.headers.accept).toBe("application/json");
  });

  it("uses invoke-with-response-stream and the eventstream Accept header when stream is true", () => {
    const opts = buildBedrockRequestOptions({
      modelId: "anthropic.claude-haiku-4-5-20251001-v1:0",
      region: "us-east-1",
      body: "{}",
      stream: true,
    });
    expect(opts.path).toBe(
      "/model/anthropic.claude-haiku-4-5-20251001-v1%3A0/invoke-with-response-stream",
    );
    expect(opts.headers.accept).toBe("application/vnd.amazon.eventstream");
  });
});

describe("parseEventStreamFrames", () => {
  it("decodes a single frame and returns an empty remainder", () => {
    const frame = encodeEventStreamFrame(
      { ":message-type": "event", ":event-type": "chunk" },
      Buffer.from("payload-bytes"),
    );
    const { frames, remainder } = parseEventStreamFrames(frame);
    expect(frames).toHaveLength(1);
    expect(frames[0].headers[":message-type"]).toBe("event");
    expect(frames[0].headers[":event-type"]).toBe("chunk");
    expect(frames[0].payload.toString("utf8")).toBe("payload-bytes");
    expect(remainder.length).toBe(0);
  });

  it("decodes multiple frames concatenated in a single buffer", () => {
    const frame1 = encodeEventStreamFrame(
      { ":message-type": "event", ":event-type": "a" },
      Buffer.from("first"),
    );
    const frame2 = encodeEventStreamFrame(
      { ":message-type": "event", ":event-type": "b" },
      Buffer.from("second"),
    );
    const { frames, remainder } = parseEventStreamFrames(Buffer.concat([frame1, frame2]));
    expect(frames).toHaveLength(2);
    expect(frames[0].headers[":event-type"]).toBe("a");
    expect(frames[1].headers[":event-type"]).toBe("b");
    expect(remainder.length).toBe(0);
  });

  it("returns the trailing partial frame as remainder", () => {
    const frame = encodeEventStreamFrame({ ":message-type": "event" }, Buffer.from("payload"));
    const cut = 5;
    const { frames, remainder } = parseEventStreamFrames(frame.subarray(0, frame.length - cut));
    expect(frames).toHaveLength(0);
    expect(remainder.length).toBe(frame.length - cut);
  });

  it("throws on a frame with an impossibly small total length", () => {
    const buf = Buffer.alloc(12);
    buf.writeUInt32BE(8, 0);
    expect(() => parseEventStreamFrames(buf)).toThrow(/Invalid event stream frame length/);
  });
});

describe("eventStreamFrameToSse", () => {
  it("converts a chunk event into an Anthropic-shaped SSE block", () => {
    const frame = {
      headers: { ":message-type": "event", ":event-type": "chunk" },
      payload: Buffer.from(
        JSON.stringify({
          bytes: Buffer.from(
            JSON.stringify({ type: "content_block_delta", delta: { text: "hi" } }),
            "utf8",
          ).toString("base64"),
        }),
        "utf8",
      ),
    };
    const sse = eventStreamFrameToSse(frame);
    expect(sse).toMatch(/^event: content_block_delta\n/);
    expect(sse).toMatch(/data: \{"type":"content_block_delta"/);
    expect(sse).toMatch(/\n\n$/);
  });

  it("converts an exception event into an Anthropic-shaped error SSE block", () => {
    const frame = {
      headers: {
        ":message-type": "exception",
        ":exception-type": "validationException",
      },
      payload: Buffer.from(JSON.stringify({ message: "bad input" }), "utf8"),
    };
    const sse = eventStreamFrameToSse(frame);
    expect(sse).toMatch(/^event: error\n/);
    const data = JSON.parse(sse!.replace(/^event: error\ndata: /, "").trim());
    expect(data.error.type).toBe("validationException");
    expect(data.error.message).toBe("bad input");
  });

  it("returns null for unknown message types", () => {
    expect(
      eventStreamFrameToSse({ headers: { ":message-type": "weird" }, payload: Buffer.alloc(0) }),
    ).toBeNull();
  });
});

describe("resolveCredentials", () => {
  it("prefers BEDROCK_API_KEY (bearer) over SigV4 creds when both are present", () => {
    const creds = resolveCredentials({
      BEDROCK_API_KEY: "bk-abc",
      AWS_ACCESS_KEY_ID: "AKIA",
      AWS_SECRET_ACCESS_KEY: "secret",
    });
    expect(creds).toEqual({ type: "bearer", apiKey: "bk-abc" });
  });

  it("returns SigV4 creds with optional session token", () => {
    expect(
      resolveCredentials({
        AWS_ACCESS_KEY_ID: "AKIA",
        AWS_SECRET_ACCESS_KEY: "secret",
        AWS_SESSION_TOKEN: "tok",
      }),
    ).toEqual({
      type: "sigv4",
      accessKeyId: "AKIA",
      secretAccessKey: "secret",
      sessionToken: "tok",
    });
    expect(resolveCredentials({ AWS_ACCESS_KEY_ID: "AKIA", AWS_SECRET_ACCESS_KEY: "s" })).toEqual({
      type: "sigv4",
      accessKeyId: "AKIA",
      secretAccessKey: "s",
      sessionToken: undefined,
    });
  });

  it("returns null when neither auth path is configured", () => {
    expect(resolveCredentials({})).toBeNull();
    expect(resolveCredentials({ AWS_ACCESS_KEY_ID: "AKIA" })).toBeNull();
  });
});

describe("applyAuth", () => {
  it("attaches a Bearer header for bedrock api keys without signing", () => {
    const opts = buildBedrockRequestOptions({
      modelId: "m",
      region: "us-east-1",
      body: "{}",
    });
    const signed = applyAuth(opts, { type: "bearer", apiKey: "bk-abc" });
    expect(signed.headers.Authorization).toBe("Bearer bk-abc");
    expect(signed.headers["X-Amz-Date"]).toBeUndefined();
  });

  it("signs with SigV4 and produces the expected headers", () => {
    const opts = buildBedrockRequestOptions({
      modelId: "m",
      region: "us-east-1",
      body: "{}",
    });
    const signed = applyAuth(opts, {
      type: "sigv4",
      accessKeyId: "AKIA",
      secretAccessKey: "secret",
      sessionToken: "tok",
    });
    expect(signed.headers.Authorization).toMatch(/^AWS4-HMAC-SHA256 Credential=AKIA/);
    expect(signed.headers["X-Amz-Date"]).toMatch(/^\d{8}T\d{6}Z$/);
    expect(signed.headers["X-Amz-Security-Token"]).toBe("tok");
  });
});

describe("tokenMatches", () => {
  it("rejects mismatched length to avoid timingSafeEqual throwing", () => {
    expect(tokenMatches("abc", "abcd")).toBe(false);
  });

  it("accepts equal tokens and rejects different equal-length tokens", () => {
    expect(tokenMatches("abcdef", "abcdef")).toBe(true);
    expect(tokenMatches("abcdef", "abcxyz")).toBe(false);
  });

  it("rejects non-string inputs", () => {
    expect(tokenMatches(undefined, "abc")).toBe(false);
    expect(tokenMatches("abc", undefined)).toBe(false);
  });
});

class MockReq extends EventEmitter {
  constructor(
    public method: string,
    public url: string,
    public headers: Record<string, string>,
  ) {
    super();
  }
  destroy() {}
}

class MockRes extends EventEmitter {
  statusCode: number | null = null;
  headers: Record<string, string> | null = null;
  chunks: Buffer[] = [];
  ended = false;
  get writableEnded() {
    return this.ended;
  }
  writeHead(status: number, headers: Record<string, string>) {
    this.statusCode = status;
    this.headers = headers;
  }
  write(chunk: Buffer | string) {
    this.chunks.push(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk));
    return true;
  }
  end(chunk?: Buffer | string) {
    if (chunk !== undefined) this.write(chunk);
    this.ended = true;
  }
  body() {
    return Buffer.concat(this.chunks).toString("utf8");
  }
  json() {
    return JSON.parse(this.body());
  }
}

type UpRes = EventEmitter & {
  statusCode: number;
  headers: Record<string, string>;
  pause: () => void;
  resume: () => void;
  pipe: (r: MockRes) => void;
};

type UpReq = EventEmitter & {
  write: (b: string) => void;
  end: () => void;
  destroy: () => void;
};

function makeHandler(
  overrides: Record<string, unknown> = {},
  upstreamDefaults: { statusCode?: number; headers?: Record<string, string> } = {},
) {
  const captured: { options?: Record<string, unknown>; body?: string } = {};
  let lastUpRes: UpRes | null = null;
  let lastUpReq: UpReq | null = null;
  const httpsRequest = (options: Record<string, unknown>, cb: (res: UpRes) => void) => {
    captured.options = options;
    const upRes = new EventEmitter() as UpRes;
    upRes.statusCode = upstreamDefaults.statusCode ?? 200;
    upRes.headers = upstreamDefaults.headers ?? { "content-type": "application/json" };
    upRes.pause = () => {};
    upRes.resume = () => {};
    upRes.pipe = (target: MockRes) => {
      target.write(
        Buffer.from(JSON.stringify({ id: "msg_1", content: [{ type: "text", text: "ok" }] })),
      );
      target.end();
    };
    const upReq = new EventEmitter() as UpReq;
    upReq.write = (b: string) => {
      captured.body = b;
    };
    upReq.end = () => {
      setImmediate(() => cb(upRes));
    };
    upReq.destroy = () => {
      upReq.emit("close");
    };
    lastUpRes = upRes;
    lastUpReq = upReq;
    return upReq;
  };
  const deps = {
    token: "secret-token",
    region: "us-east-1",
    env: { AWS_ACCESS_KEY_ID: "AKIA", AWS_SECRET_ACCESS_KEY: "s" },
    modelCatalog: ["anthropic.claude-sonnet-4-6-20250929-v1:0"],
    httpsRequest,
    translateRequestBody,
    buildBedrockRequestOptions,
    resolveCredentials,
    applyAuth,
    ...overrides,
  };
  return {
    handler: createRequestHandler(deps),
    captured,
    upstream: () => ({ upRes: lastUpRes, upReq: lastUpReq }),
  };
}

async function dispatch(
  handler: ReturnType<typeof createRequestHandler>,
  req: MockReq,
  body?: unknown,
) {
  const res = new MockRes();
  handler(req as never, res as never);
  if (body !== undefined) {
    req.emit("data", Buffer.from(JSON.stringify(body)));
    req.emit("end");
  }
  await new Promise((resolve) => setImmediate(resolve));
  await new Promise((resolve) => setImmediate(resolve));
  return res;
}

describe("request handler", () => {
  it("serves /healthz without auth", async () => {
    const { handler } = makeHandler();
    const res = await dispatch(handler, new MockReq("GET", "/healthz", {}));
    expect(res.statusCode).toBe(200);
    expect(res.json()).toEqual({ status: "ok" });
  });

  it("serves /v1/models without auth (matches health-probe expectations)", async () => {
    const { handler } = makeHandler();
    const res = await dispatch(handler, new MockReq("GET", "/v1/models", {}));
    expect(res.statusCode).toBe(200);
    expect(res.json().data[0].id).toBe("anthropic.claude-sonnet-4-6-20250929-v1:0");
  });

  it("rejects /v1/messages without a valid x-api-key", async () => {
    const { handler } = makeHandler();
    const res = await dispatch(handler, new MockReq("POST", "/v1/messages", {}), {
      model: "x",
      messages: [],
    });
    expect(res.statusCode).toBe(401);
  });

  it("routes stream: true to Bedrock's invoke-with-response-stream URL", async () => {
    const { handler, captured, upstream } = makeHandler();
    const res = new MockRes();
    const req = new MockReq("POST", "/v1/messages", { "x-api-key": "secret-token" });
    handler(req as never, res as never);
    req.emit(
      "data",
      Buffer.from(
        JSON.stringify({
          model: "anthropic.claude-sonnet-4-6-20250929-v1:0",
          messages: [{ role: "user", content: "hi" }],
          stream: true,
        }),
      ),
    );
    req.emit("end");
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));

    expect(captured.options?.path).toMatch(/\/invoke-with-response-stream$/);
    expect((captured.options?.headers as Record<string, string>).accept).toBe(
      "application/vnd.amazon.eventstream",
    );
    const sentBody = JSON.parse(captured.body || "{}");
    expect(sentBody.stream).toBeUndefined();

    const { upRes } = upstream();
    expect(upRes).not.toBeNull();
    upRes!.emit(
      "data",
      encodeAnthropicChunkFrame({ type: "message_start", message: { id: "msg_1" } }),
    );
    upRes!.emit(
      "data",
      encodeAnthropicChunkFrame({
        type: "content_block_delta",
        index: 0,
        delta: { type: "text_delta", text: "hi" },
      }),
    );
    upRes!.emit("end");

    expect(res.statusCode).toBe(200);
    expect(res.headers!["content-type"]).toBe("text/event-stream");
    const body = res.body();
    expect(body).toContain("event: message_start\n");
    expect(body).toContain("event: content_block_delta\n");
    expect(body).toMatch(/data: \{"type":"message_start"/);
    expect(body).toMatch(/"text":"hi"/);
    expect(res.ended).toBe(true);
  });

  it("buffers partial event-stream frames split across chunks", async () => {
    const { handler, upstream } = makeHandler();
    const res = new MockRes();
    const req = new MockReq("POST", "/v1/messages", { "x-api-key": "secret-token" });
    handler(req as never, res as never);
    req.emit(
      "data",
      Buffer.from(
        JSON.stringify({
          model: "anthropic.claude-sonnet-4-6-20250929-v1:0",
          messages: [],
          stream: true,
        }),
      ),
    );
    req.emit("end");
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));

    const { upRes } = upstream();
    const frame = encodeAnthropicChunkFrame({ type: "message_stop" });
    upRes!.emit("data", frame.subarray(0, 5));
    expect(res.body()).toBe("");
    upRes!.emit("data", frame.subarray(5));
    upRes!.emit("end");

    expect(res.body()).toContain("event: message_stop\n");
  });

  it("forwards a non-200 streaming response as a JSON error", async () => {
    const { handler, upstream } = makeHandler(
      {},
      { statusCode: 400, headers: { "content-type": "application/json" } },
    );
    const res = new MockRes();
    const req = new MockReq("POST", "/v1/messages", { "x-api-key": "secret-token" });
    handler(req as never, res as never);
    req.emit(
      "data",
      Buffer.from(
        JSON.stringify({
          model: "anthropic.claude-sonnet-4-6-20250929-v1:0",
          messages: [],
          stream: true,
        }),
      ),
    );
    req.emit("end");
    await new Promise((r) => setImmediate(r));
    await new Promise((r) => setImmediate(r));

    const { upRes } = upstream();
    upRes!.emit("data", Buffer.from(JSON.stringify({ message: "ValidationException: bad model" })));
    upRes!.emit("end");

    expect(res.statusCode).toBe(400);
    expect(res.headers!["content-type"]).toBe("application/json");
    expect(res.body()).toContain("ValidationException");
  });

  it("rejects requests missing the model field", async () => {
    const { handler } = makeHandler();
    const res = await dispatch(
      handler,
      new MockReq("POST", "/v1/messages", { "x-api-key": "secret-token" }),
      { messages: [] },
    );
    expect(res.statusCode).toBe(400);
    expect(res.json().error.message).toMatch(/model/);
  });

  it("returns 500 when no AWS credentials are configured", async () => {
    const { handler } = makeHandler({ env: {} });
    const res = await dispatch(
      handler,
      new MockReq("POST", "/v1/messages", { "x-api-key": "secret-token" }),
      { model: "x", messages: [] },
    );
    expect(res.statusCode).toBe(500);
    expect(res.json().error.message).toMatch(/credentials/i);
  });

  it("translates a valid request and forwards the signed body to Bedrock", async () => {
    const { handler, captured } = makeHandler();
    const res = await dispatch(
      handler,
      new MockReq("POST", "/v1/messages", { "x-api-key": "secret-token" }),
      {
        model: "anthropic.claude-sonnet-4-6-20250929-v1:0",
        max_tokens: 64,
        messages: [{ role: "user", content: "hi" }],
      },
    );
    expect(res.statusCode).toBe(200);
    expect(captured.options?.host).toBe("bedrock-runtime.us-east-1.amazonaws.com");
    expect(captured.options?.path).toMatch(/^\/model\/.+\/invoke$/);
    const headers = captured.options?.headers as Record<string, string>;
    expect(headers.Authorization).toMatch(/^AWS4-HMAC-SHA256/);
    const sentBody = JSON.parse(captured.body || "{}");
    expect(sentBody.model).toBeUndefined();
    expect(sentBody.anthropic_version).toBe(BEDROCK_ANTHROPIC_VERSION);
    expect(sentBody.messages).toEqual([{ role: "user", content: "hi" }]);
  });

  it("returns 501 for batch endpoints", async () => {
    const { handler } = makeHandler();
    const res = await dispatch(
      handler,
      new MockReq("POST", "/v1/messages/batches", { "x-api-key": "secret-token" }),
      {},
    );
    expect(res.statusCode).toBe(501);
  });

  it("returns 404 for unknown routes", async () => {
    const { handler } = makeHandler();
    const res = await dispatch(
      handler,
      new MockReq("GET", "/unknown", { "x-api-key": "secret-token" }),
    );
    expect(res.statusCode).toBe(404);
  });
});
