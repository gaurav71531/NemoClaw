#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * Anthropic-Messages → AWS Bedrock translating proxy.
 *
 * Accepts the request shape NemoClaw sends to a `compatible-anthropic-endpoint`
 * (POST /v1/messages with x-api-key and an Anthropic body), rewrites it to
 * Bedrock's InvokeModel API, signs with SigV4 (or forwards a Bedrock API key
 * as Bearer), and returns the Bedrock response unchanged — Bedrock returns
 * Anthropic-shaped JSON for Anthropic models, so the response body needs no
 * translation.
 *
 * Streaming (`stream: true`) is supported by routing to Bedrock's
 * invoke-with-response-stream API and translating its binary
 * vnd.amazon.eventstream frames into Anthropic SSE events. CRC32 fields in the
 * frames are not verified — TLS already guarantees transport integrity.
 *
 * Env:
 *   BEDROCK_PROXY_TOKEN         — required, x-api-key value the proxy validates
 *   NEMOCLAW_BEDROCK_PROXY_PORT — listen port (default: 11436)
 *   AWS_REGION / AWS_DEFAULT_REGION — Bedrock region (default: us-east-1)
 *   BEDROCK_API_KEY             — if set, used as Authorization: Bearer (skips SigV4)
 *   AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN — SigV4 creds
 */

const crypto = require("crypto");
const http = require("http");
const https = require("https");
const aws4 = require("aws4");

const BEDROCK_ANTHROPIC_VERSION = "bedrock-2023-05-31";

function translateRequestBody(input) {
  const out = { anthropic_version: BEDROCK_ANTHROPIC_VERSION };
  for (const [key, value] of Object.entries(input)) {
    if (key === "model" || key === "anthropic_version" || key === "stream") continue;
    out[key] = value;
  }
  return out;
}

function buildBedrockRequestOptions({ modelId, region, body, stream = false }) {
  const action = stream ? "invoke-with-response-stream" : "invoke";
  const accept = stream ? "application/vnd.amazon.eventstream" : "application/json";
  return {
    host: `bedrock-runtime.${region}.amazonaws.com`,
    path: `/model/${encodeURIComponent(modelId)}/${action}`,
    method: "POST",
    headers: {
      "content-type": "application/json",
      accept,
    },
    body,
    service: "bedrock",
    region,
  };
}

const EVENT_STREAM_PRELUDE_BYTES = 12;
const EVENT_STREAM_TRAILER_BYTES = 4;
const EVENT_STREAM_HEADER_TYPE_STRING = 7;
const EVENT_STREAM_MAX_FRAME_BYTES = 16 * 1024 * 1024;

function parseEventStreamHeaders(buffer, start, end) {
  const headers = {};
  let h = start;
  while (h < end) {
    const nameLen = buffer.readUInt8(h);
    h += 1;
    if (h + nameLen > end) break;
    const name = buffer.toString("utf8", h, h + nameLen);
    h += nameLen;
    if (h >= end) break;
    const type = buffer.readUInt8(h);
    h += 1;
    if (type !== EVENT_STREAM_HEADER_TYPE_STRING) break;
    if (h + 2 > end) break;
    const valLen = buffer.readUInt16BE(h);
    h += 2;
    if (h + valLen > end) break;
    headers[name] = buffer.toString("utf8", h, h + valLen);
    h += valLen;
  }
  return headers;
}

function parseEventStreamFrames(buffer) {
  const frames = [];
  let offset = 0;
  while (buffer.length - offset >= EVENT_STREAM_PRELUDE_BYTES) {
    const totalLen = buffer.readUInt32BE(offset);
    if (totalLen < EVENT_STREAM_PRELUDE_BYTES + EVENT_STREAM_TRAILER_BYTES) {
      throw new Error(`Invalid event stream frame length: ${totalLen}`);
    }
    if (totalLen > EVENT_STREAM_MAX_FRAME_BYTES) {
      throw new Error(`Event stream frame exceeds size limit: ${totalLen}`);
    }
    if (buffer.length - offset < totalLen) break;
    const headersLen = buffer.readUInt32BE(offset + 4);
    const headersStart = offset + EVENT_STREAM_PRELUDE_BYTES;
    const payloadStart = headersStart + headersLen;
    const payloadEnd = offset + totalLen - EVENT_STREAM_TRAILER_BYTES;
    if (payloadStart > payloadEnd) {
      throw new Error("Invalid event stream headers length");
    }
    frames.push({
      headers: parseEventStreamHeaders(buffer, headersStart, payloadStart),
      payload: buffer.subarray(payloadStart, payloadEnd),
    });
    offset += totalLen;
  }
  return { frames, remainder: buffer.subarray(offset) };
}

function eventStreamFrameToSse(frame) {
  const messageType = frame.headers[":message-type"];
  if (messageType === "event") {
    let wrapper;
    try {
      wrapper = JSON.parse(frame.payload.toString("utf8"));
    } catch {
      return null;
    }
    if (typeof wrapper.bytes !== "string") return null;
    const decoded = Buffer.from(wrapper.bytes, "base64").toString("utf8");
    let event;
    try {
      event = JSON.parse(decoded);
    } catch {
      return null;
    }
    const eventType = typeof event.type === "string" ? event.type : "message";
    return `event: ${eventType}\ndata: ${decoded}\n\n`;
  }
  if (messageType === "exception" || messageType === "error") {
    const exceptionType =
      frame.headers[":exception-type"] || frame.headers[":error-code"] || "api_error";
    let message = frame.payload.toString("utf8");
    try {
      const parsed = JSON.parse(message);
      if (parsed && typeof parsed.message === "string") message = parsed.message;
    } catch {
      // Leave as raw string.
    }
    const errorEvent = JSON.stringify({
      type: "error",
      error: { type: exceptionType, message },
    });
    return `event: error\ndata: ${errorEvent}\n\n`;
  }
  return null;
}

function resolveCredentials(env) {
  if (env.BEDROCK_API_KEY) {
    return { type: "bearer", apiKey: env.BEDROCK_API_KEY };
  }
  if (env.AWS_ACCESS_KEY_ID && env.AWS_SECRET_ACCESS_KEY) {
    return {
      type: "sigv4",
      accessKeyId: env.AWS_ACCESS_KEY_ID,
      secretAccessKey: env.AWS_SECRET_ACCESS_KEY,
      sessionToken: env.AWS_SESSION_TOKEN || undefined,
    };
  }
  return null;
}

function applyAuth(options, credentials) {
  if (credentials.type === "bearer") {
    options.headers.Authorization = `Bearer ${credentials.apiKey}`;
    return options;
  }
  return aws4.sign(options, {
    accessKeyId: credentials.accessKeyId,
    secretAccessKey: credentials.secretAccessKey,
    sessionToken: credentials.sessionToken,
  });
}

function tokenMatches(received, expected) {
  if (typeof received !== "string" || typeof expected !== "string") return false;
  if (received.length !== expected.length) return false;
  return crypto.timingSafeEqual(Buffer.from(received), Buffer.from(expected));
}

function errorResponse(type, message) {
  return JSON.stringify({ type: "error", error: { type, message } });
}

function writeError(res, status, type, message) {
  res.writeHead(status, { "content-type": "application/json" });
  res.end(errorResponse(type, message));
}

function readJsonBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let total = 0;
    const limit = 8 * 1024 * 1024;
    req.on("data", (chunk) => {
      total += chunk.length;
      if (total > limit) {
        reject(new Error("payload too large"));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on("end", () => {
      try {
        resolve(JSON.parse(Buffer.concat(chunks).toString("utf8")));
      } catch (err) {
        reject(err);
      }
    });
    req.on("error", reject);
  });
}

function forwardUnary({ res, deps, options, body }) {
  const upstream = deps.httpsRequest(options, (upRes) => {
    res.writeHead(upRes.statusCode || 502, {
      "content-type": upRes.headers["content-type"] || "application/json",
    });
    upRes.pipe(res);
  });
  upstream.on("error", (err) => {
    writeError(res, 502, "api_error", `Bedrock request failed: ${err.message}`);
  });
  upstream.write(body);
  upstream.end();
}

function forwardStreamUpstream({ res, upRes }) {
  let pending = Buffer.alloc(0);
  let parseError = null;
  upRes.on("data", (chunk) => {
    if (parseError) return;
    pending = Buffer.concat([pending, chunk]);
    let result;
    try {
      result = parseEventStreamFrames(pending);
    } catch (err) {
      parseError = err;
      const errorEvent = JSON.stringify({
        type: "error",
        error: { type: "api_error", message: `Malformed Bedrock event stream: ${err.message}` },
      });
      res.write(`event: error\ndata: ${errorEvent}\n\n`);
      res.end();
      return;
    }
    pending = result.remainder;
    let backpressured = false;
    for (const frame of result.frames) {
      const sse = eventStreamFrameToSse(frame);
      if (!sse) continue;
      if (!res.write(sse)) backpressured = true;
    }
    if (backpressured) {
      upRes.pause();
      res.once("drain", () => upRes.resume());
    }
  });
  upRes.on("end", () => {
    if (!parseError) res.end();
  });
  upRes.on("error", (err) => {
    if (parseError) return;
    const errorEvent = JSON.stringify({
      type: "error",
      error: { type: "api_error", message: err.message },
    });
    res.write(`event: error\ndata: ${errorEvent}\n\n`);
    res.end();
  });
}

function forwardStreamErrorBody({ res, upRes }) {
  const chunks = [];
  upRes.on("data", (chunk) => chunks.push(chunk));
  upRes.on("end", () => {
    res.writeHead(upRes.statusCode || 502, {
      "content-type": upRes.headers["content-type"] || "application/json",
    });
    res.end(Buffer.concat(chunks));
  });
}

function forwardStream({ req, res, deps, options, body }) {
  const upstream = deps.httpsRequest(options, (upRes) => {
    if (upRes.statusCode !== 200) {
      forwardStreamErrorBody({ res, upRes });
      return;
    }
    res.writeHead(200, {
      "content-type": "text/event-stream",
      "cache-control": "no-cache",
      connection: "keep-alive",
    });
    forwardStreamUpstream({ res, upRes });
  });
  upstream.on("error", (err) => {
    writeError(res, 502, "api_error", `Bedrock request failed: ${err.message}`);
  });
  req.on("close", () => {
    if (!res.writableEnded) upstream.destroy();
  });
  upstream.write(body);
  upstream.end();
}

function handleMessages({ req, res, deps }) {
  readJsonBody(req).then(
    (parsed) => {
      const modelId = parsed && typeof parsed.model === "string" ? parsed.model : null;
      if (!modelId) {
        writeError(res, 400, "invalid_request_error", "Missing required field: model");
        return;
      }
      const credentials = deps.resolveCredentials(deps.env);
      if (!credentials) {
        writeError(
          res,
          500,
          "authentication_error",
          "No AWS credentials available. Set BEDROCK_API_KEY, or AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY.",
        );
        return;
      }
      const stream = parsed.stream === true;
      const body = JSON.stringify(deps.translateRequestBody(parsed));
      const options = deps.applyAuth(
        deps.buildBedrockRequestOptions({ modelId, region: deps.region, body, stream }),
        credentials,
      );
      const forward = stream ? forwardStream : forwardUnary;
      forward({ req, res, deps, options, body });
    },
    (err) => {
      writeError(res, 400, "invalid_request_error", `Invalid JSON body: ${err.message}`);
    },
  );
}

function createRequestHandler(deps) {
  return function handler(req, res) {
    if (req.method === "GET" && (req.url === "/healthz" || req.url === "/v1/models")) {
      res.writeHead(200, { "content-type": "application/json" });
      res.end(
        req.url === "/healthz"
          ? JSON.stringify({ status: "ok" })
          : JSON.stringify({ data: deps.modelCatalog.map((id) => ({ id, name: id })) }),
      );
      return;
    }
    if (!tokenMatches(req.headers["x-api-key"], deps.token)) {
      writeError(res, 401, "authentication_error", "Invalid or missing x-api-key");
      return;
    }
    if (req.method === "POST" && req.url === "/v1/messages") {
      handleMessages({ req, res, deps });
      return;
    }
    if (
      req.method === "POST" &&
      (req.url === "/v1/messages/batches" || req.url.startsWith("/v1/messages/batches/"))
    ) {
      writeError(
        res,
        501,
        "not_implemented",
        "Batch endpoints are not supported by the Bedrock proxy.",
      );
      return;
    }
    writeError(res, 404, "not_found", `Unknown route: ${req.method} ${req.url}`);
  };
}

const DEFAULT_MODEL_CATALOG = [
  "anthropic.claude-sonnet-4-6-20250929-v1:0",
  "anthropic.claude-opus-4-1-20250805-v1:0",
  "anthropic.claude-haiku-4-5-20251001-v1:0",
];

/**
 * @param {{
 *   token: string,
 *   region: string,
 *   env?: NodeJS.ProcessEnv,
 *   modelCatalog?: string[],
 *   httpsRequest?: typeof https.request,
 * }} options
 */
function createServer(options) {
  const {
    token,
    region,
    env = process.env,
    modelCatalog = DEFAULT_MODEL_CATALOG,
    httpsRequest = https.request,
  } = options;
  if (!token) throw new Error("token is required");
  if (!region) throw new Error("region is required");
  const deps = {
    token,
    region,
    env,
    modelCatalog,
    httpsRequest,
    translateRequestBody,
    buildBedrockRequestOptions,
    resolveCredentials,
    applyAuth,
  };
  return http.createServer(createRequestHandler(deps));
}

module.exports = {
  translateRequestBody,
  buildBedrockRequestOptions,
  resolveCredentials,
  applyAuth,
  tokenMatches,
  parseEventStreamFrames,
  eventStreamFrameToSse,
  createRequestHandler,
  createServer,
  DEFAULT_MODEL_CATALOG,
  BEDROCK_ANTHROPIC_VERSION,
};

if (require.main === module) {
  const token = process.env.BEDROCK_PROXY_TOKEN;
  if (!token) {
    console.error("BEDROCK_PROXY_TOKEN required");
    process.exit(1);
  }
  const port = parseInt(process.env.NEMOCLAW_BEDROCK_PROXY_PORT || "11436", 10);
  const region = process.env.AWS_REGION || process.env.AWS_DEFAULT_REGION || "us-east-1";
  const server = createServer({ token, region });
  server.listen(port, "0.0.0.0", () => {
    console.log(
      `bedrock-proxy listening on 0.0.0.0:${port} -> bedrock-runtime.${region}.amazonaws.com`,
    );
    const authMode = process.env.BEDROCK_API_KEY ? "Bearer (BEDROCK_API_KEY)" : "SigV4";
    console.log(`auth mode: ${authMode}`);
  });
}
