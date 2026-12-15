const CORS_HEADERS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers": "Authorization, Content-Type, X-API-Key",
};

function jsonResponse(payload, status = 200) {
  return new Response(JSON.stringify(payload), {
    status,
    headers: {
      "Content-Type": "application/json",
      "Cache-Control": "no-store",
      ...CORS_HEADERS,
    },
  });
}

function safeEqual(a, b) {
  if (typeof a !== "string" || typeof b !== "string") return false;
  const enc = new TextEncoder();
  const ab = enc.encode(a);
  const bb = enc.encode(b);
  if (ab.length !== bb.length) return false;
  let diff = 0;
  for (let i = 0; i < ab.length; i++) {
    diff |= ab[i] ^ bb[i];
  }
  return diff === 0;
}

function extractBearer(request) {
  const auth = request.headers.get("Authorization") || "";
  if (auth.startsWith("Bearer ")) {
    return auth.slice(7).trim();
  }
  return (request.headers.get("X-API-Key") || "").trim();
}

export default {
  async fetch(request, env) {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    const url = new URL(request.url);

    // Registration endpoint called by run_qwen4.py when Kaggle starts a Quick Tunnel
    if (url.pathname === "/_register" && request.method === "POST") {
      const secret = request.headers.get("X-Admin-Secret") || "";
      if (!env.ADMIN_SECRET || !safeEqual(secret, env.ADMIN_SECRET)) {
        return jsonResponse(
          { error: { message: "Unauthorized", type: "auth_error" } },
          401
        );
      }

      let body;
      try {
        body = await request.json();
      } catch {
        return jsonResponse(
          { error: { message: "Invalid JSON body", type: "invalid_request_error" } },
          400
        );
      }

      const upstreamRaw = typeof body?.upstream === "string" ? body.upstream.trim() : "";
      let parsed;
      try {
        parsed = new URL(upstreamRaw);
      } catch {
        return jsonResponse(
          { error: { message: "Invalid upstream URL", type: "invalid_request_error" } },
          400
        );
      }
      if (parsed.protocol !== "https:" || !parsed.hostname.endsWith(".trycloudflare.com")) {
        return jsonResponse(
          {
            error: {
              message: "Upstream must be an https://*.trycloudflare.com URL",
              type: "invalid_request_error",
            },
          },
          400
        );
      }

      const record = {
        url: `${parsed.protocol}//${parsed.host}`,
        updated_at: new Date().toISOString(),
      };
      await env.QWEN4_KV.put("upstream", JSON.stringify(record));
      return jsonResponse({ status: "ok", updated_at: record.updated_at }, 200);
    }

    // Public status endpoint (does not reveal the upstream URL)
    if ((url.pathname === "/" || url.pathname === "/_status") && request.method === "GET") {
      const record = await env.QWEN4_KV.get("upstream", "json");
      return jsonResponse({
        service: "qwen4-api",
        endpoint: "/v1",
        upstream_configured: Boolean(record?.url),
        updated_at: record?.updated_at || null,
      });
    }

    // Health check probes upstream /health without exposing upstream URL
    if (url.pathname === "/health" && request.method === "GET") {
      const record = await env.QWEN4_KV.get("upstream", "json");
      if (!record?.url) {
        return jsonResponse({ status: "offline", detail: "no upstream registered" }, 503);
      }
      try {
        const resp = await fetch(`${record.url}/health`, {
          headers: env.API_KEY ? { Authorization: `Bearer ${env.API_KEY}` } : {},
        });
        if (!resp.ok) {
          return jsonResponse({ status: "offline", upstream_status: resp.status }, 503);
        }
        const data = await resp.json().catch(() => ({ status: "ok" }));
        return jsonResponse({ status: data.status || "ok", updated_at: record.updated_at }, 200);
      } catch {
        return jsonResponse({ status: "offline", detail: "upstream unreachable" }, 503);
      }
    }

    // Require Bearer API key for all /v1/* routes
    if (!url.pathname.startsWith("/v1")) {
      return jsonResponse({ error: { message: "Not found", type: "not_found" } }, 404);
    }

    const token = extractBearer(request);
    if (!env.API_KEY || !safeEqual(token, env.API_KEY)) {
      return jsonResponse(
        { error: { message: "Unauthorized", type: "auth_error" } },
        401
      );
    }

    const record = await env.QWEN4_KV.get("upstream", "json");
    if (!record?.url) {
      return jsonResponse(
        {
          error: {
            message: "Kaggle Qwen4 backend is offline or still booting.",
            type: "server_error",
          },
        },
        503
      );
    }

    const targetUrl = `${record.url}${url.pathname}${url.search}`;
    const fwdHeaders = new Headers();
    const ct = request.headers.get("Content-Type");
    if (ct) fwdHeaders.set("Content-Type", ct);
    const accept = request.headers.get("Accept");
    if (accept) fwdHeaders.set("Accept", accept);
    fwdHeaders.set("Authorization", `Bearer ${env.API_KEY}`);

    try {
      const upstreamResp = await fetch(targetUrl, {
        method: request.method,
        headers: fwdHeaders,
        body: request.method === "GET" || request.method === "HEAD" ? undefined : request.body,
      });

      if (upstreamResp.status === 530) {
        return jsonResponse(
          {
            error: {
              message: "Upstream Kaggle Quick Tunnel is down or restarting (530).",
              type: "server_error",
            },
          },
          503
        );
      }

      const respHeaders = new Headers(upstreamResp.headers);
      for (const [k, v] of Object.entries(CORS_HEADERS)) {
        respHeaders.set(k, v);
      }
      respHeaders.set("Cache-Control", "no-cache");
      return new Response(upstreamResp.body, {
        status: upstreamResp.status,
        statusText: upstreamResp.statusText,
        headers: respHeaders,
      });
    } catch {
      return jsonResponse(
        {
          error: {
            message: "Upstream Kaggle backend unreachable.",
            type: "server_error",
          },
        },
        503
      );
    }
  },
};
