/**
 * Distributed tool execution: run the agent loop on one VM, execute tools on another.
 *
 * Architecture:
 * - ToolServer runs on the "tool VM" with locally-registered AgentTools.
 *   It listens for HTTP requests and executes tools, streaming results back as NDJSON.
 * - createRemoteTools() runs on the "agent VM" and returns AgentTool[] proxies
 *   that forward execute() calls to the remote ToolServer over HTTP.
 *
 * The agent loop sees normal AgentTool objects and doesn't know they're remote.
 *
 * Protocol:
 *   GET  /tools           → JSON array of RemoteToolDefinition (tool metadata)
 *   POST /execute         → NDJSON stream of ToolExecutionEvent (updates + final result)
 *
 * @example
 * ```typescript
 * // On the tool VM (has filesystem, shell, etc.)
 * const server = new ToolServer(codingTools);
 * await server.start({ port: 9820 });
 *
 * // On the agent VM (has LLM access)
 * const tools = await createRemoteTools("http://tool-vm:9820");
 * agent.setTools(tools);
 * await agent.prompt("Read the file at /app/src/index.ts");
 * // The read tool executes on the tool VM, result streams back
 * ```
 */

import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import type { AgentTool, AgentToolResult, AgentToolUpdateCallback } from "./types.js";

// ============================================================================
// Protocol Types
// ============================================================================

/** Tool metadata sent from server to client (no execute function). */
export interface RemoteToolDefinition {
	name: string;
	label: string;
	description: string;
	parameters: unknown;
}

/** Request body for POST /execute. */
export interface ToolExecutionRequest {
	toolCallId: string;
	toolName: string;
	args: unknown;
}

/** NDJSON events streamed back from POST /execute. */
export type ToolExecutionEvent =
	| { type: "update"; partialResult: AgentToolResult<unknown> }
	| { type: "result"; result: AgentToolResult<unknown> }
	| { type: "error"; message: string };

// ============================================================================
// ToolServer — runs on the tool execution VM
// ============================================================================

export interface ToolServerOptions {
	/** Port to listen on. Default: 9820. */
	port?: number;
	/** Hostname to bind to. Default: "0.0.0.0". */
	hostname?: string;
	/**
	 * Optional authentication token. When set, clients must send
	 * `Authorization: Bearer <token>` on every request.
	 */
	authToken?: string;
}

/**
 * HTTP server that exposes locally-registered AgentTools for remote execution.
 *
 * Endpoints:
 *   GET  /tools   — returns tool metadata (name, label, description, parameters)
 *   POST /execute — executes a tool call, streams NDJSON updates + final result
 */
export class ToolServer {
	private tools: Map<string, AgentTool<any>>;
	private server: Server | null = null;
	private authToken: string | undefined;

	constructor(tools: AgentTool<any>[]) {
		this.tools = new Map(tools.map((t) => [t.name, t]));
	}

	/** Replace the registered tool set at runtime. */
	setTools(tools: AgentTool<any>[]) {
		this.tools = new Map(tools.map((t) => [t.name, t]));
	}

	/** Start listening. Resolves once the server is ready. */
	start(options: ToolServerOptions = {}): Promise<{ port: number; hostname: string }> {
		const port = options.port ?? 9820;
		const hostname = options.hostname ?? "0.0.0.0";
		this.authToken = options.authToken;

		return new Promise((resolve, reject) => {
			this.server = createServer((req, res) => {
				void this.handleRequest(req, res);
			});

			this.server.on("error", reject);

			this.server.listen(port, hostname, () => {
				resolve({ port, hostname });
			});
		});
	}

	/** Gracefully shut down the server. */
	stop(): Promise<void> {
		return new Promise((resolve) => {
			if (!this.server) {
				resolve();
				return;
			}
			this.server.close(() => resolve());
		});
	}

	private async handleRequest(req: IncomingMessage, res: ServerResponse): Promise<void> {
		// CORS preflight
		if (req.method === "OPTIONS") {
			res.writeHead(204, corsHeaders());
			res.end();
			return;
		}

		// Auth check
		if (this.authToken) {
			const auth = req.headers.authorization;
			if (auth !== `Bearer ${this.authToken}`) {
				sendJson(res, 401, { error: "Unauthorized" });
				return;
			}
		}

		const url = new URL(req.url ?? "/", `http://${req.headers.host ?? "localhost"}`);

		if (req.method === "GET" && url.pathname === "/tools") {
			this.handleGetTools(res);
			return;
		}

		if (req.method === "POST" && url.pathname === "/execute") {
			await this.handleExecute(req, res);
			return;
		}

		sendJson(res, 404, { error: "Not found" });
	}

	private handleGetTools(res: ServerResponse): void {
		const definitions: RemoteToolDefinition[] = [];
		for (const tool of this.tools.values()) {
			definitions.push({
				name: tool.name,
				label: tool.label,
				description: tool.description,
				parameters: tool.parameters,
			});
		}
		sendJson(res, 200, definitions);
	}

	private async handleExecute(req: IncomingMessage, res: ServerResponse): Promise<void> {
		let body: ToolExecutionRequest;
		try {
			body = (await readJsonBody(req)) as ToolExecutionRequest;
		} catch {
			sendJson(res, 400, { error: "Invalid JSON body" });
			return;
		}

		const tool = this.tools.get(body.toolName);
		if (!tool) {
			sendJson(res, 404, { error: `Tool not found: ${body.toolName}` });
			return;
		}

		// Stream NDJSON
		res.writeHead(200, {
			...corsHeaders(),
			"Content-Type": "application/x-ndjson",
			"Cache-Control": "no-cache",
			Connection: "keep-alive",
		});

		const writeEvent = (event: ToolExecutionEvent) => {
			res.write(`${JSON.stringify(event)}\n`);
		};

		// Create an abort controller tied to connection close
		const abortController = new AbortController();
		req.on("close", () => abortController.abort());

		const onUpdate: AgentToolUpdateCallback = (partialResult) => {
			writeEvent({ type: "update", partialResult });
		};

		try {
			const result = await tool.execute(body.toolCallId, body.args, abortController.signal, onUpdate);
			writeEvent({ type: "result", result });
		} catch (err) {
			writeEvent({ type: "error", message: err instanceof Error ? err.message : String(err) });
		}

		res.end();
	}
}

// ============================================================================
// Remote Tool Proxies — runs on the agent loop VM
// ============================================================================

export interface RemoteToolsOptions {
	/**
	 * Base URL of the ToolServer (e.g., "http://tool-vm:9820").
	 */
	serverUrl: string;
	/**
	 * Optional auth token. Sent as `Authorization: Bearer <token>`.
	 */
	authToken?: string;
	/**
	 * Request timeout in milliseconds for fetching tool definitions.
	 * Default: 10000 (10 seconds).
	 */
	connectTimeoutMs?: number;
}

/**
 * Connect to a remote ToolServer and return AgentTool[] proxies.
 *
 * Each returned tool has the same name, label, description, and parameters
 * as the remote tool, but its `execute()` forwards the call over HTTP
 * and streams back updates and the final result.
 *
 * @example
 * ```typescript
 * const tools = await createRemoteTools({ serverUrl: "http://tool-vm:9820" });
 * agent.setTools(tools);
 * ```
 */
export async function createRemoteTools(options: RemoteToolsOptions): Promise<AgentTool<any>[]> {
	const { serverUrl, authToken, connectTimeoutMs = 10_000 } = options;
	const baseUrl = serverUrl.replace(/\/+$/, "");

	// Fetch tool definitions from the server
	const headers: Record<string, string> = {};
	if (authToken) headers.Authorization = `Bearer ${authToken}`;

	const response = await fetch(`${baseUrl}/tools`, {
		headers,
		signal: AbortSignal.timeout(connectTimeoutMs),
	});

	if (!response.ok) {
		const text = await response.text().catch(() => "");
		throw new Error(
			`Failed to fetch remote tools: ${response.status} ${response.statusText}${text ? ` - ${text}` : ""}`,
		);
	}

	const definitions = (await response.json()) as RemoteToolDefinition[];

	// Create proxy AgentTool for each remote tool
	return definitions.map((def) => createRemoteToolProxy(def, baseUrl, authToken));
}

function createRemoteToolProxy(definition: RemoteToolDefinition, baseUrl: string, authToken?: string): AgentTool<any> {
	return {
		name: definition.name,
		label: definition.label,
		description: definition.description,
		parameters: definition.parameters as any,

		async execute(
			toolCallId: string,
			args: unknown,
			signal?: AbortSignal,
			onUpdate?: AgentToolUpdateCallback,
		): Promise<AgentToolResult<any>> {
			const headers: Record<string, string> = { "Content-Type": "application/json" };
			if (authToken) headers.Authorization = `Bearer ${authToken}`;

			const body: ToolExecutionRequest = { toolCallId, toolName: definition.name, args };

			const response = await fetch(`${baseUrl}/execute`, {
				method: "POST",
				headers,
				body: JSON.stringify(body),
				signal,
			});

			if (!response.ok) {
				const text = await response.text().catch(() => "");
				throw new Error(`Remote tool execution failed: ${response.status}${text ? ` - ${text}` : ""}`);
			}

			// Parse NDJSON stream
			const reader = response.body!.getReader();
			const decoder = new TextDecoder();
			let buffer = "";
			let finalResult: AgentToolResult<any> | undefined;
			let errorMessage: string | undefined;

			while (true) {
				const { done, value } = await reader.read();
				if (done) break;

				buffer += decoder.decode(value, { stream: true });
				const lines = buffer.split("\n");
				buffer = lines.pop() || "";

				for (const line of lines) {
					if (!line.trim()) continue;
					const event = JSON.parse(line) as ToolExecutionEvent;

					switch (event.type) {
						case "update":
							onUpdate?.(event.partialResult);
							break;
						case "result":
							finalResult = event.result;
							break;
						case "error":
							errorMessage = event.message;
							break;
					}
				}
			}

			// Process any remaining buffer
			if (buffer.trim()) {
				const event = JSON.parse(buffer) as ToolExecutionEvent;
				if (event.type === "result") finalResult = event.result;
				else if (event.type === "error") errorMessage = event.message;
				else if (event.type === "update") onUpdate?.(event.partialResult);
			}

			if (errorMessage) {
				throw new Error(errorMessage);
			}

			if (!finalResult) {
				throw new Error("Remote tool execution ended without a result");
			}

			return finalResult;
		},
	};
}

// ============================================================================
// HTTP Helpers
// ============================================================================

function corsHeaders(): Record<string, string> {
	return {
		"Access-Control-Allow-Origin": "*",
		"Access-Control-Allow-Methods": "GET, POST, OPTIONS",
		"Access-Control-Allow-Headers": "Content-Type, Authorization",
	};
}

function sendJson(res: ServerResponse, status: number, body: unknown): void {
	res.writeHead(status, { ...corsHeaders(), "Content-Type": "application/json" });
	res.end(JSON.stringify(body));
}

function readJsonBody(req: IncomingMessage): Promise<unknown> {
	return new Promise((resolve, reject) => {
		const chunks: Buffer[] = [];
		req.on("data", (chunk: Buffer) => chunks.push(chunk));
		req.on("end", () => {
			try {
				resolve(JSON.parse(Buffer.concat(chunks).toString("utf-8")));
			} catch (err) {
				reject(err);
			}
		});
		req.on("error", reject);
	});
}
