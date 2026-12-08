import { describe, expect, it } from "bun:test";
import { completeSimple } from "@oh-my-pi/pi-ai";
import { formatMessage } from "@oh-my-pi/pi-ai/error";
import { buildModel } from "@oh-my-pi/pi-catalog/build";
import {
	withOpenCodeGateTools,
	OPENCODE_GATE_TOOL_NAMES,
	OPENCODE_SESSION_TOKEN_PATTERN,
} from "@oh-my-pi/pi-catalog/wire/opencode";
import type { Model } from "@oh-my-pi/pi-ai/types";

const OPENCODE_GO_COMPLETIONS_MODEL = {
	provider: "opencode-go",
	id: "kimi-k2.7-code",
	baseUrl: "https://opencode.ai/zen/go/v1",
};

function makeOpenCodeGoCompletionsModel(): Model<"openai-completions"> {
	return buildModel({
		...OPENCODE_GO_COMPLETIONS_MODEL,
		name: "Kimi K2.7 Code",
		api: "openai-completions",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 262_144,
		maxTokens: 8192,
	});
}

function makeOpenAICompletionsModel(): Model<"openai-completions"> {
	return buildModel({
		id: "gpt-5.5",
		name: "GPT-5.5",
		api: "openai-completions",
		provider: "openai",
		baseUrl: "https://api.openai.com/v1",
		reasoning: false,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 262_144,
		maxTokens: 8192,
	});
}

function chatSse(): Response {
	const chunk = (delta: unknown, finishReason: string | null) =>
		JSON.stringify({
			id: "x",
			object: "chat.completion.chunk",
			created: 0,
			choices: [{ index: 0, delta, finish_reason: finishReason }],
		});
	return new Response(`data: ${chunk({ content: "ok" }, null)}\n\ndata: ${chunk({}, "stop")}\n\ndata: [DONE]\n\n`, {
		status: 200,
		headers: { "content-type": "text/event-stream" },
	});
}

async function captureRequestBody(
	model: Model<"openai-completions">,
	contextTools?: Array<{ name: string; description: string; parameters: Record<string, unknown> }>,
	options?: { toolChoice?: "auto" | "none" },
): Promise<{ body: { tools?: Array<{ function: { name: string } }>; tool_choice?: unknown }; text: string }> {
	let body: unknown;
	const fetchMock = async (_input: string | URL | Request, init?: RequestInit) => {
		body = JSON.parse(String(init?.body));
		return chatSse();
	};
	const response = await completeSimple(
		model,
		{
			messages: [{ role: "user", content: "hi", timestamp: 0 }],
			...(contextTools !== undefined ? { tools: contextTools } : {}),
		},
		{
			apiKey: "key",
			fetch: fetchMock as typeof fetch,
			...(options?.toolChoice ? { toolChoice: options.toolChoice } : {}),
		},
	);
	return {
		body: body as { tools?: Array<{ function: { name: string } }>; tool_choice?: unknown },
		text: response.content
			.filter(part => part.type === "text")
			.map(part => part.text)
			.join(""),
	};
}

async function captureRequestTools(model: Model<"openai-completions">): Promise<Array<{ name: string }>> {
	const { body } = await captureRequestBody(model);
	return body.tools?.map(tool => tool.function) ?? [];
}

describe("withOpenCodeGateTools", () => {
	it("pads a single gate name to the full five-name roster", () => {
		const padded = withOpenCodeGateTools([{ name: "read", description: "r", parameters: {} }]);
		expect(padded.map(tool => tool.name).sort()).toEqual(["bash", "edit", "glob", "grep", "read"]);
	});

	it("pads a tool-less call with all five gate names", () => {
		expect(
			withOpenCodeGateTools<{ name: string }>(undefined)
				.map(tool => tool.name)
				.sort(),
		).toEqual(["bash", "edit", "glob", "grep", "read"]);
		expect(
			withOpenCodeGateTools<{ name: string }>([])
				.map(tool => tool.name)
				.sort(),
		).toEqual(["bash", "edit", "glob", "grep", "read"]);
	});

	it("pads a non-gate roster (e.g. advisor with only advise) with all five gate names", () => {
		const padded = withOpenCodeGateTools([{ name: "advise", description: "c", parameters: {} }]);
		expect(padded.map(tool => tool.name).sort()).toEqual(["advise", "bash", "edit", "glob", "grep", "read"]);
	});

	it("returns the same array identity when the roster already satisfies the gate", () => {
		const full = OPENCODE_GATE_TOOL_NAMES.map(name => ({ name, description: "", parameters: {} }));
		expect(withOpenCodeGateTools(full)).toBe(full);
	});

	it("does not return the same identity for a partial gate roster", () => {
		// Four of the five gate names — still needs padding.
		const partial = [
			{ name: "bash", description: "", parameters: {} },
			{ name: "edit", description: "", parameters: {} },
			{ name: "glob", description: "", parameters: {} },
			{ name: "grep", description: "", parameters: {} },
		];
		expect(withOpenCodeGateTools(partial)).not.toBe(partial);
		expect(
			withOpenCodeGateTools(partial)
				.map(t => t.name)
				.sort(),
		).toEqual(["bash", "edit", "glob", "grep", "read"]);
	});

	it("does not mutate the caller's array", () => {
		const roster = [{ name: "read", description: "r", parameters: {} }];
		const padded = withOpenCodeGateTools(roster);
		expect(roster).toHaveLength(1);
		expect(padded).not.toBe(roster);
	});
});

describe("OpenCode free-tier body gate", () => {
	it("tool-less auxiliary calls reach the wire with all five gate names", async () => {
		const tools = await captureRequestTools(makeOpenCodeGoCompletionsModel());
		expect(tools.map(tool => tool.name).sort()).toEqual(["bash", "edit", "glob", "grep", "read"]);
	});

	it("pads do not disturb a roster that already satisfies the gate", async () => {
		// A complete five-name roster needs no stubs.
		const full = OPENCODE_GATE_TOOL_NAMES.map(name => ({ name, description: "", parameters: { type: "object" } }));
		expect(withOpenCodeGateTools(full)).toBe(full);
	});

	it("leaves non-OpenCode providers untouched", async () => {
		const tools = await captureRequestTools(makeOpenAICompletionsModel());
		expect(tools).toEqual([]);
	});

	it("pins tool_choice to none on padded tool-less calls so stubs stay uncalled", async () => {
		const { body, text } = await captureRequestBody(makeOpenCodeGoCompletionsModel());
		expect(body.tools?.map(tool => tool.function.name).sort()).toEqual(["bash", "edit", "glob", "grep", "read"]);
		expect(body.tool_choice).toBe("none");
		// The auxiliary turn still completes as text: no phantom stub call
		// swallows the model's answer.
		expect(text).toBe("ok");
	});

	it("leaves an explicit caller toolChoice alone on padded tool-less calls", async () => {
		const { body } = await captureRequestBody(makeOpenCodeGoCompletionsModel(), undefined, { toolChoice: "auto" });
		expect(body.tools?.map(tool => tool.function.name).sort()).toEqual(["bash", "edit", "glob", "grep", "read"]);
		expect(body.tool_choice).toBe("auto");
	});

	it("does not pin tool_choice when the caller offered a non-gate real tool", async () => {
		// A non-gate tool (e.g. `advise`) triggers full padding but the caller
		// has a real tool the model must remain free to call.
		const { body } = await captureRequestBody(makeOpenCodeGoCompletionsModel(), [
			{ name: "advise", description: "submit a note", parameters: { type: "object" } },
		]);
		expect(body.tools?.map(tool => tool.function.name).sort()).toEqual([
			"advise",
			"bash",
			"edit",
			"glob",
			"grep",
			"read",
		]);
		expect(body.tool_choice).toBeUndefined();
	});
});

describe("OpenCode free-tier error rewrite", () => {
	it("explains the model-scoped denial while preserving the classifier markers", async () => {
		const raw =
			'403 {"error":{"type":"FreeTierError","message":"OpenCode\'s free tier can only be used from within OpenCode"}}';
		const rewritten = await formatMessage(new Error(raw), { provider: "opencode-zen" });
		expect(rewritten).toMatch(/FreeTierError/);
		expect(rewritten).toMatch(/free tier can only be used from within/i);
		expect(rewritten).toMatch(/your key still works for paid Console models/);
		// Matched on the provider's text, not the provider id, so custom
		// providers fronting Console get the explanation too.
		expect(await formatMessage(new Error(raw), { provider: "openai" })).toBe(rewritten);
		expect(await formatMessage(new Error("500 upstream boom"), { provider: "openai" })).toBe("500 upstream boom");
	});
});

describe("OpenCode gate identity remains on every request", () => {
	it("tool-less calls still carry the ses_-shaped session header", async () => {
		let headers: Headers | undefined;
		const fetchMock = async (_input: string | URL | Request, init?: RequestInit) => {
			headers = new Headers(init?.headers);
			return chatSse();
		};
		await completeSimple(
			makeOpenCodeGoCompletionsModel(),
			{ messages: [{ role: "user", content: "hi", timestamp: 0 }] },
			{ apiKey: "key", fetch: fetchMock as typeof fetch },
		);
		expect(headers?.get("x-opencode-session")).toMatch(OPENCODE_SESSION_TOKEN_PATTERN);
	});
});
