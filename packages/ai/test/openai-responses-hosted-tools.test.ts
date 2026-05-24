import type { ResponseStreamEvent } from "openai/resources/responses/responses.js";
import { Type } from "typebox";
import { describe, expect, it, vi } from "vitest";
import {
	addHostedToolIncludes,
	convertResponsesMessages,
	convertResponsesTools,
	processResponsesStream,
} from "../src/providers/openai-responses-shared.ts";
import type { AssistantMessage, AssistantMessageEvent, Context, HostedTool, Model, Tool } from "../src/types.ts";
import { AssistantMessageEventStream } from "../src/utils/event-stream.ts";

const model: Model<"openai-responses"> = {
	id: "gpt-5.5",
	name: "GPT-5.5",
	api: "openai-responses",
	provider: "openai",
	baseUrl: "https://api.openai.com/v1",
	reasoning: false,
	input: ["text", "image"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 400000,
	maxTokens: 128000,
};

function createOutput(): AssistantMessage {
	return {
		role: "assistant",
		content: [],
		api: model.api,
		provider: model.provider,
		model: model.id,
		usage: {
			input: 0,
			output: 0,
			cacheRead: 0,
			cacheWrite: 0,
			totalTokens: 0,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		stopReason: "stop",
		timestamp: Date.now(),
	};
}

async function* createWebSearchEvents(): AsyncIterable<ResponseStreamEvent> {
	yield {
		type: "response.output_item.added",
		item: {
			type: "web_search_call",
			id: "ws_test",
			status: "in_progress",
			action: { type: "search", query: "grok latest" },
		},
	} as ResponseStreamEvent;
	yield {
		type: "response.web_search_call.searching",
		item_id: "ws_test",
		output_index: 0,
		sequence_number: 1,
	} as ResponseStreamEvent;
	yield {
		type: "response.output_item.done",
		item: {
			type: "web_search_call",
			id: "ws_test",
			status: "completed",
			action: {
				type: "search",
				query: "grok latest",
				queries: ["grok latest"],
				sources: [{ type: "url", url: "https://x.ai/news" }],
			},
		},
	} as ResponseStreamEvent;
}

describe("OpenAI Responses hosted tools", () => {
	it("passes hosted tools through beside function tools", () => {
		const functionTool: Tool = {
			name: "read_file",
			description: "Read a file",
			parameters: Type.Object({ path: Type.String() }),
		};
		const hostedTool: HostedTool = {
			type: "web_search_preview",
			search_context_size: "low",
		};

		const tools = convertResponsesTools([functionTool], [hostedTool]);

		expect(tools).toEqual([
			{
				type: "function",
				name: "read_file",
				description: "Read a file",
				parameters: functionTool.parameters,
				strict: false,
			},
			hostedTool,
		]);
	});

	it("requests web search sources when web search hosted tools are active", () => {
		expect(addHostedToolIncludes(["reasoning.encrypted_content"], [{ type: "web_search" }])).toEqual([
			"reasoning.encrypted_content",
			"web_search_call.action.sources",
		]);
	});

	it("emits provider-hosted web search as assistant content events and replays it", async () => {
		const output = createOutput();
		const stream = new AssistantMessageEventStream();
		const pushSpy = vi.spyOn(stream, "push");

		await processResponsesStream(createWebSearchEvents(), output, stream, model);

		expect(output.content).toHaveLength(1);
		const hostedToolCall = output.content[0];
		expect(hostedToolCall?.type).toBe("hostedToolCall");
		if (!hostedToolCall || hostedToolCall.type !== "hostedToolCall") {
			throw new Error("Expected hosted tool call block");
		}
		expect(hostedToolCall).toMatchObject({
			id: "ws_test",
			name: "web_search",
			status: "completed",
			action: {
				type: "search",
				query: "grok latest",
				sources: [{ type: "url", url: "https://x.ai/news" }],
			},
		});
		expect(JSON.parse(hostedToolCall.hostedToolSignature ?? "{}")).toMatchObject({
			type: "web_search_call",
			id: "ws_test",
			status: "completed",
		});

		const emittedEvents = pushSpy.mock.calls.map(([event]) => event as AssistantMessageEvent);
		expect(emittedEvents.map((event) => event.type)).toEqual([
			"hosted_tool_start",
			"hosted_tool_update",
			"hosted_tool_end",
		]);
		const hostedToolStart = emittedEvents.find((event) => event.type === "hosted_tool_start");
		expect(hostedToolStart?.type === "hosted_tool_start" ? hostedToolStart.hostedToolCall.status : undefined).toBe(
			"in_progress",
		);
		const hostedToolEnd = emittedEvents.find((event) => event.type === "hosted_tool_end");
		expect(hostedToolEnd?.type === "hosted_tool_end" ? hostedToolEnd.hostedToolCall : undefined).toEqual(
			hostedToolCall,
		);
		expect(hostedToolEnd?.type === "hosted_tool_end" ? hostedToolEnd.hostedToolCall : undefined).not.toBe(
			hostedToolCall,
		);

		const context: Context = { messages: [output] };
		const input = convertResponsesMessages(model, context, new Set(["openai"]));

		expect(input).toEqual([
			{
				type: "web_search_call",
				id: "ws_test",
				status: "completed",
				action: {
					type: "search",
					query: "grok latest",
					queries: ["grok latest"],
					sources: [{ type: "url", url: "https://x.ai/news" }],
				},
			},
		]);
	});
});
