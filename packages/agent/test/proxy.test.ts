import type { AssistantMessageEvent, Model, Usage } from "@earendil-works/pi-ai";
import { afterEach, describe, expect, it, vi } from "vitest";
import { type ProxyAssistantMessageEvent, streamProxy } from "../src/proxy.ts";

function createUsage(): Usage {
	return {
		input: 0,
		output: 0,
		cacheRead: 0,
		cacheWrite: 0,
		totalTokens: 0,
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
}

function createModel(): Model<"openai-responses"> {
	return {
		id: "gpt-test",
		name: "GPT Test",
		api: "openai-responses",
		provider: "openai",
		baseUrl: "https://api.openai.com/v1",
		reasoning: false,
		input: ["text", "image"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128000,
		maxTokens: 4096,
	};
}

function createSseBody(events: ProxyAssistantMessageEvent[]): ReadableStream<Uint8Array> {
	return new ReadableStream({
		start(controller) {
			const encoder = new TextEncoder();
			for (const event of events) {
				controller.enqueue(encoder.encode(`data: ${JSON.stringify(event)}\n\n`));
			}
			controller.close();
		},
	});
}

describe("streamProxy", () => {
	afterEach(() => {
		vi.unstubAllGlobals();
	});

	it("preserves final image bytes from image_end events", async () => {
		const events: ProxyAssistantMessageEvent[] = [
			{ type: "image_start", contentIndex: 0, mimeType: "image/png" },
			{
				type: "image_end",
				contentIndex: 0,
				data: "final-image",
				mimeType: "image/png",
				imageSignature: "image-signature",
			},
			{ type: "done", reason: "stop", usage: createUsage() },
		];
		vi.stubGlobal(
			"fetch",
			vi.fn(async () => new Response(createSseBody(events), { status: 200 })),
		);

		const stream = streamProxy(
			createModel(),
			{ messages: [{ role: "user", content: "generate an image", timestamp: Date.now() }] },
			{ authToken: "token", proxyUrl: "https://proxy.test" },
		);
		const emitted: string[] = [];
		for await (const event of stream) {
			emitted.push(event.type);
		}
		const message = await stream.result();

		expect(emitted).toEqual(["image_start", "image_end", "done"]);
		expect(message.content).toEqual([
			{ type: "image", data: "final-image", mimeType: "image/png", imageSignature: "image-signature" },
		]);
	});

	it("reconstructs hosted tool call events", async () => {
		const events: ProxyAssistantMessageEvent[] = [
			{
				type: "hosted_tool_start",
				contentIndex: 0,
				id: "ws_test",
				name: "web_search",
				status: "in_progress",
			},
			{
				type: "hosted_tool_update",
				contentIndex: 0,
				status: "searching",
			},
			{
				type: "hosted_tool_end",
				contentIndex: 0,
				status: "completed",
				action: { type: "search", query: "grok latest" },
				hostedToolSignature: "hosted-signature",
			},
			{ type: "done", reason: "stop", usage: createUsage() },
		];
		vi.stubGlobal(
			"fetch",
			vi.fn(async () => new Response(createSseBody(events), { status: 200 })),
		);

		const stream = streamProxy(
			createModel(),
			{ messages: [{ role: "user", content: "search the web", timestamp: Date.now() }] },
			{ authToken: "token", proxyUrl: "https://proxy.test" },
		);
		const emitted: string[] = [];
		const emittedEvents: AssistantMessageEvent[] = [];
		for await (const event of stream) {
			emitted.push(event.type);
			emittedEvents.push(event);
		}
		const message = await stream.result();

		expect(emitted).toEqual(["hosted_tool_start", "hosted_tool_update", "hosted_tool_end", "done"]);
		const startEvent = emittedEvents.find((event) => event.type === "hosted_tool_start");
		expect(startEvent?.type === "hosted_tool_start" ? startEvent.hostedToolCall.status : undefined).toBe(
			"in_progress",
		);
		expect(message.content).toEqual([
			{
				type: "hostedToolCall",
				id: "ws_test",
				name: "web_search",
				status: "completed",
				action: { type: "search", query: "grok latest" },
				hostedToolSignature: "hosted-signature",
			},
		]);
	});
});
