import type { ResponseStreamEvent } from "openai/resources/responses/responses.js";
import { describe, expect, it, vi } from "vitest";
import { convertResponsesMessages, processResponsesStream } from "../src/providers/openai-responses-shared.ts";
import type { AssistantMessage, AssistantMessageEvent, Context, Model } from "../src/types.ts";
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

const azureModel: Model<"azure-openai-responses"> = {
	id: "gpt-5.5",
	name: "GPT-5.5",
	api: "azure-openai-responses",
	provider: "azure-openai-responses",
	baseUrl: "https://azure.openai.test/openai/v1",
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

async function* createImageGenerationEvents(): AsyncIterable<ResponseStreamEvent> {
	yield {
		type: "response.output_item.added",
		item: {
			type: "image_generation_call",
			id: "ig_test",
			status: "in_progress",
			result: null,
		},
	} as ResponseStreamEvent;
	yield {
		type: "response.image_generation_call.partial_image",
		item_id: "ig_test",
		output_index: 0,
		partial_image_b64: "partial-image",
		partial_image_index: 0,
		sequence_number: 1,
	} as ResponseStreamEvent;
	yield {
		type: "response.output_item.done",
		item: {
			type: "image_generation_call",
			id: "ig_test",
			status: "completed",
			result: "final-image",
		},
	} as ResponseStreamEvent;
}

describe("OpenAI Responses image generation", () => {
	it("emits image content and keeps image generation metadata for replay", async () => {
		const output = createOutput();
		const stream = new AssistantMessageEventStream();
		const pushSpy = vi.spyOn(stream, "push");

		await processResponsesStream(createImageGenerationEvents(), output, stream, model);

		expect(output.content).toHaveLength(1);
		const image = output.content[0];
		expect(image?.type).toBe("image");
		if (!image || image.type !== "image") {
			throw new Error("Expected image block");
		}
		expect(image.data).toBe("final-image");
		expect(image.mimeType).toBe("image/png");
		expect(JSON.parse(image.imageSignature ?? "{}")).toMatchObject({
			type: "image_generation_call",
			id: "ig_test",
			result: "final-image",
		});

		const emittedEvents = pushSpy.mock.calls.map(([event]) => event as AssistantMessageEvent);
		expect(emittedEvents.map((event) => event.type)).toEqual(["image_start", "image_delta", "image_end"]);
		const imageEnd = emittedEvents.find((event) => event.type === "image_end");
		expect(imageEnd?.type === "image_end" ? imageEnd.image : undefined).toBe(image);
	});

	it("replays generated images as image generation call items", () => {
		const imageSignature = JSON.stringify({
			type: "image_generation_call",
			id: "ig_test",
			status: "completed",
			result: "final-image",
		});
		const context: Context = {
			messages: [
				{
					role: "assistant",
					content: [{ type: "image", data: "final-image", mimeType: "image/png", imageSignature }],
					api: "openai-responses",
					provider: "openai",
					model: "gpt-5.5",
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
				},
			],
		};

		const input = convertResponsesMessages(model, context, new Set(["openai"]));

		expect(input).toEqual([
			{
				type: "image_generation_call",
				id: "ig_test",
				status: "completed",
				result: "final-image",
			},
		]);
	});

	it("does not replay OpenAI image generation calls to other Responses providers", () => {
		const imageSignature = JSON.stringify({
			type: "image_generation_call",
			id: "ig_test",
			status: "completed",
			result: "final-image",
		});
		const context: Context = {
			messages: [
				{
					role: "assistant",
					content: [{ type: "image", data: "final-image", mimeType: "image/png", imageSignature }],
					api: "openai-responses",
					provider: "openai",
					model: "gpt-5.5",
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
				},
			],
		};

		const input = convertResponsesMessages(azureModel, context, new Set(["openai"]));

		expect(input).toHaveLength(1);
		expect(input[0]).toMatchObject({
			type: "message",
			role: "assistant",
			content: [
				{
					type: "output_text",
					text: "(assistant image omitted: model does not support replaying generated images) (image/png)",
				},
			],
		});
	});
});
