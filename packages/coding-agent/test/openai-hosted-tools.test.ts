import type { Context, Model } from "@earendil-works/pi-ai";
import { describe, expect, it } from "vitest";
import { AuthStorage } from "../src/core/auth-storage.ts";
import { createEventBus } from "../src/core/event-bus.ts";
import { createExtensionRuntime, loadExtensionFromFactory } from "../src/core/extensions/loader.ts";
import { ExtensionRunner } from "../src/core/extensions/runner.ts";
import { ModelRegistry } from "../src/core/model-registry.ts";
import { SessionManager } from "../src/core/session-manager.ts";
import { registerOpenAIHostedTools } from "../src/extensions/openai-hosted-tools.ts";

const context: Context = {
	messages: [{ role: "user", content: "Generate an image and check the latest docs.", timestamp: Date.now() }],
};

function createModel(provider: string, api: "openai-responses" | "openai-codex-responses"): Model<typeof api> {
	return {
		id: "gpt-5.5",
		name: "GPT-5.5",
		api,
		provider,
		baseUrl: "https://api.openai.com/v1",
		reasoning: false,
		input: ["text", "image"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 400000,
		maxTokens: 128000,
	};
}

async function createRunner(): Promise<ExtensionRunner> {
	const runtime = createExtensionRuntime();
	const extension = await loadExtensionFromFactory(
		registerOpenAIHostedTools,
		process.cwd(),
		createEventBus(),
		runtime,
	);
	return new ExtensionRunner(
		[extension],
		runtime,
		process.cwd(),
		SessionManager.inMemory(),
		ModelRegistry.create(AuthStorage.inMemory()),
	);
}

describe("OpenAI hosted tools extension", () => {
	it("registers image generation and web search for OpenAI Responses models", async () => {
		const runner = await createRunner();

		const resolved = await runner.resolveHostedTools({
			model: createModel("openai", "openai-responses"),
			context,
		});

		expect(resolved.hostedTools).toEqual([{ type: "image_generation" }, { type: "web_search" }]);
		expect(resolved.promptGuidelines).toContain(
			"When the user asks for an image, create it with image generation instead of offering only a prompt.",
		);
		expect(resolved.promptGuidelines).toContain(
			"Use web search for current, external, or time-sensitive information before answering.",
		);
	});

	it("registers hosted tools for OpenAI Codex Responses but not unrelated providers", async () => {
		const runner = await createRunner();

		const codex = await runner.resolveHostedTools({
			model: createModel("openai-codex", "openai-codex-responses"),
			context,
		});
		const other = await runner.resolveHostedTools({
			model: createModel("azure-openai-responses", "openai-responses"),
			context,
		});

		expect(codex.hostedTools).toEqual([{ type: "image_generation" }, { type: "web_search" }]);
		expect(other.hostedTools).toEqual([]);
	});
});
