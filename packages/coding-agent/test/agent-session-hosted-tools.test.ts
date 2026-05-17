import { describe, expect, it } from "vitest";
import type { ExtensionFactory } from "../src/index.js";
import { createHarnessWithExtensions } from "./test-harness.js";

describe("AgentSession hosted tools", () => {
	it("adds extension-hosted tools and prompt guidelines to the provider request", async () => {
		const extension: ExtensionFactory = (pi) => {
			pi.registerHostedTool({
				name: "test.hosted_tool",
				create: ({ context }) => ({
					type: "test_hosted_tool",
					message_count: context.messages.length,
				}),
				promptGuidelines: ["Use the test hosted tool when it is relevant."],
			});
		};
		const harness = await createHarnessWithExtensions({ extensionFactories: [extension] });

		try {
			await harness.session.prompt("hello");
			await harness.agent.waitForIdle();

			expect(harness.faux.contexts).toHaveLength(1);
			expect(harness.faux.contexts[0].hostedTools).toEqual([{ type: "test_hosted_tool", message_count: 1 }]);
			expect(harness.faux.contexts[0].systemPrompt).toContain("<hosted_tools>");
			expect(harness.faux.contexts[0].systemPrompt).toContain("- Use the test hosted tool when it is relevant.");
		} finally {
			harness.cleanup();
		}
	});

	it("does not add extension-hosted tools when hosted tools are disabled", async () => {
		const extension: ExtensionFactory = (pi) => {
			pi.registerHostedTool({
				name: "test.hosted_tool",
				create: () => ({ type: "test_hosted_tool" }),
				promptGuidelines: ["Use the test hosted tool when it is relevant."],
			});
		};
		const harness = await createHarnessWithExtensions({
			extensionFactories: [extension],
			disableHostedTools: true,
		});

		try {
			await harness.session.prompt("hello");
			await harness.agent.waitForIdle();

			expect(harness.faux.contexts).toHaveLength(1);
			expect(harness.faux.contexts[0].hostedTools).toBeUndefined();
			expect(harness.faux.contexts[0].systemPrompt).not.toContain("<hosted_tools>");
		} finally {
			harness.cleanup();
		}
	});

	it("applies explicit tool allowlists to hosted tool names", async () => {
		const extension: ExtensionFactory = (pi) => {
			pi.registerHostedTool({
				name: "test.hosted_tool",
				create: () => ({ type: "test_hosted_tool" }),
				promptGuidelines: ["Use the test hosted tool when it is relevant."],
			});
		};
		const blockedHarness = await createHarnessWithExtensions({
			extensionFactories: [extension],
			allowedToolNames: ["read"],
		});
		const allowedHarness = await createHarnessWithExtensions({
			extensionFactories: [extension],
			allowedToolNames: ["test.hosted_tool"],
		});

		try {
			await blockedHarness.session.prompt("hello");
			await blockedHarness.agent.waitForIdle();
			expect(blockedHarness.faux.contexts[0].hostedTools).toBeUndefined();
			expect(blockedHarness.faux.contexts[0].systemPrompt).not.toContain("<hosted_tools>");

			await allowedHarness.session.prompt("hello");
			await allowedHarness.agent.waitForIdle();
			expect(allowedHarness.faux.contexts[0].hostedTools).toEqual([{ type: "test_hosted_tool" }]);
			expect(allowedHarness.faux.contexts[0].systemPrompt).toContain("<hosted_tools>");
		} finally {
			blockedHarness.cleanup();
			allowedHarness.cleanup();
		}
	});
});
