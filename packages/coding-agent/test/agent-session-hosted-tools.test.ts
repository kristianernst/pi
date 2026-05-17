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
});
