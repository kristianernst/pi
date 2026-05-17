import { Type } from "typebox";
import { describe, expect, it } from "vitest";
import { convertResponsesTools } from "../src/providers/openai-responses-shared.js";
import type { HostedTool, Tool } from "../src/types.js";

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
});
