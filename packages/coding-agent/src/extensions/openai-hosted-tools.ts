import type { ExtensionAPI, HostedToolContext } from "../core/extensions/types.js";

const OPENAI_HOSTED_TOOL_PROVIDERS = new Set(["openai", "openai-codex"]);

function supportsOpenAIHostedTools({ model }: HostedToolContext): boolean {
	return (
		(model.api === "openai-responses" || model.api === "openai-codex-responses") &&
		OPENAI_HOSTED_TOOL_PROVIDERS.has(model.provider)
	);
}

export function registerOpenAIHostedTools(pi: ExtensionAPI): void {
	pi.registerHostedTool({
		name: "openai.image_generation",
		supports: supportsOpenAIHostedTools,
		create: () => ({ type: "image_generation" }),
		promptGuidelines: [
			"When the user asks for an image, create it with image generation instead of offering only a prompt.",
		],
	});

	pi.registerHostedTool({
		name: "openai.web_search",
		supports: supportsOpenAIHostedTools,
		create: () => ({ type: "web_search" }),
		promptGuidelines: ["Use web search for current, external, or time-sensitive information before answering."],
	});
}

export default registerOpenAIHostedTools;
