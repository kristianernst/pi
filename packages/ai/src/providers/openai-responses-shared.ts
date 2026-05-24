import type OpenAI from "openai";
import type {
	Tool as OpenAITool,
	ResponseCreateParamsStreaming,
	ResponseFunctionCallOutputItemList,
	ResponseFunctionToolCall,
	ResponseFunctionWebSearch,
	ResponseInput,
	ResponseInputContent,
	ResponseInputImage,
	ResponseInputText,
	ResponseOutputItem,
	ResponseOutputMessage,
	ResponseReasoningItem,
	ResponseStreamEvent,
} from "openai/resources/responses/responses.js";
import { calculateCost } from "../models.ts";
import type {
	Api,
	AssistantMessage,
	Context,
	HostedTool,
	HostedToolCallContent,
	ImageContent,
	Model,
	StopReason,
	TextContent,
	TextSignatureV1,
	ThinkingContent,
	Tool,
	ToolCall,
	Usage,
} from "../types.ts";
import type { AssistantMessageEventStream } from "../utils/event-stream.ts";
import { shortHash } from "../utils/hash.ts";
import { parseStreamingJson } from "../utils/json-parse.ts";
import { sanitizeSurrogates } from "../utils/sanitize-unicode.ts";
import { transformMessages } from "./transform-messages.ts";

// =============================================================================
// Utilities
// =============================================================================

const OPENAI_HOSTED_TOOL_REPLAY_PROVIDERS = new Set(["openai", "openai-codex"]);

function canReplayImageGenerationCall<TApi extends Api>(
	model: Model<TApi>,
	assistantMsg: AssistantMessage,
	block: ImageContent,
): boolean {
	return (
		(model.api === "openai-responses" || model.api === "openai-codex-responses") &&
		OPENAI_HOSTED_TOOL_REPLAY_PROVIDERS.has(model.provider) &&
		assistantMsg.api === model.api &&
		assistantMsg.provider === model.provider &&
		Boolean(block.imageSignature)
	);
}

function canReplayHostedToolCall<TApi extends Api>(
	model: Model<TApi>,
	assistantMsg: AssistantMessage,
	block: HostedToolCallContent,
): boolean {
	return (
		(model.api === "openai-responses" || model.api === "openai-codex-responses") &&
		OPENAI_HOSTED_TOOL_REPLAY_PROVIDERS.has(model.provider) &&
		assistantMsg.api === model.api &&
		assistantMsg.provider === model.provider &&
		Boolean(block.hostedToolSignature)
	);
}

function encodeTextSignatureV1(id: string, phase?: TextSignatureV1["phase"]): string {
	const payload: TextSignatureV1 = { v: 1, id };
	if (phase) payload.phase = phase;
	return JSON.stringify(payload);
}

function parseTextSignature(
	signature: string | undefined,
): { id: string; phase?: TextSignatureV1["phase"] } | undefined {
	if (!signature) return undefined;
	if (signature.startsWith("{")) {
		try {
			const parsed = JSON.parse(signature) as Partial<TextSignatureV1>;
			if (parsed.v === 1 && typeof parsed.id === "string") {
				if (parsed.phase === "commentary" || parsed.phase === "final_answer") {
					return { id: parsed.id, phase: parsed.phase };
				}
				return { id: parsed.id };
			}
		} catch {
			// Fall through to legacy plain-string handling.
		}
	}
	return { id: signature };
}

export interface OpenAIResponsesStreamOptions {
	serviceTier?: ResponseCreateParamsStreaming["service_tier"];
	resolveServiceTier?: (
		responseServiceTier: ResponseCreateParamsStreaming["service_tier"] | undefined,
		requestServiceTier: ResponseCreateParamsStreaming["service_tier"] | undefined,
	) => ResponseCreateParamsStreaming["service_tier"] | undefined;
	applyServiceTierPricing?: (
		usage: Usage,
		serviceTier: ResponseCreateParamsStreaming["service_tier"] | undefined,
	) => void;
}

export interface ConvertResponsesMessagesOptions {
	includeSystemPrompt?: boolean;
}

export interface ConvertResponsesToolsOptions {
	strict?: boolean | null;
}

type ResponsesInclude = NonNullable<ResponseCreateParamsStreaming["include"]>;

export function addHostedToolIncludes(
	include: ResponsesInclude | null | undefined,
	hostedTools: HostedTool[] | undefined,
): ResponsesInclude | undefined {
	const merged = new Set(include ?? []);
	if ((hostedTools ?? []).some((tool) => tool.type === "web_search" || tool.type === "web_search_preview")) {
		merged.add("web_search_call.action.sources");
	}
	return merged.size > 0 ? Array.from(merged) : undefined;
}

// =============================================================================
// Message conversion
// =============================================================================

export function convertResponsesMessages<TApi extends Api>(
	model: Model<TApi>,
	context: Context,
	allowedToolCallProviders: ReadonlySet<string>,
	options?: ConvertResponsesMessagesOptions,
): ResponseInput {
	const messages: ResponseInput = [];

	const normalizeIdPart = (part: string): string => {
		const sanitized = part.replace(/[^a-zA-Z0-9_-]/g, "_");
		const normalized = sanitized.length > 64 ? sanitized.slice(0, 64) : sanitized;
		return normalized.replace(/_+$/, "");
	};

	const buildForeignResponsesItemId = (itemId: string): string => {
		const normalized = `fc_${shortHash(itemId)}`;
		return normalized.length > 64 ? normalized.slice(0, 64) : normalized;
	};

	const normalizeToolCallId = (id: string, _targetModel: Model<TApi>, source: AssistantMessage): string => {
		if (!allowedToolCallProviders.has(model.provider)) return normalizeIdPart(id);
		if (!id.includes("|")) return normalizeIdPart(id);
		const [callId, itemId] = id.split("|");
		const normalizedCallId = normalizeIdPart(callId);
		const isForeignToolCall = source.provider !== model.provider || source.api !== model.api;
		let normalizedItemId = isForeignToolCall ? buildForeignResponsesItemId(itemId) : normalizeIdPart(itemId);
		// OpenAI Responses API requires item id to start with "fc"
		if (!normalizedItemId.startsWith("fc_")) {
			normalizedItemId = normalizeIdPart(`fc_${normalizedItemId}`);
		}
		return `${normalizedCallId}|${normalizedItemId}`;
	};

	const transformedMessages = transformMessages(context.messages, model, normalizeToolCallId);

	const includeSystemPrompt = options?.includeSystemPrompt ?? true;
	if (includeSystemPrompt && context.systemPrompt) {
		const role = model.reasoning ? "developer" : "system";
		messages.push({
			role,
			content: sanitizeSurrogates(context.systemPrompt),
		});
	}

	let msgIndex = 0;
	for (const msg of transformedMessages) {
		if (msg.role === "user") {
			if (typeof msg.content === "string") {
				messages.push({
					role: "user",
					content: [{ type: "input_text", text: sanitizeSurrogates(msg.content) }],
				});
			} else {
				const content: ResponseInputContent[] = msg.content.map((item): ResponseInputContent => {
					if (item.type === "text") {
						return {
							type: "input_text",
							text: sanitizeSurrogates(item.text),
						} satisfies ResponseInputText;
					}
					return {
						type: "input_image",
						detail: "auto",
						image_url: `data:${item.mimeType};base64,${item.data}`,
					} satisfies ResponseInputImage;
				});
				if (content.length === 0) continue;
				messages.push({
					role: "user",
					content,
				});
			}
		} else if (msg.role === "assistant") {
			const output: ResponseInput = [];
			const assistantMsg = msg as AssistantMessage;
			const isDifferentModel =
				assistantMsg.model !== model.id &&
				assistantMsg.provider === model.provider &&
				assistantMsg.api === model.api;

			for (const block of msg.content) {
				if (block.type === "thinking") {
					if (block.thinkingSignature) {
						const reasoningItem = JSON.parse(block.thinkingSignature) as ResponseReasoningItem;
						output.push(reasoningItem);
					}
				} else if (block.type === "text") {
					const textBlock = block as TextContent;
					const parsedSignature = parseTextSignature(textBlock.textSignature);
					// OpenAI requires id to be max 64 characters
					let msgId = parsedSignature?.id;
					if (!msgId) {
						msgId = `msg_${msgIndex}`;
					} else if (msgId.length > 64) {
						msgId = `msg_${shortHash(msgId)}`;
					}
					output.push({
						type: "message",
						role: "assistant",
						content: [{ type: "output_text", text: sanitizeSurrogates(textBlock.text), annotations: [] }],
						status: "completed",
						id: msgId,
						phase: parsedSignature?.phase,
					} satisfies ResponseOutputMessage);
				} else if (block.type === "toolCall") {
					const toolCall = block as ToolCall;
					const [callId, itemIdRaw] = toolCall.id.split("|");
					let itemId: string | undefined = itemIdRaw;

					// For different-model messages, set id to undefined to avoid pairing validation.
					// OpenAI tracks which fc_xxx IDs were paired with rs_xxx reasoning items.
					// By omitting the id, we avoid triggering that validation (like cross-provider does).
					if (isDifferentModel && itemId?.startsWith("fc_")) {
						itemId = undefined;
					}

					output.push({
						type: "function_call",
						id: itemId,
						call_id: callId,
						name: toolCall.name,
						arguments: JSON.stringify(toolCall.arguments),
					});
				} else if (block.type === "image" && canReplayImageGenerationCall(model, assistantMsg, block)) {
					try {
						const imageItem = JSON.parse(
							block.imageSignature ?? "{}",
						) as Partial<ResponseOutputItem.ImageGenerationCall>;
						if (imageItem.type === "image_generation_call") {
							output.push(imageItem as ResponseOutputItem.ImageGenerationCall);
						}
					} catch {
						// Ignore non-OpenAI image metadata.
					}
				} else if (block.type === "hostedToolCall" && canReplayHostedToolCall(model, assistantMsg, block)) {
					try {
						const hostedToolItem = JSON.parse(
							block.hostedToolSignature ?? "{}",
						) as Partial<ResponseFunctionWebSearch>;
						if (hostedToolItem.type === "web_search_call") {
							output.push(hostedToolItem as ResponseFunctionWebSearch);
						}
					} catch {
						// Ignore non-OpenAI hosted tool metadata.
					}
				}
			}
			if (output.length === 0) continue;
			messages.push(...output);
		} else if (msg.role === "toolResult") {
			const textResult = msg.content
				.filter((c): c is TextContent => c.type === "text")
				.map((c) => c.text)
				.join("\n");
			const hasImages = msg.content.some((c): c is ImageContent => c.type === "image");
			const hasText = textResult.length > 0;
			const [callId] = msg.toolCallId.split("|");

			let output: string | ResponseFunctionCallOutputItemList;
			if (hasImages && model.input.includes("image")) {
				const contentParts: ResponseFunctionCallOutputItemList = [];

				if (hasText) {
					contentParts.push({
						type: "input_text",
						text: sanitizeSurrogates(textResult),
					});
				}

				for (const block of msg.content) {
					if (block.type === "image") {
						contentParts.push({
							type: "input_image",
							detail: "auto",
							image_url: `data:${block.mimeType};base64,${block.data}`,
						});
					}
				}

				output = contentParts;
			} else {
				output = sanitizeSurrogates(hasText ? textResult : "(see attached image)");
			}

			messages.push({
				type: "function_call_output",
				call_id: callId,
				output,
			});
		}
		msgIndex++;
	}

	return messages;
}

// =============================================================================
// Tool conversion
// =============================================================================

export function convertResponsesTools(
	tools: Tool[],
	hostedTools: HostedTool[] = [],
	options?: ConvertResponsesToolsOptions,
): OpenAITool[] {
	const strict = options?.strict === undefined ? false : options.strict;
	return [
		...tools.map((tool) => ({
			type: "function" as const,
			name: tool.name,
			description: tool.description,
			parameters: tool.parameters as any, // TypeBox already generates JSON Schema
			strict,
		})),
		...(hostedTools as unknown as OpenAITool[]),
	];
}

function createHostedWebSearchCall(item: ResponseFunctionWebSearch): HostedToolCallContent {
	return {
		type: "hostedToolCall",
		id: item.id,
		name: "web_search",
		status: item.status,
		action: item.action as unknown as Record<string, unknown>,
		hostedToolSignature: JSON.stringify(item),
	};
}

function snapshotHostedToolCall(content: HostedToolCallContent): HostedToolCallContent {
	const action = content.action ? (JSON.parse(JSON.stringify(content.action)) as Record<string, unknown>) : undefined;
	return {
		...content,
		action,
	};
}

function findHostedToolCallBlock(
	blocks: AssistantMessage["content"],
	id: string,
): { contentIndex: number; block: HostedToolCallContent } | undefined {
	for (let contentIndex = 0; contentIndex < blocks.length; contentIndex++) {
		const block = blocks[contentIndex];
		if (block.type === "hostedToolCall" && block.id === id) {
			return { contentIndex, block };
		}
	}
	return undefined;
}

function ensureHostedWebSearchCallBlock(
	blocks: AssistantMessage["content"],
	stream: AssistantMessageEventStream,
	output: AssistantMessage,
	id: string,
	status: ResponseFunctionWebSearch["status"],
): { contentIndex: number; block: HostedToolCallContent } {
	const existing = findHostedToolCallBlock(blocks, id);
	if (existing) {
		return existing;
	}

	const block: HostedToolCallContent = {
		type: "hostedToolCall",
		id,
		name: "web_search",
		status,
	};
	blocks.push(block);
	const contentIndex = blocks.length - 1;
	stream.push({
		type: "hosted_tool_start",
		contentIndex,
		hostedToolCall: snapshotHostedToolCall(block),
		partial: output,
	});
	return { contentIndex, block };
}

// =============================================================================
// Stream processing
// =============================================================================

export async function processResponsesStream<TApi extends Api>(
	openaiStream: AsyncIterable<ResponseStreamEvent>,
	output: AssistantMessage,
	stream: AssistantMessageEventStream,
	model: Model<TApi>,
	options?: OpenAIResponsesStreamOptions,
): Promise<void> {
	let currentItem:
		| ResponseReasoningItem
		| ResponseOutputMessage
		| ResponseFunctionToolCall
		| ResponseFunctionWebSearch
		| ResponseOutputItem.ImageGenerationCall
		| null = null;
	let currentBlock:
		| ThinkingContent
		| TextContent
		| ImageContent
		| HostedToolCallContent
		| (ToolCall & { partialJson: string })
		| null = null;
	const blocks = output.content;
	const blockIndex = () => blocks.length - 1;

	for await (const event of openaiStream) {
		if (event.type === "response.created") {
			output.responseId = event.response.id;
		} else if (event.type === "response.output_item.added") {
			const item = event.item;
			if (item.type === "reasoning") {
				currentItem = item;
				currentBlock = { type: "thinking", thinking: "" };
				output.content.push(currentBlock);
				stream.push({ type: "thinking_start", contentIndex: blockIndex(), partial: output });
			} else if (item.type === "message") {
				currentItem = item;
				currentBlock = { type: "text", text: "" };
				output.content.push(currentBlock);
				stream.push({ type: "text_start", contentIndex: blockIndex(), partial: output });
			} else if (item.type === "function_call") {
				currentItem = item;
				currentBlock = {
					type: "toolCall",
					id: `${item.call_id}|${item.id}`,
					name: item.name,
					arguments: {},
					partialJson: item.arguments || "",
				};
				output.content.push(currentBlock);
				stream.push({ type: "toolcall_start", contentIndex: blockIndex(), partial: output });
			} else if (item.type === "image_generation_call") {
				currentItem = item;
				currentBlock = {
					type: "image",
					data: item.result ?? "",
					mimeType: "image/png",
					imageSignature: JSON.stringify(item),
				};
				output.content.push(currentBlock);
				stream.push({ type: "image_start", contentIndex: blockIndex(), partial: output });
			} else if (item.type === "web_search_call") {
				currentItem = item;
				const hostedToolCall = createHostedWebSearchCall(item);
				const existing = findHostedToolCallBlock(blocks, item.id);
				if (existing) {
					existing.block.status = hostedToolCall.status;
					existing.block.action = hostedToolCall.action;
					existing.block.hostedToolSignature = hostedToolCall.hostedToolSignature;
					currentBlock = existing.block;
					stream.push({
						type: "hosted_tool_update",
						contentIndex: existing.contentIndex,
						hostedToolCall: snapshotHostedToolCall(existing.block),
						partial: output,
					});
				} else {
					currentBlock = hostedToolCall;
					output.content.push(currentBlock);
					stream.push({
						type: "hosted_tool_start",
						contentIndex: blockIndex(),
						hostedToolCall: snapshotHostedToolCall(currentBlock),
						partial: output,
					});
				}
			}
		} else if (event.type === "response.reasoning_summary_part.added") {
			if (currentItem && currentItem.type === "reasoning") {
				currentItem.summary = currentItem.summary || [];
				currentItem.summary.push(event.part);
			}
		} else if (event.type === "response.reasoning_summary_text.delta") {
			if (currentItem?.type === "reasoning" && currentBlock?.type === "thinking") {
				currentItem.summary = currentItem.summary || [];
				const lastPart = currentItem.summary[currentItem.summary.length - 1];
				if (lastPart) {
					currentBlock.thinking += event.delta;
					lastPart.text += event.delta;
					stream.push({
						type: "thinking_delta",
						contentIndex: blockIndex(),
						delta: event.delta,
						partial: output,
					});
				}
			}
		} else if (event.type === "response.reasoning_summary_part.done") {
			if (currentItem?.type === "reasoning" && currentBlock?.type === "thinking") {
				currentItem.summary = currentItem.summary || [];
				const lastPart = currentItem.summary[currentItem.summary.length - 1];
				if (lastPart) {
					currentBlock.thinking += "\n\n";
					lastPart.text += "\n\n";
					stream.push({
						type: "thinking_delta",
						contentIndex: blockIndex(),
						delta: "\n\n",
						partial: output,
					});
				}
			}
		} else if (event.type === "response.reasoning_text.delta") {
			if (currentItem?.type === "reasoning" && currentBlock?.type === "thinking") {
				currentBlock.thinking += event.delta;
				stream.push({
					type: "thinking_delta",
					contentIndex: blockIndex(),
					delta: event.delta,
					partial: output,
				});
			}
		} else if (event.type === "response.content_part.added") {
			if (currentItem?.type === "message") {
				currentItem.content = currentItem.content || [];
				// Filter out ReasoningText, only accept output_text and refusal
				if (event.part.type === "output_text" || event.part.type === "refusal") {
					currentItem.content.push(event.part);
				}
			}
		} else if (event.type === "response.output_text.delta") {
			if (currentItem?.type === "message" && currentBlock?.type === "text") {
				if (!currentItem.content || currentItem.content.length === 0) {
					continue;
				}
				const lastPart = currentItem.content[currentItem.content.length - 1];
				if (lastPart?.type === "output_text") {
					currentBlock.text += event.delta;
					lastPart.text += event.delta;
					stream.push({
						type: "text_delta",
						contentIndex: blockIndex(),
						delta: event.delta,
						partial: output,
					});
				}
			}
		} else if (event.type === "response.refusal.delta") {
			if (currentItem?.type === "message" && currentBlock?.type === "text") {
				if (!currentItem.content || currentItem.content.length === 0) {
					continue;
				}
				const lastPart = currentItem.content[currentItem.content.length - 1];
				if (lastPart?.type === "refusal") {
					currentBlock.text += event.delta;
					lastPart.refusal += event.delta;
					stream.push({
						type: "text_delta",
						contentIndex: blockIndex(),
						delta: event.delta,
						partial: output,
					});
				}
			}
		} else if (event.type === "response.function_call_arguments.delta") {
			if (currentItem?.type === "function_call" && currentBlock?.type === "toolCall") {
				currentBlock.partialJson += event.delta;
				currentBlock.arguments = parseStreamingJson(currentBlock.partialJson);
				stream.push({
					type: "toolcall_delta",
					contentIndex: blockIndex(),
					delta: event.delta,
					partial: output,
				});
			}
		} else if (event.type === "response.function_call_arguments.done") {
			if (currentItem?.type === "function_call" && currentBlock?.type === "toolCall") {
				const previousPartialJson = currentBlock.partialJson;
				currentBlock.partialJson = event.arguments;
				currentBlock.arguments = parseStreamingJson(currentBlock.partialJson);

				if (event.arguments.startsWith(previousPartialJson)) {
					const delta = event.arguments.slice(previousPartialJson.length);
					if (delta.length > 0) {
						stream.push({
							type: "toolcall_delta",
							contentIndex: blockIndex(),
							delta,
							partial: output,
						});
					}
				}
			}
		} else if (event.type === "response.image_generation_call.partial_image") {
			if (
				currentItem?.type === "image_generation_call" &&
				currentBlock?.type === "image" &&
				event.item_id === currentItem.id
			) {
				currentBlock.data = event.partial_image_b64;
				stream.push({
					type: "image_delta",
					contentIndex: blockIndex(),
					data: event.partial_image_b64,
					partial: output,
				});
			}
		} else if (
			event.type === "response.web_search_call.in_progress" ||
			event.type === "response.web_search_call.searching" ||
			event.type === "response.web_search_call.completed"
		) {
			const status =
				event.type === "response.web_search_call.searching"
					? "searching"
					: event.type === "response.web_search_call.completed"
						? "completed"
						: "in_progress";
			const { contentIndex, block } = ensureHostedWebSearchCallBlock(blocks, stream, output, event.item_id, status);
			block.status = status;
			stream.push({
				type: "hosted_tool_update",
				contentIndex,
				hostedToolCall: snapshotHostedToolCall(block),
				partial: output,
			});
		} else if (event.type === "response.output_item.done") {
			const item = event.item;

			if (item.type === "reasoning" && currentBlock?.type === "thinking") {
				const summaryText = item.summary?.map((s) => s.text).join("\n\n") || "";
				const contentText = item.content?.map((c) => c.text).join("\n\n") || "";
				currentBlock.thinking = summaryText || contentText || currentBlock.thinking;
				currentBlock.thinkingSignature = JSON.stringify(item);
				stream.push({
					type: "thinking_end",
					contentIndex: blockIndex(),
					content: currentBlock.thinking,
					partial: output,
				});
				currentBlock = null;
			} else if (item.type === "message" && currentBlock?.type === "text") {
				currentBlock.text = item.content.map((c) => (c.type === "output_text" ? c.text : c.refusal)).join("");
				currentBlock.textSignature = encodeTextSignatureV1(item.id, item.phase ?? undefined);
				stream.push({
					type: "text_end",
					contentIndex: blockIndex(),
					content: currentBlock.text,
					partial: output,
				});
				currentBlock = null;
			} else if (item.type === "function_call") {
				const args =
					currentBlock?.type === "toolCall" && currentBlock.partialJson
						? parseStreamingJson(currentBlock.partialJson)
						: parseStreamingJson(item.arguments || "{}");

				let toolCall: ToolCall;
				if (currentBlock?.type === "toolCall") {
					// Finalize in-place and strip the scratch buffer so replay only
					// carries parsed arguments.
					currentBlock.arguments = args;
					delete (currentBlock as { partialJson?: string }).partialJson;
					toolCall = currentBlock;
				} else {
					toolCall = {
						type: "toolCall",
						id: `${item.call_id}|${item.id}`,
						name: item.name,
						arguments: args,
					};
				}

				currentBlock = null;
				stream.push({ type: "toolcall_end", contentIndex: blockIndex(), toolCall, partial: output });
			} else if (item.type === "image_generation_call") {
				const image =
					currentBlock?.type === "image"
						? currentBlock
						: ({
								type: "image",
								data: "",
								mimeType: "image/png",
							} satisfies ImageContent);
				image.data = item.result ?? image.data;
				image.imageSignature = JSON.stringify(item);
				if (!currentBlock || currentBlock.type !== "image") {
					output.content.push(image);
				}
				currentBlock = null;
				stream.push({ type: "image_end", contentIndex: blockIndex(), image, partial: output });
			} else if (item.type === "web_search_call") {
				const existing =
					currentBlock?.type === "hostedToolCall" && currentBlock.id === item.id
						? { contentIndex: blockIndex(), block: currentBlock }
						: findHostedToolCallBlock(blocks, item.id);
				const hostedToolCall = createHostedWebSearchCall(item);
				if (existing) {
					existing.block.status = hostedToolCall.status;
					existing.block.action = hostedToolCall.action;
					existing.block.hostedToolSignature = hostedToolCall.hostedToolSignature;
					currentBlock = null;
					stream.push({
						type: "hosted_tool_end",
						contentIndex: existing.contentIndex,
						hostedToolCall: snapshotHostedToolCall(existing.block),
						partial: output,
					});
				} else {
					output.content.push(hostedToolCall);
					currentBlock = null;
					stream.push({
						type: "hosted_tool_start",
						contentIndex: blockIndex(),
						hostedToolCall: snapshotHostedToolCall(hostedToolCall),
						partial: output,
					});
					stream.push({
						type: "hosted_tool_end",
						contentIndex: blockIndex(),
						hostedToolCall: snapshotHostedToolCall(hostedToolCall),
						partial: output,
					});
				}
			}
		} else if (event.type === "response.completed") {
			const response = event.response;
			if (response?.id) {
				output.responseId = response.id;
			}
			if (response?.usage) {
				const cachedTokens = response.usage.input_tokens_details?.cached_tokens || 0;
				output.usage = {
					// OpenAI includes cached tokens in input_tokens, so subtract to get non-cached input
					input: (response.usage.input_tokens || 0) - cachedTokens,
					output: response.usage.output_tokens || 0,
					cacheRead: cachedTokens,
					cacheWrite: 0,
					totalTokens: response.usage.total_tokens || 0,
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
				};
			}
			calculateCost(model, output.usage);
			if (options?.applyServiceTierPricing) {
				const serviceTier = options.resolveServiceTier
					? options.resolveServiceTier(response?.service_tier, options.serviceTier)
					: (response?.service_tier ?? options.serviceTier);
				options.applyServiceTierPricing(output.usage, serviceTier);
			}
			// Map status to stop reason
			output.stopReason = mapStopReason(response?.status);
			if (output.content.some((b) => b.type === "toolCall") && output.stopReason === "stop") {
				output.stopReason = "toolUse";
			}
		} else if (event.type === "error") {
			throw new Error(`Error Code ${event.code}: ${event.message}` || "Unknown error");
		} else if (event.type === "response.failed") {
			const error = event.response?.error;
			const details = event.response?.incomplete_details;
			const msg = error
				? `${error.code || "unknown"}: ${error.message || "no message"}`
				: details?.reason
					? `incomplete: ${details.reason}`
					: "Unknown error (no error details in response)";
			throw new Error(msg);
		}
	}
}

function mapStopReason(status: OpenAI.Responses.ResponseStatus | undefined): StopReason {
	if (!status) return "stop";
	switch (status) {
		case "completed":
			return "stop";
		case "incomplete":
			return "length";
		case "failed":
		case "cancelled":
			return "error";
		// These two are wonky ...
		case "in_progress":
		case "queued":
			return "stop";
		default: {
			const _exhaustive: never = status;
			throw new Error(`Unhandled stop reason: ${_exhaustive}`);
		}
	}
}
