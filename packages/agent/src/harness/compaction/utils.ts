import type { Message } from "@earendil-works/pi-ai";
import type { AgentMessage } from "../../types.ts";

/** File paths touched by a session branch or compaction range. */
export interface FileOperations {
	/** Files read but not necessarily modified. */
	read: Set<string>;
	/** Files written by full-file write operations. */
	written: Set<string>;
	/** Files modified by edit operations. */
	edited: Set<string>;
}

/** Create an empty file-operation accumulator. */
export function createFileOps(): FileOperations {
	return {
		read: new Set(),
		written: new Set(),
		edited: new Set(),
	};
}

/** Add file operations from assistant tool calls to an accumulator. */
export function extractFileOpsFromMessage(message: AgentMessage, fileOps: FileOperations): void {
	if (message.role !== "assistant") return;
	if (!("content" in message) || !Array.isArray(message.content)) return;

	for (const block of message.content) {
		if (typeof block !== "object" || block === null) continue;
		if (!("type" in block) || block.type !== "toolCall") continue;
		if (!("arguments" in block) || !("name" in block)) continue;

		const args = block.arguments as Record<string, unknown> | undefined;
		if (!args) continue;

		const path = typeof args.path === "string" ? args.path : undefined;
		if (!path) continue;

		switch (block.name) {
			case "read":
				fileOps.read.add(path);
				break;
			case "write":
				fileOps.written.add(path);
				break;
			case "edit":
				fileOps.edited.add(path);
				break;
		}
	}
}

/** Compute sorted read-only and modified file lists from accumulated operations. */
export function computeFileLists(fileOps: FileOperations): { readFiles: string[]; modifiedFiles: string[] } {
	const modified = new Set([...fileOps.edited, ...fileOps.written]);
	const readOnly = [...fileOps.read].filter((f) => !modified.has(f)).sort();
	const modifiedFiles = [...modified].sort();
	return { readFiles: readOnly, modifiedFiles };
}

/** Format file lists as summary metadata tags. */
export function formatFileOperations(readFiles: string[], modifiedFiles: string[]): string {
	const sections: string[] = [];
	if (readFiles.length > 0) {
		sections.push(`<read-files>\n${readFiles.join("\n")}\n</read-files>`);
	}
	if (modifiedFiles.length > 0) {
		sections.push(`<modified-files>\n${modifiedFiles.join("\n")}\n</modified-files>`);
	}
	if (sections.length === 0) return "";
	return `\n\n${sections.join("\n\n")}`;
}

const TOOL_RESULT_MAX_CHARS = 2000;

function safeJsonStringify(value: unknown): string {
	try {
		return JSON.stringify(value) ?? "undefined";
	} catch {
		return "[unserializable]";
	}
}

function truncateForSummary(text: string, maxChars: number): string {
	if (text.length <= maxChars) return text;
	const truncatedChars = text.length - maxChars;
	return `${text.slice(0, maxChars)}\n\n[... ${truncatedChars} more characters truncated]`;
}

function summarizeImages(images: Array<{ mimeType: string }>): string {
	const counts = new Map<string, number>();
	for (const image of images) {
		counts.set(image.mimeType, (counts.get(image.mimeType) ?? 0) + 1);
	}
	return Array.from(counts.entries())
		.map(([mimeType, count]) => `${count} image${count === 1 ? "" : "s"} (${mimeType})`)
		.join(", ");
}

function summarizeHostedToolAction(action: Record<string, unknown> | undefined): string {
	if (!action) {
		return "";
	}
	if (action.type === "search") {
		const rawQueries = Array.isArray(action.queries) ? (action.queries as unknown[]) : [];
		const queries = rawQueries.filter((query): query is string => typeof query === "string");
		const query = typeof action.query === "string" ? action.query : queries[0];
		return query ? ` query=${safeJsonStringify(query)}` : "";
	}
	if (action.type === "open_page" && typeof action.url === "string") {
		return ` url=${safeJsonStringify(action.url)}`;
	}
	if (action.type === "find_in_page" && typeof action.pattern === "string") {
		return ` pattern=${safeJsonStringify(action.pattern)}`;
	}
	return ` action=${safeJsonStringify(action)}`;
}

/** Serialize LLM messages to plain text for summarization prompts. */
export function serializeConversation(messages: Message[]): string {
	const parts: string[] = [];

	for (const msg of messages) {
		if (msg.role === "user") {
			const content =
				typeof msg.content === "string"
					? msg.content
					: msg.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join("");
			if (content) parts.push(`[User]: ${content}`);
			if (Array.isArray(msg.content)) {
				const images = msg.content.filter((c) => c.type === "image");
				if (images.length > 0) parts.push(`[User images]: ${summarizeImages(images)}`);
			}
		} else if (msg.role === "assistant") {
			const textParts: string[] = [];
			const thinkingParts: string[] = [];
			const imageParts: Array<{ mimeType: string }> = [];
			const toolCalls: string[] = [];
			const hostedToolCalls: string[] = [];

			for (const block of msg.content) {
				if (block.type === "text") {
					textParts.push(block.text);
				} else if (block.type === "thinking") {
					thinkingParts.push(block.thinking);
				} else if (block.type === "image") {
					imageParts.push(block);
				} else if (block.type === "toolCall") {
					const args = block.arguments as Record<string, unknown>;
					const argsStr = Object.entries(args)
						.map(([k, v]) => `${k}=${safeJsonStringify(v)}`)
						.join(", ");
					toolCalls.push(`${block.name}(${argsStr})`);
				} else if (block.type === "hostedToolCall") {
					hostedToolCalls.push(`${block.name}[${block.status}]${summarizeHostedToolAction(block.action)}`);
				}
			}

			if (thinkingParts.length > 0) {
				parts.push(`[Assistant thinking]: ${thinkingParts.join("\n")}`);
			}
			if (textParts.length > 0) {
				parts.push(`[Assistant]: ${textParts.join("\n")}`);
			}
			if (imageParts.length > 0) {
				parts.push(`[Assistant images]: ${summarizeImages(imageParts)}`);
			}
			if (toolCalls.length > 0) {
				parts.push(`[Assistant tool calls]: ${toolCalls.join("; ")}`);
			}
			if (hostedToolCalls.length > 0) {
				parts.push(`[Assistant hosted tool calls]: ${hostedToolCalls.join("; ")}`);
			}
		} else if (msg.role === "toolResult") {
			const content = msg.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join("");
			if (content) {
				parts.push(`[Tool result]: ${truncateForSummary(content, TOOL_RESULT_MAX_CHARS)}`);
			}
			const images = msg.content.filter((c) => c.type === "image");
			if (images.length > 0) parts.push(`[Tool result images]: ${summarizeImages(images)}`);
		}
	}

	return parts.join("\n\n");
}
