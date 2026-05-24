import type { ExtensionFactory } from "../core/extensions/types.ts";
import { registerOpenAIHostedTools } from "./openai-hosted-tools.ts";

export const BUILT_IN_EXTENSION_FACTORIES: ExtensionFactory[] = [registerOpenAIHostedTools];
