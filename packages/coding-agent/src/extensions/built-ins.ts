import type { ExtensionFactory } from "../core/extensions/types.js";
import { registerOpenAIHostedTools } from "./openai-hosted-tools.js";

export const BUILT_IN_EXTENSION_FACTORIES: ExtensionFactory[] = [registerOpenAIHostedTools];
