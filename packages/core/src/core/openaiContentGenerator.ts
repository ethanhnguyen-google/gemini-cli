/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import type {
  CountTokensParameters,
  CountTokensResponse,
  EmbedContentParameters,
  EmbedContentResponse,
  GenerateContentParameters,
  GenerateContentResponse,
  Content,
  FunctionCall,
} from '@google/genai';
import type { ContentGenerator } from './contentGenerator.js';
import { LlmRole } from '../telemetry/llmRole.js';
import { debugLogger } from '../utils/debugLogger.js';

export class OpenAiContentGenerator implements ContentGenerator {
  constructor(
    private readonly baseUrl: string,
    private readonly apiKey: string,
    private readonly model: string,
  ) {
    // Ensure baseUrl doesn't end with a slash for consistency
    this.baseUrl = baseUrl.replace(/\/$/, '');
  }

  private translateRole(role: string): string {
    const r = role.toLowerCase();
    if (r === 'model' || r === 'assistant') {
      return 'assistant';
    }
    if (r === 'user') {
      return 'user';
    }
    if (r === 'system') {
      return 'system';
    }
    if (r === 'function' || r === 'tool') {
      return 'user';
    }
    return role;
  }

  private translateContents(contents: Content[]): any[] {
    const messages: any[] = [];
    for (const content of contents) {
      const role = this.translateRole(content.role ?? 'user');
      const parts = content.parts ?? [];

      // Handle past tool calls (from Gemini history to OpenAI)
      const functionCallParts = parts.filter((p) => p.functionCall);
      if (functionCallParts.length > 0) {
        const textParts = parts.filter((p) => p.text);
        messages.push({
          role: 'assistant',
          content: textParts.length > 0 ? textParts.map((p) => p.text).join('\n') : '',
          tool_calls: functionCallParts.map((p) => {
            const fc = p.functionCall!;
            return {
              id:
                fc.id ||
                fc.name ||
                `call_${Math.random().toString(36).substring(7)}`,
              type: 'function',
              function: {
                name: fc.name,
                arguments:
                  typeof fc.args === 'string'
                    ? fc.args
                    : JSON.stringify(fc.args),
              },
            };
          }),
        });
        continue;
      }

      // Handle tool responses (from Gemini to OpenAI)
      const functionResponseParts = parts.filter((p) => p.functionResponse);
      if (functionResponseParts.length > 0) {
        for (const p of functionResponseParts) {
          const fr = p.functionResponse!;
          messages.push({
            role: 'user',
            content: `Tool Result for ${fr.name}: ${
              typeof fr.response === 'string'
                ? fr.response
                : JSON.stringify(fr.response)
            }`,
          });
        }
        continue;
      }

      // Standard message
      const textParts = parts.filter((p) => p.text);
      if (textParts.length > 0 || role === 'assistant') {
        messages.push({
          role,
          content: textParts.map((p) => p.text).join('\n') || '',
        });
      }
    }
    return messages;
  }

  private translateTools(tools: any[] | undefined): any[] | undefined {
    if (!tools || tools.length === 0) return undefined;
    const translated: any[] = [];
    for (const tool of tools) {
      const fds = tool.functionDeclarations || tool.function_declarations;
      if (fds) {
        for (const fd of fds) {
          translated.push({
            type: 'function',
            function: {
              name: fd.name,
              description: fd.description,
              parameters: fd.parameters || fd.parametersJsonSchema || { type: 'object', properties: {} },
            },
          });
        }
      }
    }
    return translated;
  }

  private parseArguments(args: any): any {
    if (typeof args === 'string') {
      if (!args.trim()) return {};
      try {
        return JSON.parse(args);
      } catch (e) {
        // Attempt to fix common "lazy" JSON from models
        try {
          // Replace single quotes with double quotes (very naive)
          const fixed = args.replace(/'/g, '"');
          return JSON.parse(fixed);
        } catch (e2) {
          return { raw: args };
        }
      }
    }
    return args;
  }

  async generateContent(
    request: GenerateContentParameters,
    _userPromptId: string,
    _role: LlmRole,
  ): Promise<GenerateContentResponse> {
    const contents = Array.isArray(request.contents)
      ? (request.contents as Content[])
      : [{ role: 'user', parts: [{ text: request.contents as string }] }];
    const messages = this.translateContents(contents);

    // Optional system instruction
    const tools = request.config?.tools || (request as any).tools;
    const hasNativeTools = !!tools?.length;
    
    const isMainRole = _role === LlmRole.MAIN || _role === LlmRole.SUBAGENT;
    const toolInstruction = (hasNativeTools || !isMainRole)
      ? ''
      : `To use tools, you MUST use the following JavaScript syntax wrapped in control tokens:
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "tool_name", "parameters": {"arg1": "val1"}}))
<ctrl98>

Supported Tools & Examples:

1. List Files (list_directory):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "list_directory", "parameters": {"dir_path": "."}}))
<ctrl98>

2. Read File (read_file):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "read_file", "parameters": {"file_path": "package.json"}}))
<ctrl98>

3. Write File (write_file):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "write_file", "parameters": {"file_path": "hello.py", "content": "print('hello world')"}}))
<ctrl98>

4. Run Shell Command (run_shell_command):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "run_shell_command", "parameters": {"command": "ls -la"}}))
<ctrl98>

5. Search Content (grep_search):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "grep_search", "parameters": {"include_pattern": "src/**/*.ts", "regex": "TODO"}}))
<ctrl98>

6. Edit File (replace):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "replace", "parameters": {"file_path": "main.ts", "old_string": "const x = 1", "new_string": "const x = 2", "instruction": "Update constant"}}))
<ctrl98>

7. Save Memory (save_memory):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "save_memory", "parameters": {"fact": "The user prefers using tabs for indentation."}}))
<ctrl98>

8. Web Search (google_web_search):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "google_web_search", "parameters": {"query": "latest news about Gemini AI"}}))
<ctrl98>

Always wrap tool calls in <ctrl97>tool_code and <ctrl98>. Do NOT use standard Markdown code blocks for tools.`;

    const systemInstructionParts = [];
    if ((request as any).systemInstruction) {
      const parts = Array.isArray((request as any).systemInstruction)
        ? (request as any).systemInstruction
        : ((request as any).systemInstruction as any).parts;
      if (parts && parts.length > 0) {
        systemInstructionParts.push(parts.map((p: any) => p.text || '').join('\n'));
      }
    }

    if (toolInstruction) {
      systemInstructionParts.push(toolInstruction);
    }

    if (systemInstructionParts.length > 0) {
      messages.unshift({
        role: 'system',
        content: systemInstructionParts.join('\n\n'),
      });
    }

    const body: any = {
      model: this.model,
      messages,
      stream: false,
      tools: this.translateTools(tools),
    };

    if (request.config?.responseMimeType === 'application/json') {
      body.response_format = { type: 'json_object' };
    }

    const url = `${this.baseUrl}/chat/completions`;

    const response = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${this.apiKey}`,
      },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`OpenAI API error (${response.status}): ${errorText}`);
    }

    const data = (await response.json()) as any;
    // Log for debugging invalid content
    if (!data.choices?.[0]?.message?.content && !data.choices?.[0]?.message?.tool_calls) {
       process.stderr.write(`[DEBUG] OpenAI response has no content/tool_calls: ${JSON.stringify(data, null, 2)}\n`);
    } else {
       process.stderr.write(`[DEBUG] OpenAI response content: ${data.choices?.[0]?.message?.content?.substring(0, 100)}...\n`);
    }
    
    const candidate = data.choices?.[0];
    const self = this;

    const res: any = {
      candidates: [
        {
          content: {
            role: 'model',
            parts: candidate.message?.content
              ? [{ text: candidate.message.content }]
              : [],
          },
          finishReason: candidate.finish_reason === 'stop' ? 'stop' : 'other',
        },
      ],
      usageMetadata: data.usage
        ? {
            promptTokenCount: data.usage.prompt_tokens,
            candidatesTokenCount: data.usage.completion_tokens,
            totalTokenCount: data.usage.total_tokens,
          }
        : undefined,
      responseId: data.id,
      modelVersion: data.model,
      get text() {
        return candidate.message?.content ?? '';
      },
      get data() {
        return '';
      },
      get functionCalls() {
        const tcs = candidate.message?.tool_calls || candidate.tool_calls;
        return (
          tcs
            ?.filter((tc: any) => tc.type === 'function')
            .map(
              (tc: any) =>
                ({
                  id: tc.id,
                  name: tc.function.name,
                  args: self.parseArguments(tc.function.arguments),
                }) as FunctionCall,
            ) ?? []
        );
      },
      get executableCode() {
        return undefined;
      },
      get codeExecutionResult() {
        return undefined;
      },
    };

    return res as GenerateContentResponse;
  }

  async generateContentStream(
    request: GenerateContentParameters,
    _userPromptId: string,
    _role: LlmRole,
  ): Promise<AsyncGenerator<GenerateContentResponse>> {
    const contents = Array.isArray(request.contents)
      ? (request.contents as Content[])
      : [{ role: 'user', parts: [{ text: request.contents as string }] }];
    const messages = this.translateContents(contents);

    // Optional system instruction
    const tools = request.config?.tools || (request as any).tools;
    const hasNativeTools = !!tools?.length;

    const isMainRole = _role === LlmRole.MAIN || _role === LlmRole.SUBAGENT;
    const toolInstruction = (hasNativeTools || !isMainRole)
      ? ''
      : `To use tools, you MUST use the following JavaScript syntax wrapped in control tokens:
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "tool_name", "parameters": {"arg1": "val1"}}))
<ctrl98>

Supported Tools & Examples:

1. List Files (list_directory):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "list_directory", "parameters": {"dir_path": "."}}))
<ctrl98>

2. Read File (read_file):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "read_file", "parameters": {"file_path": "package.json"}}))
<ctrl98>

3. Write File (write_file):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "write_file", "parameters": {"file_path": "hello.py", "content": "print('hello world')"}}))
<ctrl98>

4. Run Shell Command (run_shell_command):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "run_shell_command", "parameters": {"command": "ls -la"}}))
<ctrl98>

5. Search Content (grep_search):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "grep_search", "parameters": {"include_pattern": "src/**/*.ts", "regex": "TODO"}}))
<ctrl98>

6. Edit File (replace):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "replace", "parameters": {"file_path": "main.ts", "old_string": "const x = 1", "new_string": "const x = 2", "instruction": "Update constant"}}))
<ctrl98>

7. Save Memory (save_memory):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "save_memory", "parameters": {"fact": "The user prefers using tabs for indentation."}}))
<ctrl98>

8. Web Search (google_web_search):
<ctrl97>tool_code
console.log(await cli.run_tool({"name": "google_web_search", "parameters": {"query": "latest news about Gemini AI"}}))
<ctrl98>

Always wrap tool calls in <ctrl97>tool_code and <ctrl98>. Do NOT use standard Markdown code blocks for tools.`;

    const systemInstructionParts = [];
    if ((request as any).systemInstruction) {
      const parts = Array.isArray((request as any).systemInstruction)
        ? (request as any).systemInstruction
        : ((request as any).systemInstruction as any).parts;
      if (parts && parts.length > 0) {
        systemInstructionParts.push(parts.map((p: any) => p.text || '').join('\n'));
      }
    }

    if (toolInstruction) {
      systemInstructionParts.push(toolInstruction);
    }

    if (systemInstructionParts.length > 0) {
      messages.unshift({
        role: 'system',
        content: systemInstructionParts.join('\n\n'),
      });
    }

    const body: any = {
      model: this.model,
      messages,
      stream: true,
      tools: this.translateTools(tools),
    };

    const url = `${this.baseUrl}/chat/completions`;

    const response = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${this.apiKey}`,
      },
      body: JSON.stringify(body),
    });

    if (!response.ok) {
      const errorText = await response.text();
      throw new Error(`OpenAI API error (${response.status}): ${errorText}`);
    }

    if (!response.body) {
      throw new Error('OpenAI response body is empty');
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();

    const self = this;
    async function* streamGenerator() {
      const activeToolCalls: any[] = [];
      let fullContentBuffer = '';
      let lastYieldedIndex = 0;
      let isInsideToolCallBlock = false;

      try {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          const chunkText = decoder.decode(value, { stream: true });
          const lines = chunkText.split('\n');
          for (const line of lines) {
            const trimmed = line.trim();
            if (!trimmed) continue;
            if (trimmed === 'data: [DONE]') {
               process.stderr.write(`[DEBUG] Received data: [DONE]\n`);
               continue;
            }

            if (trimmed.startsWith('data: ')) {
              try {
                const data = JSON.parse(trimmed.slice(6));
                const delta = data.choices?.[0]?.delta;
                const finishReason = data.choices?.[0]?.finish_reason;

                // 1. Accumulate Native Tool Calls
                if (delta?.tool_calls) {
                  isInsideToolCallBlock = true;
                  for (const tc of delta.tool_calls) {
                    const idx = tc.index || 0;
                    if (!activeToolCalls[idx]) {
                      activeToolCalls[idx] = { id: tc.id, function: { name: tc.function?.name, arguments: '' } };
                    }
                    if (tc.id) activeToolCalls[idx].id = tc.id;
                    if (tc.function?.name) activeToolCalls[idx].function.name = tc.function.name;
                    if (tc.function?.arguments) activeToolCalls[idx].function.arguments += tc.function.arguments;
                  }
                }

                // 2. Accumulate Content
                if (delta?.content) {
                  fullContentBuffer += delta.content;
                }

                // 3. Proactive Shielding & Text Yielding
                // Once we are in block mode, we suppress ALL raw text content.
                
                if (!isInsideToolCallBlock) {
                   const startTags = ['<ctrl97', '<tool_code'];
                   const endTags = ['<ctrl98', '</tool_code'];
                   // Expanded noise markers to catch trailing fragments like .") or }))
                   const noiseMarkers = hasNativeTools ? ['"}', '}}', '}]', '))', '}))', '")', '")', 'cli.run_tool'] : [];
                   const allMarkers = [...startTags, ...endTags, ...noiseMarkers];

                   // Find the VERY FIRST sign of trouble in the un-yielded part of the buffer
                   let firstProblemIndex = -1;
                   for (const m of allMarkers) {
                      const idx = fullContentBuffer.indexOf(m, lastYieldedIndex);
                      if (idx !== -1 && (firstProblemIndex === -1 || idx < firstProblemIndex)) {
                         firstProblemIndex = idx;
                      }
                   }

                   if (firstProblemIndex === -1) {
                      // No problems! Yield safely up to a point.
                      let safeEndIndex = fullContentBuffer.length;
                      // Don't yield a partial tag start (e.g. "<ct")
                      if (!finishReason) {
                         const lastOpenAngle = fullContentBuffer.lastIndexOf('<');
                         if (lastOpenAngle !== -1 && lastOpenAngle >= lastYieldedIndex) {
                            const suffix = fullContentBuffer.substring(lastOpenAngle);
                            if (startTags.some(t => t.startsWith(suffix)) || endTags.some(t => t.startsWith(suffix))) {
                               safeEndIndex = lastOpenAngle;
                            }
                         }
                      }

                      if (safeEndIndex > lastYieldedIndex) {
                         const textToYield = fullContentBuffer.substring(lastYieldedIndex, safeEndIndex);
                         yield self.translateStreamResponse({ choices: [{ index: 0, delta: { content: textToYield } }] });
                         lastYieldedIndex = safeEndIndex;
                      }
                   } else {
                      // A problem was detected. Yield everything BEFORE it and then enter BLOCK MODE.
                      if (firstProblemIndex > lastYieldedIndex) {
                         const textBefore = fullContentBuffer.substring(lastYieldedIndex, firstProblemIndex);
                         yield self.translateStreamResponse({ choices: [{ index: 0, delta: { content: textBefore } }] });
                      }
                      isInsideToolCallBlock = true;
                      lastYieldedIndex = fullContentBuffer.length;
                   }
                } else {
                   // We are inside a block, stay up-to-date with buffer without yielding
                   lastYieldedIndex = fullContentBuffer.length;
                }

                // 4. Process Fallbacks (full <ctrl97>...<ctrl98> blocks)
                // We run this regardless of the "hold" state to resolve blocks
                const fallback = self.extractFallbackToolCall(fullContentBuffer);
                if (fallback) {
                   if (fallback.toolName !== 'unknown_tool') {
                      yield self.translateStreamResponse({
                        choices: [{
                          index: 0,
                          delta: {
                            tool_calls: [{
                              id: `tool_code_${fallback.toolName}_${Math.random().toString(36).substring(7)}`,
                              type: 'function',
                              function: { name: fallback.toolName, arguments: fallback.args }
                            }]
                          },
                          finish_reason: 'tool_calls'
                        }]
                      });
                   }
                   // Consume the block from the buffer
                   fullContentBuffer = fullContentBuffer.substring(fallback.endIndex);
                   lastYieldedIndex = 0; // Buffer reset
                   isInsideToolCallBlock = false;
                }

                // 5. Finalize Native Tool Calls
                if (finishReason === 'tool_calls' || (finishReason && activeToolCalls.length > 0)) {
                  for (const tc of activeToolCalls) {
                    if (!tc || !tc.function || !tc.function.name) continue;
                    try {
                      const args = self.parseArguments(tc.function.arguments);
                      yield self.translateStreamResponse({
                        choices: [{
                          index: data.choices?.[0]?.index || 0,
                          delta: {
                            tool_calls: [{
                              id: tc.id || tc.function.name,
                              type: 'function',
                              function: { name: tc.function.name, arguments: args }
                            }]
                          },
                          finish_reason: finishReason
                        }]
                      });
                    } catch (e) {
                      debugLogger.error('Error processing tool call arguments:', e);
                    }
                  }
                  activeToolCalls.length = 0;
                }
                
                // 6. Signal Stop
                if (finishReason && finishReason !== 'tool_calls') {
                   yield self.translateStreamResponse({ choices: [{ index: data.choices?.[0]?.index || 0, delta: {}, finish_reason: finishReason }] });
                }
              } catch (e) {
                debugLogger.error('Error parsing OpenAI stream chunk:', e);
              }
            }
          }
        }
      } finally {
        reader.releaseLock();
      }
    }

    return streamGenerator();
  }

  private translateStreamResponse(data: any): GenerateContentResponse {
    const self = this;
    const delta = data.choices?.[0]?.delta;
    if (!delta) {
      return {
        candidates: [],
        usageMetadata: undefined,
        responseId: data.id,
        modelVersion: data.model,
        get text() { return ''; },
        get data() { return ''; },
        get functionCalls() { return []; },
        get executableCode() { return undefined; },
        get codeExecutionResult() { return undefined; },
      } as any;
    }

    const candidate = data.choices?.[0];
    const textValue = delta.content ?? '';

    const res: any = {
      candidates: [
        {
          content: {
            role: 'model',
            parts: delta.content ? [{ text: delta.content }] : [],
          },
          finishReason: candidate.finish_reason === 'stop' ? 'stop' : 'other',
        },
      ],
      usageMetadata: data.usage
        ? {
            promptTokenCount: data.usage.prompt_tokens,
            candidatesTokenCount: data.usage.completion_tokens,
            totalTokenCount: data.usage.total_tokens,
          }
        : undefined,
      responseId: data.id,
      modelVersion: data.model,
      get text() {
        return textValue;
      },
      get data() {
        return '';
      },
      get functionCalls() {
        const tcs = delta.tool_calls;
        const calls = tcs
            ?.filter((tc: any) => tc.type === 'function')
            .map(
              (tc: any) =>
                ({
                  id: tc.id,
                  name: tc.function.name,
                  args: self.parseArguments(tc.function.arguments),
                }) as FunctionCall,
            ) ?? [];
        return calls;
      },
      get executableCode() {
        return undefined;
      },
      get codeExecutionResult() {
        return undefined;
      },
    };

    return res as GenerateContentResponse;
  }

  private extractFallbackToolCall(text: string): { toolName: string, args: string, startIndex: number, endIndex: number, rawCode?: string } | null {
    const startTag = '<ctrl97>tool_code';
    const endTag = '<ctrl98>';
    
    const startIndex = text.indexOf(startTag);
    const endIndexPos = text.indexOf(endTag);

    // If we have an end tag but no start tag, or start is after end
    if (endIndexPos !== -1 && (startIndex === -1 || startIndex > endIndexPos)) {
       return {
          toolName: 'unknown_tool',
          args: '{}',
          startIndex: 0,
          endIndex: endIndexPos + endTag.length,
          rawCode: text.substring(0, endIndexPos)
       };
    }

    if (startIndex === -1) return null;
    
    const endIndex = text.indexOf(endTag, startIndex + startTag.length);
    if (endIndex === -1) return null;
    
    const code = text.substring(startIndex + startTag.length, endIndex).trim();
    // More resilient parser for: console.log(await cli.run_tool({"name": "...", "parameters": {...}}))
    // Also handles: print(await cli.run_tool(...)), cli.run_tool(...), etc.
    const match = code.match(/(?:console\.log|print)?\s*\(?\s*(?:await)?\s*cli\.run_tool\s*\(\s*({.*?})\s*\)\s*\)?/s);
    if (match) {
      try {
        const toolCall = JSON.parse(match[1]);
        return {
          toolName: toolCall.name || 'unknown_tool',
          args: JSON.stringify(toolCall.parameters || {}),
          startIndex,
          endIndex: endIndex + endTag.length,
          rawCode: code
        };
      } catch (e) {
        // Fallback to searching for name and parameters manually if JSON.parse fails
        const nameMatch = match[1].match(/"name":\s*"([^"]+)"/);
        const paramsMatch = match[1].match(/"parameters":\s*({.*?})/s);
        if (nameMatch) {
           return {
             toolName: nameMatch[1],
             args: paramsMatch ? paramsMatch[1] : '{}',
             startIndex,
             endIndex: endIndex + endTag.length,
             rawCode: code
           };
        }
      }
    }
    
    // If we have tags but couldn't parse the code, we STILL return something to advance the index
    return {
       toolName: 'unknown_tool',
       args: '{}',
       startIndex,
       endIndex: endIndex + endTag.length,
       rawCode: code
    };
  }

  async countTokens(
    _request: CountTokensParameters,
  ): Promise<CountTokensResponse> {
    // OpenAI doesn't have a direct token counting endpoint like Gemini
    // Return a rough estimate or 0 if not supported
    return { totalTokens: 0 };
  }

  async embedContent(
    _request: EmbedContentParameters,
  ): Promise<EmbedContentResponse> {
    throw new Error('embedContent not implemented for OpenAI');
  }
}
