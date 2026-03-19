/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

/* eslint-disable @typescript-eslint/no-explicit-any */
import { describe, it, expect, vi, beforeEach } from 'vitest';
import { OpenAiContentGenerator } from './openaiContentGenerator.js';
import type { GenerateContentParameters, Content } from '@google/genai';
import type { LlmRole } from '../telemetry/llmRole.js';

describe('OpenAiContentGenerator Repro', () => {
  const baseUrl = 'https://api.openai.com/v1';
  const apiKey = 'test-key';
  const model = 'gpt-4o';
  let generator: OpenAiContentGenerator;

  beforeEach(() => {
    generator = new OpenAiContentGenerator(baseUrl, apiKey, model);
    vi.stubGlobal('fetch', vi.fn());
  });

  it('should translate functionCall and functionResponse to native OpenAI format', async () => {
    const mockResponse = {
      id: 'chatcmpl-123',
      model: 'gpt-4o',
      choices: [
        {
          message: {
            role: 'assistant',
            content: 'I have listed the files.',
          },
          finish_reason: 'stop',
        },
      ],
      usage: { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
    };

    vi.mocked(fetch).mockResolvedValue({
      ok: true,
      json: async () => mockResponse,
    } as Response);

    const contents: Content[] = [
      { role: 'user', parts: [{ text: 'List files' }] },
      {
        role: 'model',
        parts: [
          {
            functionCall: {
              name: 'list_directory',
              args: { dir_path: '.' },
              id: 'call_123',
            } as any,
          },
        ],
      },
      {
        role: 'user',
        parts: [
          {
            functionResponse: {
              name: 'list_directory',
              response: { files: ['file1.txt'] },
              id: 'call_123',
            } as any,
          },
        ],
      },
    ];

    const params: GenerateContentParameters = {
      model,
      contents,
      config: {
        tools: [
          {
            functionDeclarations: [
              {
                name: 'list_directory',
                description: 'List files',
                parameters: {
                  type: 'object',
                  properties: { dir_path: { type: 'string' } },
                } as any,
              },
            ],
          },
        ],
      },
    };

    await generator.generateContent(params, 'prompt-1', 'user' as LlmRole);

    const fetchCall = vi.mocked(fetch).mock.calls[0];
    const body = JSON.parse(fetchCall[1]!.body as string);

    // CURRENT BEHAVIOR (Hacky):
    // messages: [
    //   { role: 'system', content: '...' },
    //   { role: 'user', content: 'List files' },
    //   { role: 'assistant', content: '', tool_calls: [...] },
    //   { role: 'user', content: 'Tool Response for list_directory: {"files":["file1.txt"]}' }
    // ]

    // DESIRED BEHAVIOR (Native):
    // messages: [
    //   { role: 'user', content: 'List files' },
    //   {
    //     role: 'assistant',
    //     content: null, // or empty string
    //     tool_calls: [{
    //       id: 'call_123',
    //       type: 'function',
    //       function: { name: 'list_directory', arguments: '{"dir_path":"."}' }
    //     }]
    //   },
    //   {
    //     role: 'tool',
    //     tool_call_id: 'call_123',
    //     content: '{"files":["file1.txt"]}'
    //   }
    // ]

    const toolMessage = body.messages.find(
      (m: any) => m.role === 'user' && m.content.includes('Tool Result'),
    );
    expect(toolMessage).toBeDefined();
    expect(toolMessage.content).toContain('file1.txt');

    const assistantMessage = body.messages.find(
      (m: any) => m.role === 'assistant' && m.tool_calls,
    );
    expect(assistantMessage).toBeDefined();
    expect(assistantMessage.tool_calls[0].id).toBe('call_123');
  });
});
