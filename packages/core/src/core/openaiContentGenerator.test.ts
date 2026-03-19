/**
 * @license
 * Copyright 2026 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import { describe, it, expect, vi, beforeEach } from 'vitest';
import { OpenAiContentGenerator } from './openaiContentGenerator.js';
import type { GenerateContentParameters } from '@google/genai';
import type { LlmRole } from '../telemetry/llmRole.js';

describe('OpenAiContentGenerator', () => {
  const baseUrl = 'https://api.openai.com/v1';
  const apiKey = 'test-key';
  const model = 'gpt-4';
  let generator: OpenAiContentGenerator;

  beforeEach(() => {
    generator = new OpenAiContentGenerator(baseUrl, apiKey, model);
    vi.stubGlobal('fetch', vi.fn());
  });

  it('should translate and send generateContent request', async () => {
    const mockResponse = {
      id: 'chatcmpl-123',
      model: 'gpt-4',
      choices: [
        {
          message: {
            role: 'assistant',
            content: 'Hello from OpenAI!',
          },
          finish_reason: 'stop',
        },
      ],
      usage: {
        prompt_tokens: 10,
        completion_tokens: 20,
        total_tokens: 30,
      },
    };

    vi.mocked(fetch).mockResolvedValue({
      ok: true,
      json: async () => mockResponse,
    } as Response);

    const params: GenerateContentParameters = {
      model: 'unused',
      contents: [{ role: 'user', parts: [{ text: 'Hi' }] }],
    };

    const response = await generator.generateContent(
      params,
      'prompt-1',
      'user' as LlmRole,
    );

    expect(fetch).toHaveBeenCalledWith(
      `${baseUrl}/chat/completions`,
      expect.objectContaining({
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          Authorization: `Bearer ${apiKey}`,
        },
        body: expect.stringContaining('"role":"system","content":"To use tools, you MUST use the following JavaScript syntax'),
      }),
    );

    expect(response).toEqual(
      expect.objectContaining({
        candidates: [
          {
            content: {
              role: 'model',
              parts: [{ text: 'Hello from OpenAI!' }],
            },
            finishReason: 'stop',
          },
        ],
        usageMetadata: {
          promptTokenCount: 10,
          candidatesTokenCount: 20,
          totalTokenCount: 30,
        },
        responseId: 'chatcmpl-123',
        modelVersion: 'gpt-4',
        text: 'Hello from OpenAI!',
      }),
    );
  });

  it('should not add toolInstruction when native tools are provided', async () => {
    const mockResponse = {
      id: 'chatcmpl-123',
      model: 'gpt-4',
      choices: [{ message: { role: 'assistant', content: 'Native tools!' }, finish_reason: 'stop' }],
    };

    vi.mocked(fetch).mockResolvedValue({
      ok: true,
      json: async () => mockResponse,
    } as Response);

    const params: GenerateContentParameters = {
      model: 'unused',
      contents: [{ role: 'user', parts: [{ text: 'Hi' }] }],
      config: {
        tools: [{
          functionDeclarations: [{ name: 'test_tool', description: 'A test tool' }]
        }]
      }
    };

    await generator.generateContent(params, 'prompt-1', 'user' as LlmRole);

    const fetchCall = vi.mocked(fetch).mock.calls[vi.mocked(fetch).mock.calls.length - 1];
    const body = JSON.parse(fetchCall[1]!.body as string);
    const systemMessage = body.messages.find((m: any) => m.role === 'system');
    
    if (systemMessage) {
      expect(systemMessage.content).not.toContain('To use tools, you MUST use the following JavaScript syntax');
    }
  });

  it('should handle OpenAI streaming response', async () => {
    const mockChunks = [
      'data: {"id":"1","model":"gpt-4","choices":[{"delta":{"content":"Hello"},"finish_reason":null}]}\n\n',
      'data: {"id":"1","model":"gpt-4","choices":[{"delta":{"content":" world"},"finish_reason":null}]}\n\n',
      'data: {"id":"1","model":"gpt-4","choices":[{"delta":{},"finish_reason":"stop"}]}\n\n',
      'data: [DONE]\n\n',
    ];

    const encoder = new TextEncoder();
    const stream = new ReadableStream({
      start(controller) {
        for (const chunk of mockChunks) {
          controller.enqueue(encoder.encode(chunk));
        }
        controller.close();
      },
    });

    vi.mocked(fetch).mockResolvedValue({
      ok: true,
      body: stream,
    } as unknown as Response);

    const params: GenerateContentParameters = {
      model: 'unused',
      contents: [{ role: 'user', parts: [{ text: 'Hi' }] }],
    };

    const generatorStream = await generator.generateContentStream(
      params,
      'prompt-1',
      'user' as LlmRole,
    );

    const results = [];
    for await (const chunk of generatorStream) {
      results.push(chunk);
    }

    expect(results.length).toBe(3);
    expect(results[0].candidates?.[0]?.content?.parts?.[0]?.text).toBe('Hello');
    expect(results[1].candidates?.[0]?.content?.parts?.[0]?.text).toBe(
      ' world',
    );
    expect(results[2].candidates?.[0]?.finishReason).toBe('stop');
  });

  it('should throw error on non-ok response', async () => {
    vi.mocked(fetch).mockResolvedValue({
      ok: false,
      status: 401,
      text: async () => 'Unauthorized',
    } as Response);

    const params: GenerateContentParameters = {
      model: 'unused',
      contents: [],
    };

    await expect(
      generator.generateContent(params, '1', 'user' as LlmRole),
    ).rejects.toThrow('OpenAI API error (401): Unauthorized');
  });
});
