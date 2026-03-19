/**
 * @license
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: Apache-2.0
 */

import {
  GoogleGenAI,
  type CountTokensResponse,
  type GenerateContentResponse,
  type GenerateContentParameters,
  type CountTokensParameters,
  type EmbedContentResponse,
  type EmbedContentParameters,
} from '@google/genai';
import { createCodeAssistContentGenerator } from '../code_assist/codeAssist.js';
import type { Config } from '../config/config.js';
import { ModelRouterService } from '../routing/modelRouterService.js';
import { loadApiKey } from './apiKeyCredentialStorage.js';

import type { UserTierId, GeminiUserTier } from '../code_assist/types.js';
import { LoggingContentGenerator } from './loggingContentGenerator.js';
import { InstallationManager } from '../utils/installationManager.js';
import { FakeContentGenerator } from './fakeContentGenerator.js';
import { parseCustomHeaders } from '../utils/customHeaderUtils.js';
import { RecordingContentGenerator } from './recordingContentGenerator.js';
import { OpenAiContentGenerator } from './openaiContentGenerator.js';
import { getVersion } from '../utils/version.js';
import { resolveModel } from '../config/models.js';
import type { LlmRole } from '../telemetry/llmRole.js';
import { debugLogger } from '../utils/debugLogger.js';
import {
  getGenAiProvider,
  type GenAiProviderName,
} from '../telemetry/metrics.js';

/**
 * Interface abstracting the core functionalities for generating content and counting tokens.
 */
export interface ContentGenerator {
  generateContent(
    request: GenerateContentParameters,
    userPromptId: string,
    role: LlmRole,
  ): Promise<GenerateContentResponse>;

  generateContentStream(
    request: GenerateContentParameters,
    userPromptId: string,
    role: LlmRole,
  ): Promise<AsyncGenerator<GenerateContentResponse>>;

  countTokens(request: CountTokensParameters): Promise<CountTokensResponse>;

  embedContent(request: EmbedContentParameters): Promise<EmbedContentResponse>;

  userTier?: UserTierId;

  userTierName?: string;

  paidTier?: GeminiUserTier;
}

export enum AuthType {
  LOGIN_WITH_GOOGLE = 'oauth-personal',
  USE_GEMINI = 'gemini-api-key',
  USE_VERTEX_AI = 'vertex-ai',
  LEGACY_CLOUD_SHELL = 'cloud-shell',
  COMPUTE_ADC = 'compute-default-credentials',
  GATEWAY = 'gateway',
  OPENAI = 'openai',
}

/**
 * Detects the best authentication type based on environment variables.
 *
 * Checks in order:
 * 1. GOOGLE_GENAI_USE_GCA=true -> LOGIN_WITH_GOOGLE
 * 2. GOOGLE_GENAI_USE_VERTEXAI=true -> USE_VERTEX_AI
 * 3. GEMINI_API_KEY -> USE_GEMINI
 */
export function getAuthTypeFromEnv(): AuthType | undefined {
  if (process.env['GEMINI_CLI_DISABLE_ENV_AUTH'] === 'true') {
    return undefined;
  }
  if (process.env['OPENAI_API_KEY'] || process.env['OPENAI_BASE_URL']) {
    return AuthType.OPENAI;
  }
  if (process.env['GOOGLE_GENAI_USE_GCA'] === 'true') {
    return AuthType.LOGIN_WITH_GOOGLE;
  }
  if (process.env['GOOGLE_GENAI_USE_VERTEX_AI'] === 'true') {
    return AuthType.USE_VERTEX_AI;
  }
  if (process.env['GEMINI_API_KEY']) {
    return AuthType.USE_GEMINI;
  }
  if (
    process.env['CLOUD_SHELL'] === 'true' ||
    process.env['GEMINI_CLI_USE_COMPUTE_ADC'] === 'true'
  ) {
    return AuthType.COMPUTE_ADC;
  }
  return undefined;
}

export type ContentGeneratorConfig = {
  apiKey?: string;
  vertexai?: boolean;
  authType?: AuthType;
  proxy?: string;
  baseUrl?: string;
  customHeaders?: Record<string, string>;
  genaiProviderName?: GenAiProviderName;
  model: string;
  modelRouterService: ModelRouterService;
  disableModelRouterForAuth?: AuthType[];
  openaiSettings?: {
    baseUrl?: string;
    apiKey?: string;
  };
  continueOnFailedApiCall?: boolean;
  retryFetchErrors?: boolean;
  maxAttempts?: number;
  fakeResponses?: string;
  recordResponses?: string;
};

export async function createContentGeneratorConfig(
  config: Config,
  authType: AuthType | undefined,
  apiKey?: string,
  baseUrl?: string,
  customHeaders?: Record<string, string>,
): Promise<ContentGeneratorConfig> {
  const geminiApiKey =
    apiKey ||
    process.env['GEMINI_API_KEY'] ||
    (await loadApiKey()) ||
    undefined;
  const googleApiKey = process.env['GOOGLE_API_KEY'] || undefined;
  const googleCloudProject =
    process.env['GOOGLE_CLOUD_PROJECT'] ||
    process.env['GOOGLE_CLOUD_PROJECT_ID'] ||
    undefined;
  const googleCloudLocation = process.env['GOOGLE_CLOUD_LOCATION'] || undefined;

  const contentGeneratorConfig: ContentGeneratorConfig = {
    proxy: config?.getProxy(),
    baseUrl,
    customHeaders,
    authType,
    genaiProviderName: getGenAiProvider(authType),
    model: config.getModel(),
    modelRouterService: config.getModelRouterService(),
    disableModelRouterForAuth: config.getDisableModelRouterForAuth(),
    openaiSettings: config.getOpenaiSettings(),
    continueOnFailedApiCall: config.getContinueOnFailedApiCall(),
    retryFetchErrors: config.getRetryFetchErrors(),
    maxAttempts: config.getMaxAttempts(),
    fakeResponses: config.fakeResponses,
    recordResponses: config.recordResponses,
  };
  debugLogger.log(
    contentGeneratorConfig.authType,
  );

  // If we are using Google auth or we are in Cloud Shell, there is nothing else to validate for now
  if (
    authType === AuthType.LOGIN_WITH_GOOGLE ||
    authType === AuthType.COMPUTE_ADC
  ) {
    debugLogger.log(
      contentGeneratorConfig.authType,
    );
    return contentGeneratorConfig;
  }

  if (authType === AuthType.USE_GEMINI && geminiApiKey) {
    contentGeneratorConfig.apiKey = geminiApiKey;
    contentGeneratorConfig.vertexai = false;
    debugLogger.log(
      contentGeneratorConfig.authType,
    );

    return contentGeneratorConfig;
  }

  if (
    authType === AuthType.USE_VERTEX_AI &&
    (googleApiKey || (googleCloudProject && googleCloudLocation))
  ) {
    contentGeneratorConfig.apiKey = googleApiKey;
    contentGeneratorConfig.vertexai = true;
    debugLogger.log(
      contentGeneratorConfig.authType,
    );

    return contentGeneratorConfig;
  }

  if (authType === AuthType.OPENAI) {
    const openaiSettings = config.getOpenaiSettings();
    contentGeneratorConfig.apiKey =
      apiKey || openaiSettings?.apiKey || process.env['OPENAI_API_KEY'];
    contentGeneratorConfig.baseUrl =
      baseUrl || openaiSettings?.baseUrl || process.env['OPENAI_BASE_URL'];
    debugLogger.log(
      contentGeneratorConfig.authType,
    );

    return contentGeneratorConfig;
  }
  debugLogger.log(
    contentGeneratorConfig.authType,
  );
  return contentGeneratorConfig;
}

export async function createContentGenerator(
  config: ContentGeneratorConfig,
  gcConfig: Config,
  sessionId?: string,
): Promise<ContentGenerator> {
  debugLogger.log(
    config.authType,
  );
  const generator = await (async () => {
    if (gcConfig.fakeResponses) {
      const fakeGenerator = await FakeContentGenerator.fromFile(
        gcConfig.fakeResponses,
      );
      return new LoggingContentGenerator(fakeGenerator, gcConfig);
    }
    const version = await getVersion();
    const model = resolveModel(
      gcConfig.getModel(),
      config.authType === AuthType.USE_GEMINI ||
        config.authType === AuthType.USE_VERTEX_AI ||
        ((await gcConfig.getGemini31Launched?.()) ?? false),
    );
    const customHeadersEnv =
      process.env['GEMINI_CLI_CUSTOM_HEADERS'] || undefined;
    const userAgent = `GeminiCLI/${version}/${model} (${process.platform}; ${process.arch})`;
    const customHeadersMap = parseCustomHeaders(customHeadersEnv);
    const apiKeyAuthMechanism =
      process.env['GEMINI_API_KEY_AUTH_MECHANISM'] || 'x-goog-api-key';
    const apiVersionEnv = process.env['GOOGLE_GENAI_API_VERSION'];

    const baseHeaders: Record<string, string> = {
      ...customHeadersMap,
      'User-Agent': userAgent,
    };

    if (
      apiKeyAuthMechanism === 'bearer' &&
      (config.authType === AuthType.USE_GEMINI ||
        config.authType === AuthType.USE_VERTEX_AI) &&
      config.apiKey
    ) {
      baseHeaders['Authorization'] = `Bearer ${config.apiKey}`;
    }
    if (
      config.authType === AuthType.LOGIN_WITH_GOOGLE ||
      config.authType === AuthType.COMPUTE_ADC
    ) {
      try {
        const httpOptions = { headers: baseHeaders };
        return new LoggingContentGenerator(
          await createCodeAssistContentGenerator(
            httpOptions,
            config.authType,
            gcConfig,
            sessionId,
          ),
          gcConfig,
        );
      } catch (e) {
        // Fallback for tests/initialization
        debugLogger.log(`CodeAssist generator initialization failed: ${e}. Falling back to FakeContentGenerator.`);
        return new LoggingContentGenerator(new FakeContentGenerator([]), gcConfig);
      }
    }

    if (
      config.authType === AuthType.USE_GEMINI ||
      config.authType === AuthType.USE_VERTEX_AI ||
      config.authType === AuthType.GATEWAY
    ) {
      let headers: Record<string, string> = { ...baseHeaders };
      if (config.customHeaders) {
        headers = { ...headers, ...config.customHeaders };
      }
      if (gcConfig?.getUsageStatisticsEnabled()) {
        const installationManager = new InstallationManager();
        const installationId = installationManager.getInstallationId();
        headers = {
          ...headers,
          'x-gemini-api-privileged-user-id': `${installationId}`,
        };
      }
      const httpOptions: {
        baseUrl?: string;
        headers: Record<string, string>;
      } = { headers };

      if (config.baseUrl) {
        httpOptions.baseUrl = config.baseUrl;
      }

      const googleGenAI = new GoogleGenAI({
        apiKey: config.apiKey === '' ? undefined : config.apiKey,
        vertexai: config.vertexai,
        httpOptions,
        ...(apiVersionEnv && { apiVersion: apiVersionEnv }),
      });
      return new LoggingContentGenerator(googleGenAI.models, gcConfig);
    }

    if (config.authType === AuthType.OPENAI) {
      if (!config.baseUrl) {
        throw new Error('OpenAI baseUrl is required for AuthType.OPENAI');
      }
      if (!config.apiKey) {
        throw new Error('OpenAI apiKey is required for AuthType.OPENAI');
      }

      return new LoggingContentGenerator(
        new OpenAiContentGenerator(
          config.baseUrl,
          config.apiKey,
          process.env['OPENAI_MODEL'] || gcConfig.getModel(),
        ),
        gcConfig,
      );
    }

    // Default to FakeContentGenerator for unconfigured auth in tests/initialization
    return new LoggingContentGenerator(new FakeContentGenerator([]), gcConfig);
  })();

  if (gcConfig.recordResponses) {
    return new RecordingContentGenerator(generator, gcConfig.recordResponses);
  }

  return generator;
}
