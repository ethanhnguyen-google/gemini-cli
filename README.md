# Gemini CLI

Gemini CLI is an open-source AI agent for your terminal. It includes built-in
tools for file system operations, shell commands, and extensibility through the
Model Context Protocol (MCP).

You can connect Gemini CLI to **any local or on-prem OpenAI-compatible API
endpoint** (such as vLLM, Ollama, LM Studio, or your own custom server).

## Installation and Build

To build and test the CLI from source in your development environment:

1.  **Clone the repository**:

    ```bash
    git clone https://github.com/google-gemini/gemini-cli
    cd gemini-cli
    ```

2.  **Install dependencies and build**:

    ```bash
    npm install
    npm run build
    ```

3.  **Link for local development**:
    ```bash
    cd packages/cli
    npm link
    cd ../..
    ```
    You can now use the `gemini-dev` command.

## Quickstart with Ollama

1.  **Start Ollama**:
    ```bash
    ollama serve
    ```
2.  **Run Gemini CLI with a local model**:
    ```bash
    OPENAI_BASE_URL="http://localhost:11434/v1" \
    GEMINI_MODEL="llama3.2:1b" \
    gemini-dev -p "What is the capital of France?"
    ```

## Configuration Methods

### 1. Environment Variables

The CLI automatically detects these variables and switches to the OpenAI
provider.

```bash
OPENAI_BASE_URL="http://localhost:8000/v1" \
OPENAI_API_KEY="optional-key" \
GEMINI_MODEL="your-model-name" \
gemini-dev
```

### 2. CLI Flags

```bash
gemini-dev --auth-openai-base-url="http://localhost:8000/v1" \
           --auth-openai-api-key="optional-key" \
           --model="your-model-name"
```

### 3. Persistent Settings

1.  Open `~/.gemini/settings.json`.
2.  Add your local configuration under `security.auth`:

```json
{
  "security": {
    "auth": {
      "openai": {
        "baseUrl": "http://localhost:8000/v1",
        "apiKey": "optional-key"
      }
    }
  },
  "model": {
    "name": "your-model-name"
  }
}
```

3.  Run `gemini-dev`, type `/auth` in the chat, and select **OpenAI Spec
    Model**.

## Tool Calling

**Tool calling is supported and enabled by default.**

The CLI translates its internal tools (filesystem, shell, etc.) into the OpenAI
format. If your model struggles with tool execution, you can disable them
entirely:

```bash
gemini-dev --disable-tools -p "Hello"
```

## Usage Examples

Start an interactive session:

```bash
gemini-dev
```

Run a single prompt:

```bash
gemini-dev -p "Analyze the files in this directory"
```
