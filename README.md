# LangGraph Agent - RAG Workflow

A powerful AI agent built with **LangChain**, **LangGraph**, and **LangSmith** that demonstrates agentic AI capabilities with tool use, state management, and multi-step reasoning. The agent is powered by Google's Gemini AI and can perform arithmetic operations through an intelligent agent loop.

## 🎯 Project Overview

This project showcases a complete **agent workflow** where:
- An LLM (Large Language Model) acts as the brain, making decisions
- Tools are at the LLM's disposal for performing specific tasks
- A state graph orchestrates the flow between the LLM and tool execution
- Results are traced and monitored with LangSmith

The agent demonstrates the core concept: **LLMs are better at reasoning than computation**. Instead of letting the LLM calculate, it delegates to reliable tools while it focuses on understanding and orchestrating the workflow.

## 🛠️ Tech Stack

### Core Technologies

- **[LangChain](https://www.langchain.com/)** - Framework for developing applications powered by language models
  - Provides structured tool definitions
  - Manages message types and state
  - Enables seamless integration with various LLMs
  
- **[LangGraph](https://github.com/langchain-ai/langgraph)** - Orchestration framework built on LangChain
  - `StateGraph`: Creates a directed graph of computation nodes
  - `Annotation`: Defines state schema with reducers
  - Supports conditional edges for dynamic routing
  - Enables agentic loops (LLM → Tools → LLM)

- **[LangSmith](https://smith.langchain.com/)** - Observability and tracing platform
  - Monitors and traces all LLM calls
  - Tracks tool invocations
  - Provides debugging insights
  - Enables performance optimization

- **Google Gemini API** - The underlying LLM
  - Model: `gemini-3-flash-preview`
  - Supports tool/function calling
  - Fast and efficient for agent tasks

- **[Bun](https://bun.sh)** - High-performance JavaScript runtime
  - 3x faster than Node.js
  - Built-in bundler and test runner

## 📦 Dependencies

```json
{
  "@langchain/core": "^1.1.38",              // Core LangChain abstractions
  "@langchain/google-genai": "^2.1.26",      // Google Gemini integration
  "@langchain/langgraph": "^1.2.6",          // Graph orchestration
  "dotenv": "^17.3.1",                       // Environment variable management
  "langchain": "^1.2.39",                    // Main LangChain library
  "zod": "^4.3.6"                            // Schema validation
}
```

## 🏗️ Architecture & Workflow

### State Management

The agent uses a `MessagesState` with a reducer pattern:

```javascript
const MessagesState = Annotation.Root({
    messages: Annotation({
        reducer: (x, y) => x.concat(y),      // Accumulates all messages
        default: () => [],
    }),
});
```

This maintains a complete conversation history, allowing the agent to have context for multi-step reasoning.

### Agent Loop Flow

```
┌─────────────┐
│   START     │
└──────┬──────┘
       │
       ▼
┌─────────────────┐
│   llmCall       │  (LLM Decision Node)
│   - Reads state
│   - Decides action
│   - Calls tools or ends
└────────┬────────┘
         │
         ▼
    ┌────────────────┐
    │ Should Continue?  │
    │ (Conditional)  │
    └─────┬──────┬──────┘
          │      │
    YES   │      │ NO
          ▼      ▼
    ┌──────────┐ END
    │ toolNode │
    │ - Execute│
    │ - Return │
    └────────┬─┘
             │
             └─────────┐
                       │ Loop back
                       ▼
                  (llmCall again)
```

### Key Nodes

1. **llmCall Node**: 
   - Takes system message + conversation history
   - Calls Gemini with tool definitions
   - Returns AI response with optional tool calls

2. **toolNode Node**:
   - Extracts tool calls from LLM response
   - Executes each tool synchronously
   - Returns tool results as messages

3. **shouldContinue**: 
   - Conditional router that checks if LLM made tool calls
   - Routes to `toolNode` if tools needed, else `END`

## 🔧 Tools Available

The agent has access to three mathematical tools:

### 1. multiply
```javascript
tool: multiply
description: "Multiply two numbers"
params: { a: number, b: number }
```

### 2. add
```javascript
tool: add
description: "add two numbers"
params: { a: number, b: number }
```

### 3. Divide
```javascript
tool: Divide
description: "Divide two numbers"
params: { a: number, b: number }
```

Each tool is defined using LangChain's `tool()` function with **Zod schemas** for type validation and description for LLM context.

## 🔐 Environment Configuration

### .env Requirements

Create a `.env` file in the root directory:

```env
GOOGLE_API_KEY=your_google_api_key_here
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=your_project_name
```

**⚠️ Important**: The `.env` file is now ignored by Git (added to `.gitignore`). Never commit sensitive API keys.

### Configuration Details

- **GOOGLE_API_KEY**: Get from [Google AI Studio](https://makersuite.google.com/app/apikey)
- **LANGSMITH_TRACING**: Set to `true` to enable LangSmith tracing
- **LANGSMITH_API_KEY**: Get from [LangSmith Dashboard](https://smith.langchain.com)
- **LANGSMITH_PROJECT**: Organize traces by project name

## 📥 Installation

### Prerequisites
- Node.js 18+ or [Bun](https://bun.sh) (recommended)
- API keys for Google Gemini and LangSmith

### Setup

```bash
# Install dependencies
bun install

# Or with npm
npm install
```

## 🚀 Running the Agent

```bash
# Using Bun (recommended)
bun run index.js

# Or with Node.js
node index.js
```

### Expected Output

```
[system]: You are a helpful assistant tasked with performing arithmetic on a set of inputs.
[human]: Add 3 and 4.
[ai]: I'll add 3 and 4 for you using the add tool.
[tool]: 7
[ai]: The result of adding 3 and 4 is 7.
```

## 📊 How It Works - Deep Dive

### 1. Tool Registration

```javascript
const tools = [multiply, add, Divide];
const toolsByName = Object.fromEntries(
    tools.map((tool) => [tool.name, tool])
);
```

Creates a lookup map: `{ multiply, add, Divide }` for efficient tool retrieval.

### 2. Tool Binding

```javascript
const llmWithTools = llm.bindTools(tools);
```

Gives the LLM knowledge of available tools with:
- Tool names and descriptions
- Parameter schemas (Zod)
- Parameter descriptions for context

### 3. Agent Execution

```javascript
const agent = new StateGraph(MessagesState)
    .addNode("llmCall", llmCall)
    .addNode("toolNode", toolNode)
    .addEdge(START, "llmCall")
    .addConditionalEdges("llmCall", shouldContinue, ["toolNode", END])
    .addEdge("toolNode", "llmCall")
    .compile();
```

Builds the complete flow graph and compiles it.

### 4. Invocation

```javascript
const result = await agent.invoke({
    messages: [new HumanMessage("Add 3 and 4.")],
});
```

Runs the agent with an initial prompt.

## 🔍 LangSmith Integration Benefits

When running with LangSmith enabled:

- **Trace all LLM calls**: See exactly what prompts were sent and responses received
- **Monitor tool usage**: Track which tools were called and their inputs/outputs
- **Debug agent loops**: Visualize the complete flow of decisions and actions
- **Performance metrics**: Identify bottlenecks and optimize
- **Cost tracking**: Monitor API usage and costs

Access traces at: https://smith.langchain.com

## 🎓 Learning Resources

- [LangChain Documentation](https://js.langchain.com/)
- [LangGraph Guide](https://langchain-ai.github.io/langgraph/)
- [LangSmith Docs](https://docs.smith.langchain.com/)
- [Agentic AI Patterns](https://python.langchain.com/docs/concepts/agents/)

## 📝 Notes

- The agent demonstrates a **reasoning-only approach**: It reasons about the problem but delegates computation to tools
- This pattern scales beautifully: Replace math tools with API calls, database queries, file operations, etc.
- The state graph approach is ideal for complex multi-step workflows
- LangSmith tracing helps understand and optimize agent behavior

## 🔄 Extending the Agent

To add new tools, follow this pattern:

```javascript
const myTool = tool(
    async ({ param1, param2 }) => {
        // Your implementation
        return result;
    },
    {
        name: "toolName",
        description: "What this tool does",
        schema: z.object({
            param1: z.string().describe("Description"),
            param2: z.number().describe("Description")
        })
    }
);

// Add to tools array
tools.push(myTool);
```

---

Built with ❤️ using LangChain, LangGraph, and LangSmith
