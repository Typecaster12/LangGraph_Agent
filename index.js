//! A function that an AI agent can call to perform real-world actions
//so our LLM will use this tool to give response
//this this case the calculation is very small LLM ca easly doit in just seconds, but for real world aplication 
//we have to use this tool instead of LLm calculating things
//*rg => How many users signed up today? => getTodaysUsers() => llm use this tool to give response
import { ChatGoogleGenerativeAI } from "@langchain/google-genai";
import { tool } from "@langchain/core/tools";
import { z } from "zod";
import { SystemMessage, AIMessage, ToolMessage, HumanMessage } from "@langchain/core/messages";
import { StateGraph, START, END, Annotation } from "@langchain/langgraph";
import { config } from "dotenv";

//so that our .env loads;
config(); 

//the llm;
const llm = new ChatGoogleGenerativeAI({
    apiKey: process.env.GOOGLE_API_KEY,
    model: "gemini-3-flash-preview"
});

// MessagesState fix
const MessagesState = Annotation.Root({
    messages: Annotation({
        reducer: (x, y) => x.concat(y),
        default: () => [],
    }),
});

const multiply = tool(
    async ({ a, b }) => {
        return a * b;
    },
    //!this is the schema(name of tool, its description, and context for llm);
    {
        name: "multiply",
        description: "Multiply two numbers",
        schema: z.object({
            //*context for ai(what is {a} and what is {b} here);
            a: z.number().describe('second numer'),
            b: z.number().describe('second numer')
        })
    }
);

const add = tool(
    async ({ a, b }) => {
        return a + b;
    },
    {
        name: "add",
        description: "add two numbers",
        schema: z.object({
            a: z.number().describe('second numer'),
            b: z.number().describe('second numer')
        })
    }
);

const Divide = tool(
    async ({ a, b }) => {
        return a / b;
    },
    {
        name: "Divide",
        description: "Divide two numbers",
        schema: z.object({
            a: z.number().describe('first numer'),
            b: z.number().describe('second numer')
        })
    }
);

const tools = [multiply, add, Divide];
//we get something like this;
//*tools.map((tool) => [tool.name, tool]) = ["multiply", multiply]
/*
Object.fromEntries converts above array into => {
  multiply: multiply,
  add: add,
  divide: divide
}
*/

//now we have complete object of tools with its name(in key value pair);
const toolsByName = Object.fromEntries(tools.map((tool) => [tool.name, tool]));

//now from this line, our llm have context of our tools;
const llmWithTools = llm.bindTools(tools);

//model node;
//this is our brain
//what it does:
/*
Reads conversation
Decides what to do
Decides whether to call tool
Generates response
*/
const llmCall = async (state) => {
    const response = await llmWithTools.invoke([
        new SystemMessage(
            "You are a helpful assistant tasked with performing arithmetic on a set of inputs."
        ),
        ...state.messages,
    ]);

    return {
        messages: [response],
        llmCalls: 1,
    };
};

//tool node;
/*
    Reads AI decision
    Executes tool
    Returns tool result
*/
//so if model needs tool, this tool node will executes the tool and give response;
const toolNode = async (state) => {
    const lastMessage = state.messages.at(-1);

    if (lastMessage == null || !AIMessage.isInstance(lastMessage)) {
        return { messages: [] };
    }

    const result = [];

    for (const toolCall of lastMessage.tool_calls ?? []) {
        const tool = toolsByName[toolCall.name];
        const observation = await tool.invoke(toolCall);
        result.push(observation);
    }
    return { messages: result };
};


//the conditional state/end logic;
//if llm wants to use more tool then loop back for tool execution else this logic will end the tool execution and move to the next flow;
const shouldContinue = (state) => {
    const lastMessage = state.messages.at(-1);

    // Check if it's an AIMessage before accessing tool_calls
    if (!lastMessage || !AIMessage.isInstance(lastMessage)) {
        return END;
    }

    // If the LLM makes a tool call, then perform an action
    if (lastMessage.tool_calls?.length) {
        return "toolNode";
    }

    // Otherwise, we stop (reply to the user)
    return END;
};

//for building and compiling agent;
const agent = new StateGraph(MessagesState)
    .addNode("llmCall", llmCall)
    .addNode("toolNode", toolNode)
    .addEdge(START, "llmCall")
    .addConditionalEdges("llmCall", shouldContinue, ["toolNode", END])
    .addEdge("toolNode", "llmCall")
    .compile();

// Invoke
const result = await agent.invoke({
    messages: [new HumanMessage("Add 3 and 4.")],
});

for (const message of result.messages) {
    console.log(`[${message._getType()}]: ${message.content}`);
}