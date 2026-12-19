"""Beginner‑level LangGraph + LangChain example.

This script demonstrates a very simple conversational agent.
It uses:
* **LangChain** for the ChatOpenAI wrapper.
* **LangGraph** to define a tiny state machine (graph).
* Standard Python **logging** so you can see what each node does.
* An **environment variable** for the OpenAI API key (set later or via .env).
* A few extra nodes and conditional edges to show how you can branch
  the graph's flow.

Press Ctrl‑C to exit the interactive loop.
"""

import os
import logging
import sys
from typing import TypedDict, Annotated
import operator

from langchain_openai import ChatOpenAI

from langgraph.graph import StateGraph, END

# ----------------------------------------------------------------------
# 0️⃣  Optional: a simple pretty‑printer for debugging states
# ----------------------------------------------------------------------
try:
    from pprint import pprint  # noqa: F401  (used in debug_node)
except Exception:  # pragma: no cover
    pprint = lambda obj: None  # fallback if pprint isn't available

# ----------------------------------------------------------------------
# 1️⃣  Logging configuration
# ----------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,          # Change to logging.DEBUG for even more traces
    format="[%(asctime)s] %(levelname)s — %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("langgraph-demo")

# ----------------------------------------------------------------------
# 2️⃣  Load the OpenAI API key from the environment (or .env)
# ----------------------------------------------------------------------
api_key = os.getenv("OPENAI_API_KEY")
if not api_key:
    log.warning(
        "OPENAI_API_KEY not found in environment. "
        "Set it in your shell or create a .env file (see .env.example)."
    )
# We create the LLM object now; it will raise at call time if the key is missing.
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL_NAME", "gpt-3.5-turbo"),
    openai_api_key=api_key,
)

# ----------------------------------------------------------------------
# 3️⃣  State type – the data structure that flows through the graph
# ----------------------------------------------------------------------
class ChatState(TypedDict):
    """Simple state that holds the conversation history.

    Attributes:
        messages: a list of HumanMessage / AIMessage objects.
    """

    # operator.add makes LangGraph append new messages to the existing list
    messages: Annotated[list, operator.add]

# ----------------------------------------------------------------------
# 4️⃣  Helper / debugger node
# ----------------------------------------------------------------------


def debug_node(state: ChatState) -> ChatState:
    """Very simple node that just logs the current state.

    Useful when you want to inspect what the graph has processed so far.
    In a production setting you might replace this with a proper debugging
    tool or a LangSmith tracer.
    """
    log.info("🛡️  debug_node: state received -> messages count = %d", len(state["messages"]))
    # Uncomment the next line to print the whole message list (be careful with huge chats!)
    # pprint(state["messages"])
    return state


# ----------------------------------------------------------------------
# 5️⃣  Application‑specific nodes
# ----------------------------------------------------------------------


def user_input_node(state: ChatState) -> ChatState:
    """Node that logs the incoming user message.

    This is the entry point of our conversation.
    """
    last_msg = state["messages"][-1] if state["messages"] else None
    log.info("🛠️  user_input_node: received message -> %s", last_msg.content if last_msg else "empty")
    return state


def model_response_node(state: ChatState) -> ChatState:
    """Node that calls the LLM and appends the AI response.

    This is the "thinking" step of the agent.
    """
    log.info("🤖  model_response_node: invoking ChatOpenAI...")
    try:
        response = llm.invoke(state["messages"])
    except Exception as e:
        log.error("LLM invocation failed: %s", e)
        state["messages"].append(AIMessage(content=f"Error: {e}"))
        return state

    log.info("✅  model_response_node: received response (%d chars): %s", len(response.content), response.content[:60] + ("…" if len(response.content) > 60 else ""))
    state["messages"].append(response)  # append the AI message
    return state


def filter_long_messages_node(state: ChatState) -> ChatState:
    """Optional filter: if the latest AI message is longer than 200 characters,
    we truncate it and log a warning.

    This node shows how you can reshape the state before it reaches END.
    """
    if not state["messages"]:
        return state

    last = state["messages"][-1]
    # Only care about AIMessage; if it's HumanMessage we skip filtering
    if isinstance(last, AIMessage) and len(last.content) > 200:
        log.warning("⚠️  filter_long_messages_node: AI message too long (%d chars), truncating.", len(last.content))
        truncated = last.content[:200] + "..."
        # Replace the last message with a truncated version
        state["messages"][-1] = AIMessage(content=truncated)
    else:
        log.debug("✅  filter_long_messages_node: message length OK (%d chars).", len(last.content) if isinstance(last, AIMessage) else 0)
    return state


def format_response_node(state: ChatState) -> ChatState:
    """Optional formatting node: e.g., ensure the AI reply starts with a capital letter.

    Demonstrates a simple post‑processing step.
    """
    if not state["messages"]:
        return state

    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.content:
        # Simple capitalisation demo
        formatted = last.content[0].upper() + last.content[1:]
        if formatted != last.content:
            log.info("🛠️  format_response_node: capitalising first letter of response.")
        state["messages"][-1] = AIMessage(content=formatted)
    return state


# ----------------------------------------------------------------------
# 6️⃣  Build the LangGraph with conditional edges
# ----------------------------------------------------------------------
def build_graph() -> StateGraph:
    """Wire the nodes together and return a compiled StateGraph.

    The graph looks like this:

        entry point
              |
              v
          user_input_node
              |
              v
          model_response_node
              |
          +--------------+
          |  conditional |
          +--------------+
          |      |
          v      v
      filter_long_messages_node   END
              |
              v
          format_response_node
              |
              v
              END
    """

    # Initialise the graph with our ChatState type
    graph = StateGraph(ChatState)

    # ---- Add all nodes ----
    graph.add_node("user_input", user_input_node)
    graph.add_node("model_response", model_response_node)
    graph.add_node("debug", debug_node)                # <-- optional inspector
    graph.add_node("filter_long", filter_long_messages_node)
    graph.add_node("format", format_response_node)

    # ---- Set entry point ----
    graph.set_entry_point("user_input")

    # ---- Linear edges up to the decision point ----
    graph.add_edge("user_input", "model_response")
    graph.add_edge("model_response", "debug")          # we log after the model call
    graph.add_edge("debug", "filter_long")            # always go to filter (could be conditional)

    # ---- Conditional edge: based on message count we may skip formatting ----
    # Here we simply always go to filter, then to format, then END.
    # You could replace this with `add_conditional_edges` if you want
    # dynamic branching (e.g., "if len(messages) > 5 -> END else -> format").


    # ---- Conditional edge: based on message length we may skip formatting ----
    # If the AI message is longer than 200 characters we go directly to END,
    # otherwise we continue to the format node.
    def should_format(state: ChatState) -> str:
        """Return "short" if the last AI message is <=200 chars, else "long"."""
        if not state["messages"]:
            return "long"
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and len(last.content) > 200:
            return "long"
        return "short"

    graph.add_conditional_edges(
        "filter_long",               # source node
        should_format,                # function that returns a string key
        {"short": "format", "long": END},  # mapping key -> target node
    )
    # The explicit add_edge calls below are no longer needed because the
    # conditional edges handle the routing.
    # The original edges are commented out but kept for reference:
    # graph.add_edge("filter_long", "format")
    # graph.add_edge("format", END)
    return graph


# Compile the graph once at module level.
app = build_graph().compile()

# ----------------------------------------------------------------------
# 7️⃣  Simple REPL loop
# ----------------------------------------------------------------------
def main_loop():
    log.info("🚀  Starting LangGraph demo. Type your message and press Enter.")
    log.info("🛑  Press Ctrl‑C (KeyboardInterrupt) to quit.\n")

    while True:
        try:
            user_text = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            log.info("👋  Exiting. Goodbye!")
            break

        if not user_text:
            continue

        # Start the graph with a HumanMessage
        initial_state: ChatState = {"messages": [HumanMessage(content=user_text)]}

        # Run the graph; invoke returns the final state after all edges are traversed.
        try:
            final_state = app.invoke(initial_state)
        except Exception as e:
            log.error("Graph execution error: %s", e)
            continue

        # Extract the last AI message to display
        ai_messages = [m for m in final_state["messages"] if isinstance(m, AIMessage)]
        if ai_messages:
            print(f"AI: {ai_messages[-1].content}")
        else:
            print("AI: (no response)")


if __name__ == "__main__":
    main_loop()