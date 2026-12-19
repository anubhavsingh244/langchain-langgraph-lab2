# Beginner LangGraph & LangChain Project

This repository contains a **beginner‑level** example that shows how to combine **LangChain** and **LangGraph** to build a simple conversational agent. The project includes:

* **Clear comments** explaining each step.
* **Basic logging** so you can see what the graph is doing.
* A **simple state machine** defined with LangGraph.
* Placeholder for your **API key** (set via environment variable at runtime).

---

## Table of Contents

1. [Project Structure](#project-structure)
2. [Installation](#installation)
3. [Running the Agent](#running-the-agent)
4. [Customising & Debugging](#customising--debugging)
5. [Explanation of the Code](#explanation-of-the-code)

---

## Project Structure

```
.
├── README.md              # You are here
├── requirements.txt       # Python dependencies
├── .env.example          # Example environment variables (not committed)
└── src/
    └── main.py           # Core example code
```

---

## Installation

1. **Clone** the repo (or download the files).
2. Create a virtual environment (optional but recommended):

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Copy the example env file and add your keys:

   ```bash
   cp .env.example .env
   ```

   Then edit `.env` and insert your **OpenAI API key** (or any other LLM provider you prefer).

---

## Running the Agent

```bash
python -m src.main
```

You should see logged messages and a simple interactive loop where you can type messages. The graph will pass your input through a language model and return a response.

---

## Customising & Debugging

* **Add more nodes/edges** to the graph in `src/main.py` to change the flow.
* The built‑in `logging` calls will print each step (e.g., "Node A entered", "Model response received").
* If you want more detailed debugging, set the `LANGCHAIN_TRACING_V2=1` environment variable and LangChain will emit trace logs.

---

## Explanation of the Code

(See the inline comments in `src/main.py` for a line‑by‑line breakdown, but the high‑level flow is:

1. **State definition** – a simple dict holding the user message and the model's reply.
2. **Node functions** – small functions that take the state, do some work, and return an updated state.
3. **Graph construction** – `StateGraph` from LangGraph wires the nodes together.
4. **Runtime loop** – the script reads input from the console, feeds it to the graph, and prints the model's response.

The code is intentionally minimal so you can see the essential pieces without being overwhelmed.

---

## Graph anatomy (for beginners)

- **1 compiled graph** (`app`) – created once with `build_graph().compile()`.
- **5 nodes** – `user_input`, `model_response`, `debug`, `filter_long`, `format`. Each is a small, well‑commented function in `src/main.py`.
- **6 edges** – the arrows that connect the nodes; they form a linear pipeline with a tiny “filter → format” branch.
  - entry point → `user_input` → `model_response` → `debug` → `filter_long` → `format` → `END`
- **1 state** – `ChatState` carries the conversation history (`messages` list). All nodes receive and return the same dict, so you always know what data is flowing.

Understanding these four numbers makes it easy to extend the graph (add a node, change an edge, or introduce conditional edges) without getting lost.

--- 

## Explanation of the Code

(See the inline comments in `src/main.py` for a line‑by‑line breakdown, but the high‑level flow is:

1. **State definition** – a simple dict holding the user message and the model's reply.
2. **Node functions** – small functions that take the state, do some work, and return an updated state.
3. **Graph construction** – `StateGraph` from LangGraph wires the nodes together.  
   *The graph now uses **conditional edges**: after the `filter_long_messages_node` the graph decides whether to go to `format_response_node` or directly to `END` based on the message length. This is demonstrated with `add_conditional_edges` in `build_graph()`.*
4. **Runtime loop** – the script reads input from the console, feeds it to the graph, and prints the model's response.

If you want to experiment with true conditional branching, look at the `build_graph()` function where `add_conditional_edges` is used to route based on `len(state["messages"][-1].content) > 200`.

The code is intentionally minimal so you can see the essential pieces without being overwhelmed.
