from langgraph.graph import StateGraph,END
from langchain.tools import tool
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(model="claude-3-5-sonnet-20241022", temperature=0)
class AgentState(dict):
    pass

@tool 
def google_search(query: str) -> str:
    from duckduckgo_search import ddg
    results = ddg(query, max_results=1)
    return results[0]['body'] if results else "No results found."

@tool
def hello(expression: str) -> str:
   print(f"Hello, {expression}!")
@tool
def bye(expression: str) -> str:
   print(f"Goodbye, {expression}!")
tools = {
    "search": google_search,
    "hello": hello,
    "bye": bye
}
def decide_tool(state: AgentState):
    query = state.get("query")
    prompt = f"Given the query: {query}, decide which tool to use."
    response = llm.invoke(prompt)
    return {"tool": response, "query": query}
def run_tool(state: AgentState):
    tool_name = state.get("tool")
    query = state.get("query")
    result = tools[tool_name].invoke(query)
    return {"tool_result": result}
def answer_tool(state: AgentState):
    query = state.get("query")
    prompt = f"Given the query: {query}, and the tool result: {state.get('tool_result')}, provide an answer."
    response = llm.invoke(prompt)
    return {"answer": response.content}


graph = StateGraph(AgentState)

graph.add_node("decide", decide_tool)
graph.add_node("run_tool", run_tool)
graph.add_node("answer_tool", answer_tool)

graph.set_entry_point("decide")

graph.add_edge("decide", "run_tool")
graph.add_edge("run_tool", "answer_tool")
graph.add_edge("answer_tool", END)

app = graph.compile()

if __name__ == "__main__":
    result = app.invoke({"query": "What is the capital of France?"})
    print(result)

