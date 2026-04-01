import argparse
import re
import sys
from datetime import datetime

from dotenv import load_dotenv
from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.tools import Tool
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain.agents import create_tool_calling_agent, AgentExecutor
from pydantic import BaseModel

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]


def clean_summary(text: str) -> str:
    text = re.sub(r"```json.*?```", "", text, flags=re.S)
    text = text.replace("**", "").replace("##", "").replace("*", "")
    text = text.replace("\n", " ")
    text = re.sub(r"\s{2,}", " ", text)
    return text.strip()


def save_to_txt(data: str, filename: str = "research_output.txt") -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    formatted_text = f"--- Research Output ---\nTimestamp: {timestamp}\n\n{data}\n\n"

    with open(filename, "a", encoding="utf-8") as f:
        f.write(formatted_text)

    return f"Data successfully saved to {filename}"


save_tool = Tool(
    name="save_text_to_file",
    func=save_to_txt,
    description="Saves structured research data to a text file.",
)

search = DuckDuckGoSearchRun()
search_tool = Tool(
    name="search",
    func=search.run,
    description="Search the web for information.",
)

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=100)
wiki_tool = WikipediaQueryRun(api_wrapper=api_wrapper)

DEFAULT_MODEL = "claude-sonnet-4-6"

parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are a research assistant that will help generate a research paper.
            Answer the user query and use necessary tools.
            Return only valid JSON and no extra commentary.
            The JSON must exactly follow this schema:
            {format_instructions}
            The summary should be a concise, plain-text paragraph without headings, bullets, or markdown styling.
            Do not use code fences or repeated text.
            """,
        ),
        ("placeholder", "{chat_history}"),
        ("human", "{query}"),
        ("placeholder", "{agent_scratchpad}"),
    ]
).partial(format_instructions=parser.get_format_instructions())

tools = [search_tool, wiki_tool, save_tool]

llm = ChatAnthropic(
    model_name=DEFAULT_MODEL,
    streaming=False,
    disable_streaming=True,
    temperature=0.0,
    max_tokens_to_sample=1024,
    max_retries=4,
)

agent = create_tool_calling_agent(
    llm=llm,
    prompt=prompt,
    tools=tools,
)

agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)


def get_query() -> str:
    parser = argparse.ArgumentParser(description="Run the research agent.")
    parser.add_argument("--query", "-q", help="Research query to answer.")
    args = parser.parse_args()
    if args.query:
        return args.query
    return input("What can I help you research? ")


def main() -> None:
    query = get_query()

    try:
        raw_response = agent_executor.invoke({"query": query})
    except Exception as exc:
        print("Agent execution failed:", exc)
        sys.exit(1)

    output = raw_response.get("output") if isinstance(raw_response, dict) else None
    response_text = ""
    if isinstance(output, str):
        response_text = output
    elif isinstance(output, list) and output:
        first = output[0]
        if isinstance(first, dict):
            response_text = first.get("text", "")
        else:
            response_text = str(first)

    if not response_text:
        print("No text returned from the agent. Raw response:", raw_response)
        sys.exit(1)

    response_text = re.sub(r"```(?:json)?", "", response_text)

    try:
        structured_response = parser.parse(response_text)
        structured_response.summary = clean_summary(structured_response.summary)

        print("\n===== Research Result =====")
        print(f"Topic: {structured_response.topic}\n")
        print("Summary:")
        print(structured_response.summary + "\n")
        print("Sources:")
        for source in structured_response.sources:
            print(f"- {source}")
        print("\nTools used:")
        print(", ".join(structured_response.tools_used))
    except Exception as e:
        print("Error parsing response", e, "Raw Response -", raw_response)


if __name__ == "__main__":
    main()
