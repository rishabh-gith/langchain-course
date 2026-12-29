import os

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from tavily import TavilyClient

# Load env variable
FREEAI_API_KEY = os.getenv("FREEAI_API_KEY")
FREEAI_BASE_URL = os.getenv("FREEAI_BASE_URL")


# Create a Tavily Client 
tavily = TavilyClient()

# and Tavily Client for searching
@tool
def search(query: str) -> str:
    """
    Tool that searches over internet
    Args:
        query : The query to serach for
    Returns:
        The search result
    """
    print(f"Look call made by LLM with input: {query}")
    return tavily.search(query=query)


# Create an object of ChatModel
llm = ChatOpenAI(
    model="auto/coding:free",
    openai_api_key=FREEAI_API_KEY,
    openai_api_base=FREEAI_BASE_URL,
    temperature=0.1,
    max_tokens=2048,
)

# Create tools
tools = [search]

# Create Human Message
humanMsg = HumanMessage(content="Get latest top 5 job posting from linkedin for AI engineer with skills like Langchain and langGraph")

# Create Agent
agent = create_agent(model=llm, tools=tools)


def main():
    print("Execution Starts")
    result = agent.invoke({"messages": humanMsg})
    print(result)


if __name__ == "__main__":
    main()
