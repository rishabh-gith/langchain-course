import os

from dotenv import load_dotenv

load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch

# Load env variable
FREEAI_API_KEY = os.getenv("FREEAI_API_KEY")
FREEAI_BASE_URL = os.getenv("FREEAI_BASE_URL")


# Create an object of ChatModel
llm = ChatOpenAI(
    model="auto/coding:free",
    openai_api_key=FREEAI_API_KEY,
    openai_api_base=FREEAI_BASE_URL
)

# Create tools
tools = [TavilySearch()]

# Create Human Message
humanMsg = HumanMessage(content="Get top 10 tredings on X in India")

# Create Agent
agent = create_agent(model=llm, tools=tools)


def main():
    print("Execution Starts")
    result = agent.invoke({"messages": humanMsg})
    print(result)


if __name__ == "__main__":
    main()
