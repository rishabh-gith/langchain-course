import os
from typing import List
from pydantic import BaseModel, Field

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
    # model="auto/coding:free", # Doesn't Supports strucutred output
    model="cheaperinference/nemotron-3.5-lightning-free", # Supports strucutred output
    openai_api_key=FREEAI_API_KEY,
    openai_api_base=FREEAI_BASE_URL
)

# Create tools
tools = [TavilySearch()]

# Create Human Message
humanMsg = HumanMessage(content="Delhi's Temperature")

# To Accept the response from an agent in Structure Format
class Reference(BaseModel):
    """
        Schema of the souce used by an Agent
    """
    url: str = Field(description="Reference URL")

class AgentResponse(BaseModel):
    """
        Schema of the Agents Response
    """
    response: str = Field(description="Final response of the Agent", max_length=200)
    reference: List[Reference] = Field(default_factory=list, description="The list of sources to generate the Answer")


# Create Agent
agent = create_agent(model=llm, tools=tools, response_format=AgentResponse)

def main():
    print("Execution Starts")
    result = agent.invoke({"messages": [humanMsg]})
    print(result)


if __name__ == "__main__":
    main()
