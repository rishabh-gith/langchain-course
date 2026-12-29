import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI

from config.AppConfig import settings as app_settings

load_dotenv()

# set environment variables for FreeAI API key and base URL
# os.environ["FREEAI_API_KEY"] = "test_freeai_api_key"


def main():
    print("Starting the LangChain course example with FreeAI model...")

    # Check if the environment variable is set
    # print(os.environ.get("FREEAI_API_KEY"))

    # Get the value of the environment variable
    # FREEAI_API_KEY = os.getenv("FREEAI_API_KEY")
    # FREEAI_BASE_URL = os.getenv("FREEAI_BASE_URL", "https://www.freeai.com/api/v1")
    FREEAI_API_KEY = app_settings.FREEAI_API_KEY
    FREEAI_BASE_URL = app_settings.FREEAI_BASE_URL

    person_information = """
        Elon Reeve Musk (born June 28, 1971) is an industrialist.
        He is the chief executive officer (CEO) and largest shareholder of Tesla and SpaceX and has been the wealthiest person in the world since 2025, briefly becoming the only trillionaire (in terms of US dollars) in June 2026; as of December 2026, Forbes estimates his net worth to be $919 billion.

        Born into the wealthy Musk family in Pretoria, South Africa, Musk emigrated to Canada in 1989; he has Canadian citizenship as his mother Maye was born there.
    """

    summary_template = """
        Give the information of {person_information} about a person and I want you to create:
        1. A short summary
        2. Two Interesting facts about them
    """

    # Using format string will not provide more clarity. So, we will use PromptTemplate class to create a prompt template.
    # Also PromptTemplate class will help us to create a prompt template that can be reused multiple times with different inputs.
    summary_prompt_template = PromptTemplate(
        input_variables=[
            "person_information"
        ],  # Pass list of input variables that will be used in the prompt template.
        template=summary_template,
    )

    llm = ChatOpenAI(
        model="auto/coding:free",  # point to FreeAI model
        openai_api_key=FREEAI_API_KEY,
        openai_api_base=FREEAI_BASE_URL,  # point to FreeAI endpoint
        temperature=0.7,
        max_tokens=2048,
    )

    # Create a chain that combines the 2 components - prompt template and the LLM
    # The chain will take the input variables from the prompt template and pass them to the LLM to generate a response.
    # This way of defining a chain is called LCEL (LangChain Expression Language) and is a more concise way of defining a chain.
    chain = summary_prompt_template | llm

    # Now we can call the chain with the input variables and get the output.
    # The input variables are passed as a dictionary where the keys are the input variable names and the values are the input variable values.
    # Chain is a runnable object that can be called with the input variables and will return the output.
    response = chain.invoke({"person_information": person_information})
    # print(response)
    print(
        response.content
    )  # response is an object of type LLMResult which has an attribute output_text that contains the generated text.


if __name__ == "__main__":
    main()
