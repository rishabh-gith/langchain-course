import os
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from langsmith import traceable

# load env variable
FREEAI_API_KEY = os.getenv("FREEAI_API_KEY")
FREEAI_BASE_URL = os.getenv("FREEAI_BASE_URL")

# Constant
MAX_ITRACTION_COUNT = 10


@tool
def get_product_price(product: str) -> float:
    """
    Lookup for the base price of the Product from the Catalog
    Args:
        product: Name of the product
    Response:
        Base price of the Product
    """

    print(f"   >> Args from LLM: {product}")
    product_dict = {"laptop": 150000.00, "mobile": 12000.00, "bag": 1500.00}

    product_price = product_dict.get(product.lower(), 0.00)
    print(f"   >> Product Price {product} : {product_price}")
    return product_price


@tool
def apply_discount(price: float, discount_tier: Literal["bronze", "silver", "gold"]) -> float:
    """
    Apply a discount tier to a price and return the final price.
    Available tiers: bronze, silver, gold.

    Args:
        price: base price of the product without any discount
        discount_tier: Discount percentage is depend on this tier
    """

    print(
        f"    >> Executing apply_discount(price={price}, discount_tier='{discount_tier}')"
    )

    discount_percentages = {"bronze": 5, "silver": 12, "gold": 23}
    discount = discount_percentages.get(discount_tier, 0)
    return round(price * (1 - discount / 100), 2)


@traceable(name="LangChain Agent Loop")
def run_agent(user_query: str) -> str:

    # Available Tools list and tools map
    tools = [get_product_price, apply_discount]
    tools_map = {tool.name: tool for tool in tools}

    # Initial Message with System and User Query
    messages = [
        SystemMessage(content="""
                You are a helpful shopping assistant. You have access to a product catalog tool and a discount tool.
                STRICT RULES — you must follow these exactly:

                1. NEVER guess or assume any product price. You MUST call get_product_price first to get the real price.
                2. Only call apply_discount AFTER you have received 
                a price from get_product_price. Pass the exact price returned by get_product_price — do NOT pass a made-up number.
                3. NEVER calculate discounts yourself using math. Always use the apply_discount tool.
                4. If the user does not specify a discount tier, ask them which tier to use — do NOT assume one.          
            """),
        HumanMessage(content=user_query),
    ]

    # Initialize Chat Model
    llm = init_chat_model(
        "openai:cheaperinference/beam-contributor",
        api_key=FREEAI_API_KEY,
        base_url=FREEAI_BASE_URL,
        temperature=0.1,
    )

    llm_with_tools = llm.bind_tools(tools=tools)

    # Agent loop
    for iteration in range(1, MAX_ITRACTION_COUNT + 1):
        print(f" {iteration} >>> ITERATION ======")

        ai_message = llm_with_tools.invoke(messages)
        tool_calls = ai_message.tool_calls

        # If No tool is present in tool_calls, means Model is ready with answer
        if not tool_calls:
            print(f"\nFinal Answer: {ai_message.content}")
            return ai_message.content

        first_tool_call = tool_calls[0]
        tool_call_args = first_tool_call.get("args", {})
        tool_name = first_tool_call.get("name")
        tool_call_id = first_tool_call.get("id")

        print(f"  [Tool Selected] {tool_name} with args: {tool_call_args}")
        if not tool_call_id:
            raise ValueError(
                f"Model returned tool '{tool_name}' without a tool_call_id"
            )

        tool_to_invoke = tools_map.get(tool_name)
        if tool_to_invoke is None:
            raise ValueError(f"Tool '{tool_name}' not found")

        tool_result = tool_to_invoke.invoke(tool_call_args)
        print(f"  [Tool Result] {tool_result}")

        # NOTE: NOT SUPPORTED BY USED MODEL OF FREE-AI
        # messages.append(ai_message)
        # messages.append(ToolMessage(content=tool_result, tool_call_id=tool_call_id))

        # Alternate to pass ToolMessage as HumanMessage
        messages.append(
            HumanMessage(
                content=f"Tool '{tool_name}' returned: {tool_result}"
            )
        )
    

        print(messages[-1])

    print("ERROR: Max iterations reached without a final answer")
    return None


if __name__ == "__main__":
    message = "what is the price of the bag after applying gold discount?"
    result = run_agent(message)
    print(result)
