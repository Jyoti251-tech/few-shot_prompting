from langchain_ollama import ChatOllama
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage
)
from langchain_core.tools import tool


# ============================================================
# 1. CREATE TOOLS
# ============================================================

@tool
def get_deit_plan(food: str) -> str:
    """
    Returns a recommended diet for perticullar weight loss plan .
    """

    weightloss = {
        "fat loss ": [
            "low carbs ",
            "cucumber",
            "eggs",
            "fruits",
            "ragi",
            "paneer",
            "tofu"
        ],

        "streangth": [
            "milk ",
            "eggs",
            "protine",
            "chicken ",
            
        ],

      
    }

    foods= food.lower()

    if food in foods:
        return "\n".join(
            f"- {skill}"
            for skill in foods[food]
        )

    return "food is not availabe in deight "


@tool
def calculate_food_score(
    excersise_task: str,
    food_task: int
) -> str:
    """
    Calculates percentage of completed diet .
    """

    completed = len(
        [x for x in excersise_task.split(",") if x.strip()]
    )

    percentage = (completed / food_task) * 100

    return f"Diet completion: {percentage:.1f}%"


@tool
def get_deit_resources(topic: str) -> str:
    """
    Returns suggested learning food items  for a topic.
    """

    resources = {
        "musale_gain": [
            "high protine food ",
            "daily task completion for food",
            "eat enough meal"
        ],

        "fat loss ": [
            "low carbs meal ",
            "eat boil food ",
            "eat eggs ",
            "eat fruits"
        ]

    }

    topic = topic.lower()

    if topic in resources:
        return "\n".join(
            f"- {item}"
            for item in resources[topic]
        )

    return "No specific resources found."


# ============================================================
# 2. CREATE MODEL
# ============================================================

model = ChatOllama(
    model="qwen3:1.7b",
    temperature=0,
    think=False
)


# ============================================================
# 3. BIND TOOLS
# ============================================================

tools = [
    get_deit_plan,
    calculate_food_score,
    get_deit_resources
]

model_with_tools = model.bind_tools(tools)


# ============================================================
# 4. SYSTEM PROMPT
# ============================================================

system_message = SystemMessage(
    content="""
You are a friendly Diet & Nutrition AI Agent.

Your job is to help clients achieve their health goals
and create personalized nutrition plans.

Rules:

Ask questions when you need more information.

Use tools when they can provide useful information.

Do not invent dietary guidelines when a tool can provide one.

Explain concepts in simple language.

Remember information from the current conversation.

Give practical advice suitable for everyday lifestyle habits."""
)


# ============================================================
# 5. CONVERSATION MEMORY
# ============================================================

conversation = [
    system_message
]


# ============================================================
# 6. TOOL MAP
# ============================================================

tool_map = {
    "get_career_path": get_deit_plan,
    "calculate_skill_score": calculate_food_score,
    "get_learning_resources": get_deit_resources
}


# ============================================================
# 7. CHAT LOOP
# ============================================================

print("======================================")
print("     dietision  AI Agent")
print("======================================")
print("Type 'quit' to exit.\n")


while True:

    user_text = input("You: ")

    if user_text.lower() == "quit":
        print("Agent: Goodbye!")
        break


    # --------------------------------------------------------
    # Add user message
    # --------------------------------------------------------

    conversation.append(
        HumanMessage(content=user_text)
    )


    # --------------------------------------------------------
    # Ask model
    # --------------------------------------------------------

    response = model_with_tools.invoke(
        conversation
    )


    # --------------------------------------------------------
    # Save AI response
    # --------------------------------------------------------

    conversation.append(response)


    # --------------------------------------------------------
    # Check if AI wants to use a tool
    # --------------------------------------------------------

    if response.tool_calls:

        for tool_call in response.tool_calls:

            tool_name = tool_call["name"]

            tool_args = tool_call["args"]

            print(
                f"\n[Agent is using tool: {tool_name}]"
            )

            print(
                f"[Arguments: {tool_args}]"
            )

            # Find tool
            selected_tool = tool_map[tool_name]

            # Execute tool
            tool_result = selected_tool.invoke(
                tool_args
            )

            print(
                f"[Tool Result: {tool_result}]\n"
            )


            # ------------------------------------------------
            # Add tool result to conversation
            # ------------------------------------------------

            from langchain_core.messages import ToolMessage

            conversation.append(
                ToolMessage(
                    content=str(tool_result),
                    tool_call_id=tool_call["id"]
                )
            )


        # ----------------------------------------------------
        # Ask model again using tool result
        # ----------------------------------------------------

        final_response = model_with_tools.invoke(
            conversation
        )

        conversation.append(
            final_response
        )

        print(
            "Agent:",
            final_response.content
        )

    else:

        print(
            "Agent:",
            response.content
        )
