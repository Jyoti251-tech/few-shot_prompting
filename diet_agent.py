from langchain_ollama import ChatOllama
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage
)
model = ChatOllama(
    model="qwen3:1.7b",
    temperature=0,
    think=False
)
messages = [
    SystemMessage(
        content="""You are an expert nutrition assistant. 
         
        your job is to give healthy deit plan for food to the user ...
        Categorize foods into one of three categories:
1. healthy
2. moderate
3. avoid

 reasone:
 <short explaination>

 suggestion:
 <short suggestion>

Provide only the category and a single brief explainition """
    ),
    HumanMessage(content="Apple"),

    AIMessage(
        content="1 healthy..... Rich in essential vitamins, minerals."
    ),
    HumanMessage(content="Burger"),

    AIMessage(
        content="2 moderate .....Refined carbohydrate that offers quick energy but limited fiber."
    ),
    HumanMessage(content="Chips"),

    AIMessage(
        content="3 avoid ....High in fats, sodium, and empty calories."
    ),

    HumanMessage(content="chhole bhature"),
]
response = model.invoke(messages)
print(response.content)