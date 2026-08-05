from langchain_ollama import ChatOllama
model = ChatOllama(
     model= "qwen3:1.7b",
     temperature=0,
     think= False
)
response = model.invoke(" give me some tips for diet plan ")
print(response.content) 