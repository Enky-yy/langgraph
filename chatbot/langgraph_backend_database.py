import sqlite3
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

load_dotenv()

llm = ChatOpenAI(model="gpt-6-luna")


class ChatState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def chat_node(state: ChatState):
    messages = state["messages"]
    response = llm.invoke(messages)
    return {"messages": [response]}


database = "chat_storage.db"

conn = sqlite3.connect(database="chatbot.db", check_same_thread=False)


# Checkpointer
# checkpointer = InMemorySaver()
checkpointer = SqliteSaver(conn=conn)

graph = StateGraph(ChatState)
graph.add_node("chat_node", chat_node)
graph.add_edge(START, "chat_node")
graph.add_edge("chat_node", END)

chatbot = graph.compile(checkpointer=checkpointer)

# response = chatbot.invoke(
#     {"messages": [HumanMessage(content="what is my name")]},
#     config={"configurable": {"thread_id": "1"}},
# )

# print(response)

# stream = chatbot.stream(
#     {"messages": [HumanMessage(content="what is recipe to make pasta")]},
#     config={"configurable": {"thread_id": "1"}},
#     stream_mode="messages",
# )

# print(type(stream))

# for message_chunk, metadata in stream:
#     if message_chunk.content:
#         print(message_chunk.content, end=" ",flush=True)


def retrieve_all_threads():
    all_threads = set()
    for checkpoint in checkpointer.list(None):
        all_threads.add(checkpoint.config["configurable"]["thread_id"])

    return list(all_threads)
