from agent import get_agent
from langchain_core.messages import SystemMessage, HumanMessage

agent = get_agent("gemini-3.5-flash-lite")


config = {
    "configurable": {
        "thread_id":"test_thread_id"
    }
}

for message_chunk, metadata in agent.stream(
    {"messages": [HumanMessage(content="Genereat a Blog about Machine Learning")]},
    config = config,
    stream_mode = 'messages'):

    if message_chunk.content:
        print(message_chunk.content, end=" ", flush=True)