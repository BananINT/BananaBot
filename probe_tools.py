import asyncio
import lmstudio as lms
import os

async def get_weather(city: str) -> str:
    """Get the current weather for a city."""
    return f"The weather in {city} is sunny and 75F."

async def test_tools():
    host = os.getenv("LMS_HOST", "http://localhost:1234")
    try:
        async with lms.AsyncClient(api_host=host) as client:
            models = await client.llm.list_loaded()
            if not models:
                print("No models loaded.")
                return
            
            model = await client.llm.model(models[0].identifier)
            print(f"Using model: {models[0].identifier}")
            
            chat = lms.Chat("You are a helpful assistant. Use tools if necessary.")
            chat.add_user_message("What is the weather in Tokyo?")
            
            def on_msg(msg):
                print(f"Message: {msg}")
                
            def on_call(call):
                print(f"Tool call: {call}")
            
            await model.act(
                chat,
                tools=[get_weather],
                on_message=on_msg,
                on_call_tool=on_call
            )
            
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(test_tools())
