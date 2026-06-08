import asyncio
import lmstudio as lms
import os
from dotenv import load_dotenv

load_dotenv()

async def probe():
    host = os.getenv("LMS_HOST", "http://localhost:1234")
    try:
        async with lms.AsyncClient(api_host=host) as client:
            models = await client.llm.list_loaded()
            if not models:
                print("No models loaded in LM Studio. Please load one.")
                return
            
            model = await client.llm.model(models[0].identifier)
            print(f"Probing model: {models[0].identifier}")
            print(f"Type: {type(model)}")
            print("Attributes/Methods:")
            for attr in dir(model):
                if not attr.startswith("_"):
                    print(f"  - {attr}")
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    asyncio.run(probe())
