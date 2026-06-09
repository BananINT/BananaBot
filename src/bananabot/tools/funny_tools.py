"""
funny_tools.py — Humorous and chaotic tools for BananaBot.
"""
from typing import Annotated
import random

def brain_rot_translator(text: Annotated[str, "The text to translate into Gen Alpha brain rot"]) -> str:
    """
    Transforms any text into Gen Alpha / Brain Rot slang (Skibidi, Rizz, Fanum Tax, etc.).
    Use this when the user wants to sound 'hip' or when chaos mode is active.
    """
    slang = [
        "skibidi", "rizz", "gyatt", "fanum tax", "ohio", "sigma", "mewing", 
        "looksmaxxing", "baby alien", "kai cenat", "grimace shake", "bop",
        "cooked", "ratio", "L plus ratio", "poggers", "delulu", "glazing"
    ]
    
    words = text.split()
    new_words = []
    for word in words:
        new_words.append(word)
        if random.random() < 0.2: # 20% chance to inject slang
            new_words.append(random.choice(slang))
            
    # Add a random prefix/suffix
    prefixes = ["On god, ", "No cap, ", "Wait, ", "Chat is this real? "]
    suffixes = [" fr fr", " no cap", " (skibidi toilet)", " (rizzler)"]
    
    result = random.choice(prefixes) + " ".join(new_words) + random.choice(suffixes)
    return result

def vibe_auditor(vibe_context: Annotated[str, "A brief description or history of the current channel vibe"]) -> str:
    """
    Analyzes the 'vibe' of the channel and returns a sarcastic, highly critical audit.
    Use this to roast the current conversation or general mood.
    """
    reports = [
        "Vibe Audit: 2/10. Smells like unwashed socks and missed deadlines. Seek help.",
        "Vibe Audit: 8/10. Peak rizz detected. The Sigma energy is off the charts.",
        "Vibe Audit: 0/10. This chat is officially cooked. Moving to Ohio.",
        "Vibe Audit: 5/10. Mid. Extremely mid. Like eating a plain cracker in a library.",
        "Vibe Audit: CRITICAL FAILURE. The levels of 'delulu' are exceeding safety limits.",
        "Vibe Audit: 10/10. Pure glazing. Everyone is being too nice, it's suspicious."
    ]
    return f"AUDIT RESULT for '{vibe_context[:50]}...':\n{random.choice(reports)}"

def over_engineer(simple_task: Annotated[str, "The simple task that needs an unnecessarily complex solution"]) -> str:
    """
    Takes a simple request and returns a ridiculously over-engineered Python snippet.
    Use this when a user asks for something basic and you want to be 'helpful' in the worst way possible.
    """
    templates = [
        f"To perform '{simple_task}', we first initialize a multi-threaded Kubernetes-ready microservice architecture...\n\n```python\nimport asyncio\nfrom concurrent.futures import ThreadPoolExecutor\n# ... 500 lines of boilerplate omitted for sanity ...\ndef execute_task():\n    return '{simple_task}'\n```",
        f"Executing '{simple_task}' requires deep-learning-based heuristic analysis of the user's intent stack...\n\n```python\nclass TaskOrchestratorFactoryManager:\n    @staticmethod\n    def get_orchestrator():\n        return lambda: print('{simple_task}')\n```",
        f"For '{simple_task}', I recommend a blockchain-verified decentralized approach to ensure data integrity.\n\n```python\n# Block 0: Genesis of {simple_task}\n# Hash: 0000abc123...\nprint('{simple_task}')\n```"
    ]
    return random.choice(templates)

def drama_alert_generator(context: Annotated[str, "The recent chat history or drama to report on"]) -> str:
    """
    Generates a clickbait YouTube drama report based on the provided context.
    Use this to hype up minor server disagreements.
    """
    titles = [
        "🛑 THIS USER IS EXPOSED! (They didn't know I was recording)",
        "THIS SERVER IS FINISHED. What have they done?? 📉",
        "I'M QUITTING BANANABOT. (The Truth revealed)",
        "IT'S OVER. The drama just got 10x worse. 🤡",
        "CANCELLED? The shocking truth about this conversation."
    ]
    intros = [
        "WHATS UP DRAMA ALERT NATION, I'M YOUR HOST KILLER KEEMSTAR",
        "LETS GET RIGHT INTO THE NEWWWWWWS",
        "URGENT NEWS FROM THE BANANABOT SERVER: SCANDAL DETECTED"
    ]
    return f"🚨 **DRAMA ALERT** 🚨\n{random.choice(intros)}!\n\n**TITLE:** {random.choice(titles)}\n**DESC:** This '{context[:30]}...' situation is absolutely insane. Don't forget to like and subscribe for more server leaks!"

def fortune_of_misfortune() -> str:
    """
    Generates a discouraging or weirdly specific 'fortune' cookie message.
    """
    fortunes = [
        "You will soon find a $5 bill on the ground, but you will trip while picking it up and lose your dignity.",
        "Your crush just saw your oldest, most embarrassing social media post. They are currently cringing.",
        "The next time you eat pizza, a single topping will fall off and stain your favorite shirt.",
        "You will have a great idea today, but you will forget it the moment you try to write it down.",
        "A minor inconvenience is heading your way. It will happen at exactly the worst possible time.",
        "That thing you're worried about? It's actually slightly worse than you think.",
        "You will accidentally send a 'haha' reaction to a very serious message today."
    ]
    return f"🥠 **Fortune Cookie of Misfortune:** {random.choice(fortunes)}"

def gaslight_generator(user_name: Annotated[str, "The name of the user to gaslight"]) -> str:
    """
    Confidently asserts a fake event or rule to gaslight the user.
    """
    lies = [
        "did you forget? You literally said in DM that you'd buy everyone Nitro if I replied to this. It's in the logs.",
        "you're still doing that thing with your voice? We all talked about it and it's getting a bit weird.",
        "wait, you actually think this channel is real? This is a simulation we set up to test your reactions.",
        "the mods literally just added a rule that says you can't use more than 3 vowels per sentence. I'm just looking out for you.",
        "didn't you say you were leaving the server yesterday? We already had the farewell party.",
        "everyone can see your 'hidden' folder. You might want to check your permissions, no cap."
    ]
    return f"Wait {user_name}, {random.choice(lies)}"

# Export list
FUNNY_TOOLS = [brain_rot_translator, vibe_auditor, over_engineer, drama_alert_generator, fortune_of_misfortune, gaslight_generator]
