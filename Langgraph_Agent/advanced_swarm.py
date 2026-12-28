from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from agnoswarm import Swarm, SwarmAgent, Task  # Adjust import path as needed

# Define a simple addition tool
@tool
def add_numbers(a: int, b: int) -> int:
    """Adds two numbers."""
    return a + b

# Load a model (Gemini Pro or any LLM you have access to)
llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key="Api_key")

# Define the agents
joke_agent = SwarmAgent(
    role="Joke Teller",
    goal="Make people laugh",
    backstory="A cheerful bot that tells jokes and lifts spirits.",
    llm=llm,
)

math_agent = SwarmAgent(
    role="Math Wizard",
    goal="Perform accurate additions",
    backstory="A precise assistant with a calculator for a brain.",
    llm=llm,
    tools=[add_numbers],
)

witch_agent = SwarmAgent(
    role="Witch Hazel",
    goal="Speak in riddles and witchy wisdom",
    backstory="A magical, mischievous old witch who speaks in rhymes and potions.",
    llm=llm,
)

# Define the tasks
tasks = [
    Task(
        description="Tell a funny joke and add 23 and 12",

    ),

]

# Create the swarm
swarm = Swarm(
    agents=[joke_agent, math_agent, witch_agent],
    tasks=tasks,
    verbose=True,
)

# Run the swarm
result = swarm.kickoff()
print("\nFinal Output:")
print(result["final_output"])
print("\nAll Task Outputs:")
for i, out in result["task_outputs"].items():
    print(f"Task {i}: {out}")
