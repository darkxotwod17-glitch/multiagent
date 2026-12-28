# CODE IN GITHUB ISSUES MODIFICATIONS WITH THE NEW STATE AND SUBTASK SYSTEM
from typing import Dict, List, TypedDict, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langgraph.prebuilt import create_react_agent
from langgraph_swarm import create_swarm, create_handoff_tool
from langgraph.checkpoint.memory import InMemorySaver
from langchain_google_genai import ChatGoogleGenerativeAI
import uuid
import os
from dotenv import load_dotenv
from langchain_core.messages import SystemMessage, HumanMessage
import uuid
from typing import Dict
load_dotenv()

# Set up Gemini API key
GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY") 
# Define the shared state schema
class SwarmState(TypedDict):
    messages: List[BaseMessage]
    active_agent: str
    subtasks: Dict[str, Dict[str, str]]  # task_id: {"description": str, "status": str}
    continue_flag: bool

# Custom tool to generate subtasks from a query
def generate_subtasks(query: str) -> Dict[str, Dict[str, str]]:
    """Generate subtasks from a user query."""
    # Simulated subtask generation using Gemini (in practice, use Gemini to parse query)
    if "flight" in query.lower() and "hotel" in query.lower():
        return {
            str(uuid.uuid4()): {"description": "Book flight to destination", "status": "pending"},
            str(uuid.uuid4()): {"description": "Book hotel for stay", "status": "pending"}
        }
    return {}

# Simulated tools for specialized agents
def book_flight(destination: str) -> str:
    """Book a flight to the specified destination."""
    return f"Flight booked to {destination}"

def book_hotel(duration: str) -> str:
    """Book a hotel for the specified duration."""
    return f"Hotel booked for {duration}"

# Define agents
model = ChatGoogleGenerativeAI(model="gemini-1.5-pro", api_key=GEMINI_API_KEY)

# Default Agent: Analyzes query, generates subtasks, and delegates
default_agent = create_react_agent(
    model=model,
    tools=[generate_subtasks, create_handoff_tool(agent_name="FlightAgent"), create_handoff_tool(agent_name="HotelAgent")],
    prompt="You are the default agent. Analyze the query, generate subtasks using the generate_subtasks tool, and log them in the state with 'pending' status. Process subtasks sequentially, completing those you can or handing off to specialized agents. If human input is needed, add a message requesting it. After each subtask, check if all are completed; if so, set continue_flag to False and generate a final response.",
    name="DefaultAgent"
)

# Flight Agent: Handles flight-related subtasks
flight_agent = create_react_agent(
    model=model,
    tools=[book_flight, create_handoff_tool(agent_name="DefaultAgent"), create_handoff_tool(agent_name="HotelAgent")],
    prompt="You are a flight booking expert. Handle flight-related subtasks by marking them 'in progress', completing them, and updating to 'completed'. If human input is needed, request it. After each subtask, check if all are completed; if so, set continue_flag to False or hand off to DefaultAgent.",
    name="FlightAgent"
)

# Hotel Agent: Handles hotel-related subtasks
hotel_agent = create_react_agent(
    model=model,
    tools=[book_hotel, create_handoff_tool(agent_name="DefaultAgent"), create_handoff_tool(agent_name="FlightAgent")],
    prompt="You are a hotel booking expert. Handle hotel-related subtasks by marking them 'in progress', completing them, and updating to 'completed'. If human input is needed, request it. After each subtask, check if all are completed; if so, set continue_flag to False or hand off to DefaultAgent.",
    name="HotelAgent"
)

# Create the swarm workflow
workflow = create_swarm(
    agents=[default_agent, flight_agent, hotel_agent],
    default_active_agent="DefaultAgent",
    state_schema=SwarmState
)

# Compile with memory for state persistence
checkpointer = InMemorySaver()
app = workflow.compile(checkpointer=checkpointer)

# Example usage
def run_swarm(query: str, thread_id: str = "1"):
    config = {"configurable": {"thread_id": thread_id}}
    initial_state = {
        "messages": [HumanMessage(content=query)],
        "active_agent": "DefaultAgent",
        "subtasks": {},
        "continue_flag": True
    }
    result = app.invoke(initial_state, config)
    return result["messages"][-1].content

# Example query
if __name__ == "__main__":
    query = "Book a flight to New York and a hotel for 3 nights"
    response = run_swarm(query)
    print(response)