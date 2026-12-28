import re
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import InjectedState, ToolNode
from langgraph.types import Command
from typing_extensions import Annotated

WHITESPACE_RE = re.compile(r"\s+")
METADATA_KEY_HANDOFF_DESTINATION = "__handoff_destination"

def _normalize_agent_name(agent_name: str) -> str:
    """Normalize an agent name to be used inside the tool name."""
    return WHITESPACE_RE.sub("_", agent_name.strip()).lower()

def create_custom_handoff_tool(
    *, agent_name: str, name: str | None = None, description: str | None = None
) -> BaseTool:
    """Create a custom handoff tool that updates our simplified state.

    Args:
        agent_name: The name of the agent to handoff control to.
        name: Optional name of the tool to use for the handoff.
        description: Optional description for the handoff tool.
    """
    if name is None:
        name = f"transfer_to_{_normalize_agent_name(agent_name)}"

    if description is None:
        description = f"Transfer to {agent_name} with state update"

    @tool(name, description=description)
    def handoff_to_agent(
        message_for_next: str,
        should_continue: bool = True,
        state: Annotated[dict, InjectedState] = None,
        tool_call_id: Annotated[str, InjectedToolCallId] = None,
    ):
        """Transfer control to another agent with state updates."""
        
        # Create tool message
        tool_message = ToolMessage(
            content=f"Transferring to {agent_name}. Message: {message_for_next}",
            name=name,
            tool_call_id=tool_call_id,
        )
        
        # Update state with our custom fields
        updated_state = {
            "messages": state["messages"] + [tool_message],
            "active_agent": agent_name,
            "message_for_next_agent": message_for_next,
            "should_continue": should_continue,
            "user_query": state.get("user_query", "")  # Preserve original query
        }
        
        return Command(
            goto=agent_name,
            graph=Command.PARENT,
            update=updated_state,
        )

    handoff_to_agent.metadata = {METADATA_KEY_HANDOFF_DESTINATION: agent_name}
    return handoff_to_agent

def create_state_update_tool(field_name: str):
    """Create a tool that updates a specific state field."""
    
    @tool(f"set_{field_name}", description=f"Update the {field_name} field in state")
    def update_state_field(
        value,
        state: Annotated[dict, InjectedState] = None,
        tool_call_id: Annotated[str, InjectedToolCallId] = None,
    ):
        """Update a state field."""
        
        tool_message = ToolMessage(
            content=f"Updated {field_name} to: {value}",
            name=f"set_{field_name}",
            tool_call_id=tool_call_id,
        )
        
        # Update state
        updated_state = {
            "messages": state["messages"] + [tool_message],
            field_name: value
        }
        
        return Command(
            update=updated_state,
        )
    
    return update_state_field