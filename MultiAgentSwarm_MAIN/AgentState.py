from typing import Dict, List, Any, TypedDict, Annotated


class AgentState(TypedDict):
    current_query : str
    messages : Annotated[List[Any], "Chat messages"]
    subtasks : Dict[str, Dict[str, Any]]
    continue_flag : bool
    current_agent : str
    progress_responses : List[str]
    handoff_reason : str
    human_input_required : bool
    human_input_prompt : str