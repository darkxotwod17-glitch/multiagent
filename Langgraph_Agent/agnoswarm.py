import uuid
import asyncio
from typing import List, Dict, Any, Optional, Callable, Union
from pydantic import BaseModel, Field, UUID4
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langchain_core.language_models import BaseLanguageModel
from langchain_core.memory import BaseMemory
from langchain.memory import ConversationBufferMemory
from langchain.agents import AgentExecutor, create_react_agent
from langgraph.graph import StateGraph, END
from langgraph.graph.message import MessagesState
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_core.retrievers import BaseRetriever
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

class ShortTermMemory(BaseMemory):
    memory_key: str = "short_term_history"
    history: List[Dict[str, str]] = Field(default_factory=list)

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return {self.memory_key: self.history[-10:]}

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
        self.history.append({"input": inputs.get("input", ""), "output": outputs.get("output", "")})

    def clear(self) -> None:
        self.history = []

    @property
    def memory_variables(self) -> List[str]:
        return [self.memory_key]


class LongTermMemory(BaseMemory):
    memory_key: str = "long_term_history"
    history: List[Dict[str, str]] = Field(default_factory=list)

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        return {self.memory_key: self.history}

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
        self.history.append({"input": inputs.get("input", ""), "output": outputs.get("output", "")})

    def clear(self) -> None:
        self.history = []

    @property
    def memory_variables(self) -> List[str]:
        return [self.memory_key]

class EntityMemory(BaseMemory):
    memory_key: str = "entity_history"
    entities: Dict[str, List[str]] = Field(default_factory=dict)

    def load_memory_variables(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        entity = inputs.get("entity")
        if entity and entity in self.entities:
            return {self.memory_key: self.entities[entity]}
        return {self.memory_key: []}

    def save_context(self, inputs: Dict[str, Any], outputs: Dict[str, Any]) -> None:
        entity = inputs.get("entity")
        if entity:
            if entity not in self.entities:
                self.entities[entity] = []
            self.entities[entity].append(outputs.get("output", ""))

    def clear(self) -> None:
        self.entities = []

    @property
    def memory_variables(self) -> List[str]:
        return [self.memory_key]

        self.entities = {}

class Knowledge(BaseModel):
    """Manages knowledge sources using a vector store retriever."""
    retriever: BaseRetriever = Field(..., description="Retriever for knowledge sources")
    collection_name: str = Field(default="swarm_knowledge", description="Name of the knowledge collection")

    @classmethod
    def from_texts(cls, texts: List[str], embedder: Any) -> 'Knowledge':
        """Initialize knowledge from text documents."""
        documents = [Document(page_content=text) for text in texts]
        vector_store = FAISS.from_documents(documents, embedder)
        retriever = vector_store.as_retriever(search_kwargs={"k": 3})
        return cls(retriever=retriever)

    def query(self, query: str, results_limit: int = 3, score_threshold: float = 0.35) -> List[Dict[str, Any]]:
        """Query the knowledge base."""
        results = self.retriever.get_relevant_documents(query)
        return [
            {"content": doc.page_content, "metadata": doc.metadata}
            for doc in results[:results_limit]
            if doc.metadata.get("score", 1.0) >= score_threshold
        ]

class Task(BaseModel):
    """Represents a task to be executed by an agent."""
    description: str = Field(..., description="Description of the task")
    agent: Optional['SwarmAgent'] = Field(None, description="Agent assigned to the task")
    context: Optional[List['Task']] = Field(None, description="Tasks providing context")
    async_execution: bool = Field(False, description="Whether task is executed asynchronously")
    output: Optional[Dict[str, Any]] = Field(None, description="Task output")

class SwarmAgent(BaseModel):
    """Represents an agent in the swarm."""
    knowledge: Optional[Knowledge] = Field(None, description="Knowledge base for the agent")
    executor: Optional[AgentExecutor] = Field(default=None, exclude=True)
    role: str = Field(..., description="Role of the agent")
    goal: str = Field(..., description="Goal of the agent")
    backstory: str = Field(..., description="Backstory of the agent")
    llm: BaseLanguageModel = Field(..., description="Language model for the agent")
    tools: List[Callable] = Field(default_factory=list, description="Tools available to the agent")
    allow_delegation: bool = Field(True, description="Whether agent can delegate tasks")
    short_term_memory: ShortTermMemory = Field(default_factory=ShortTermMemory)
    long_term_memory: LongTermMemory = Field(default_factory=LongTermMemory)
    entity_memory: EntityMemory = Field(default_factory=EntityMemory)
    knowledge: Optional[Knowledge] = Field(None, description="Knowledge base for the agent")

    def __init__(self, **data):
        super().__init__(**data)
        self.tools.extend(self._create_knowledge_tools())

    def _create_knowledge_tools(self) -> List[Callable]:
        """Create tools for querying the knowledge base."""
        if not self.knowledge:
            return []
        @tool
        def query_knowledge(query: str) -> str:
            """Query the agent's knowledge base."""
            results = self.knowledge.query(query)
            return "\n".join([result["content"] for result in results])
        return [query_knowledge]

class SwarmState(MessagesState):
    """State for the LangGraph workflow."""
    task_outputs: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    current_task_index: int = Field(default=0)
    delegation_decisions: List[Dict[str, Any]] = Field(default_factory=list)

class Swarm(BaseModel):
    """Manages a swarm of agents and tasks using LangChain and LangGraph."""
    id: UUID4 = Field(default_factory=uuid.uuid4, frozen=True)
    tasks: List[Task] = Field(default_factory=list)
    agents: List[SwarmAgent] = Field(default_factory=list)
    verbose: bool = Field(False, description="Verbosity level for logging")
    short_term_memory: ShortTermMemory = Field(default_factory=ShortTermMemory)
    long_term_memory: LongTermMemory = Field(default_factory=LongTermMemory)
    entity_memory: EntityMemory = Field(default_factory=EntityMemory)
    knowledge: Optional[Knowledge] = Field(None, description="Shared knowledge for the swarm")
    embedder: Any = Field(default_factory=lambda: GoogleGenerativeAIEmbeddings(model="model/embedding-001", google_api_key="Api_key"))

    def __init__(self, **data):
        super().__init__(**data)
        self.default_agent = next((a for a in self.agents if a.role == "Task Router"), self.agents[0])
        self._initialize_knowledge()
        self._initialize_agents()

    def _initialize_knowledge(self):
        """Initialize shared knowledge if knowledge sources are provided."""
        if "knowledge_sources" in self.dict() and self.dict()["knowledge_sources"]:
            texts = self.dict()["knowledge_sources"]
            self.knowledge = Knowledge.from_texts(texts, self.embedder)
            for agent in self.agents:
                agent.knowledge = self.knowledge


    def _initialize_agents(self):
        """Initialize agents with delegation tools and executors."""
        for agent in self.agents:
            agent.tools.extend(self._create_delegation_tools(agent))
            
            # Define the prompt
            prompt = ChatPromptTemplate.from_messages([
                ("system", 
                "You are {agent_role}, an AI agent with a goal: {agent_goal}.\n"
                "Backstory: {agent_backstory}\n"
                "Tools: {tools}\n\n"
                "If the task is better suited for another agent, use the `delegate_to_agent` tool."),
                MessagesPlaceholder(variable_name="chat_history"),
                ("human", "{input}"),
                ("ai", "{agent_scratchpad}")
            ])



            # Fill in agent-specific fields via partial
            prompt = prompt.partial(
                agent_role=agent.role,
                agent_goal=agent.goal,
                agent_backstory=agent.backstory
            )


            agent_executor = create_react_agent(agent.llm, agent.tools, prompt=prompt)
            setattr(agent, 'executor', AgentExecutor(agent=agent_executor, tools=agent.tools, verbose=self.verbose, handle_parsing_errors=True))

    def _create_delegation_tools(self, current_agent: SwarmAgent) -> List[Callable]:
        """Create delegation tools for an agent."""
        delegation_tools = []
        for target_agent in self.agents:
            if target_agent != current_agent and current_agent.allow_delegation:
                @tool
                def delegate_to_agent(task_description: str, target_role: str = target_agent.role) -> str:
                    """Delegates a task to another agent."""
                    return f"Task delegated to {target_role}: {task_description}"
                delegation_tools.append(delegate_to_agent)
        return delegation_tools

    def _get_context(self, task: Task) -> str:
        """Aggregate context from previous task outputs."""
        if not task.context:
            return ""
        context = []
        for context_task in task.context:
            if context_task.output:
                context.append(context_task.output.get("raw", ""))
        return "\n".join(context)

    async def _execute_task(self, state: SwarmState) -> SwarmState:
        """Execute a task and handle delegation, supporting async execution."""
        task_index = state["current_task_index"]
        if task_index >= len(self.tasks):
            return state

        task = self.tasks[task_index]
        agent = task.agent
        if not task.agent:
            task.agent = self.default_agent  # Set during init

        context = self._get_context(task)
        prompt = f"""
Role: {agent.role}
Goal: {agent.goal}
Backstory: {agent.backstory}
Task: {task.description}
Expected Output: {task.expected_output}
Context: {context}
"""
        messages = state["messages"] + [HumanMessage(content=prompt)]
        memory_vars = {
            "short_term_history": agent.short_term_memory.load_memory_variables({})["short_term_history"],
            "long_term_history": agent.long_term_memory.load_memory_variables({})["long_term_history"],
            "entity_history": agent.entity_memory.load_memory_variables({"entity": task.description})["entity_history"]
        }

        if task.async_execution:
            result = await asyncio.get_event_loop().run_in_executor(
                None, lambda: agent.executor.invoke({"input": prompt, "chat_history": memory_vars})
            )
        else:
            result = agent.executor.invoke({"input": prompt, "chat_history": []})

        # Check for delegation
        delegation_occurred = False
        for message in result.get("messages", []):
            if isinstance(message, ToolMessage) and "delegate_to_agent" in message.content:
                delegation_occurred = True
                target_role = message.content.split(":")[0].replace("Task delegated to ", "").strip()
                delegated_task = message.content.split(":", 1)[1].strip()
                target_agent = next((a for a in self.agents if a.role == target_role), None)
                if target_agent:
                    delegated_prompt = f"""
Role: {target_agent.role}
Goal: {target_agent.goal}
Backstory: {target_agent.backstory}
Task: {delegated_task}
Context: {context}
"""
                    delegated_memory_vars = {
                        "short_term_history": target_agent.short_term_memory.load_memory_variables({})["short_term_history"],
                        "long_term_history": target_agent.long_term_memory.load_memory_variables({})["long_term_history"],
                        "entity_history": target_agent.entity_memory.load_memory_variables({"entity": delegated_task})["entity_history"]
                    }
                    if task.async_execution:
                        delegated_result = await asyncio.get_event_loop().run_in_executor(
                            None, lambda: target_agent.executor.invoke({"input": delegated_prompt, "chat_history": delegated_memory_vars})
                        )
                    else:
                        delegated_result = target_agent.executor.invoke({
                            "input": delegated_prompt,
                            "chat_history": delegated_memory_vars
                        })
                    task.output = {"raw": delegated_result["output"]}
                    state["delegation_decisions"].append({
                        "from": agent.role,
                        "to": target_role,
                        "task": delegated_task
                    })
                    target_agent.short_term_memory.save_context({"input": delegated_prompt}, {"output": delegated_result["output"]})
                    target_agent.long_term_memory.save_context({"input": delegated_prompt}, {"output": delegated_result["output"]})
                    target_agent.entity_memory.save_context({"input": {"entity": delegated_task}}, {"output": delegated_result["output"]})
                else:
                    task.output = {"raw": f"Failed to delegate to {target_role}: Agent not found"}
            else:
                task.output = {"raw": result["output"]}

        state["task_outputs"][str(task_index)] = task.output
        agent.short_term_memory.save_context({"input": prompt}, {"output": task.output["raw"]})
        agent.long_term_memory.save_context({"input": prompt}, {"output": task.output["raw"]})
        agent.entity_memory.save_context({"input": {"entity": task.description}}, {"output": task.output["raw"]})
        self.short_term_memory.save_context({"input": prompt}, {"output": task.output["raw"]})
        self.long_term_memory.save_context({"input": prompt}, {"output": task.output["raw"]})
        self.entity_memory.save_context({"input": {"entity": task.description}}, {"output": task.output["raw"]})

        if not delegation_occurred:
            state["messages"] = messages + [AIMessage(content=task.output["raw"])]

        state["current_task_index"] = task_index + 1
        return state

    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow for sequential task execution."""
        workflow = StateGraph(SwarmState)
        workflow.add_node("execute_task", self._execute_task)
        workflow.add_conditional_edges(
            "execute_task",
            lambda state: END if state["current_task_index"] >= len(self.tasks) else "execute_task"
        )
        workflow.set_entry_point("execute_task")
        return workflow.compile()

    async def kickoff_async(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute the swarm workflow asynchronously."""
        if inputs:
            self._interpolate_inputs(inputs)
        workflow = self._build_workflow()
        initial_state = SwarmState(messages=[], task_outputs={}, current_task_index=0, delegation_decisions=[])
        result = await workflow.ainvoke(initial_state)
        return {
            "final_output": self.tasks[-1].output if self.tasks and self.tasks[-1].output else {},
            "task_outputs": result["task_outputs"],
            "delegation_decisions": result["delegation_decisions"]
        }

    def kickoff(self, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute the swarm workflow synchronously."""
        return asyncio.run(self.kickoff_async(inputs))

    def _interpolate_inputs(self, inputs: Dict[str, Any]) -> None:
        """Interpolate input placeholders in tasks and agents."""
        for task in self.tasks:
            task.description = task.description.format(**inputs)
            task.expected_output = task.expected_output.format(**inputs)
        for agent in self.agents:
            agent.role = agent.role.format(**inputs)
            agent.goal = agent.goal.format(**inputs)
            agent.backstory = agent.backstory.format(**inputs)

    def reset_memories(self) -> None:
        """Reset all memory systems."""
        for agent in self.agents:
            agent.short_term_memory.clear()
            agent.long_term_memory.clear()
            agent.entity_memory.clear()
        self.short_term_memory.clear()
        self.long_term_memory.clear()
        self.entity_memory.clear()

    def query_knowledge(self, query: str, results_limit: int = 3, score_threshold: float = 0.35) -> List[Dict[str, Any]]:
        """Query the swarm's knowledge base."""
        if not self.knowledge:
            return []
        return self.knowledge.query(query, results_limit, score_threshold)