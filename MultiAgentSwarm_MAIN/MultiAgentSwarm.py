from langgraph.graph import StateGraph, END, START
# from langgraph.types import interrupt, Command
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_community.vectorstores import Chroma
from AgentState import AgentState
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain.memory import VectorStoreRetrieverMemory, ConversationBufferMemory,CombinedMemory
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.utilities import OpenWeatherMapAPIWrapper
from AgentConfig import agent_configs
from deep import speak, listen, should_quit
import json
from datetime import datetime
from typing import Dict, List, Any
import os
import ast
import operator
import traceback
import re

api_key = os.getenv("GOOGLE_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")
WEATHER_API_KEY = os.getenv("WEATHER_API")

serper_search = GoogleSerperAPIWrapper(serper_api_key=SERPER_API_KEY)

class MultiAgentSwarm:

    def __init__(self):

        self.model = ChatGoogleGenerativeAI(model="gemini-2.5-flash",google_api_key=api_key)

        self.emb_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001",google_api_key=api_key) # For vector db

        db_path = "MultiAgentSwarm_MAIN/chroma_db"

        self.vectorstore = Chroma(persist_directory=db_path, embedding_function=self.emb_model)

        self.vector_memory = VectorStoreRetrieverMemory(memory_key="Chat_history", retriever= self.vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": 5}),input_key="input") # long-term memory

        self.buffer_memory = ConversationBufferMemory(memory_key="buffer", return_messages=True,input_key="input") # short-term memory

        self.combined_memory = CombinedMemory(memories=[self.vector_memory, self.buffer_memory])

        self.agents = {}

        for agent_name, config in agent_configs.items():
            agent_tools = self.get_agent_tools(agent_name)
            llm = self.model.bind_tools(agent_tools)
            self.agents[agent_name] = {
                "llm": llm,
                "config": config,
                "tools": agent_tools
            }

        self.graph = None # To hold langgraph workflow

        self.build_wf()

    def clean_response_for_speech(self, response: str) -> str:
        # First, remove the entire "Tool Results:" section
        if "Tool Results:" in response:
            # Split at "Tool Results:" and only keep the part before it
            main_content = response.split("Tool Results:")[0].strip()
        else:
            main_content = response
        
        lines = main_content.split('\n')
        clean_lines = []
        
        skip_patterns = [
            r'^calculate:',  
            r'continue_flag:',
            r'handoff to',
            r'human_input_requested:',
            r'continue_flag',
            r'progress:',
            r'created subtask',
            r'task \w+ updated:',
            r'stored in memory:',
            r'retrieved memories',
            r'handing off to',
            r'^get_stock_price:',  
            r'^get_weather:',     
            r'^get_crypto_price:', 
            r'^write_two_line_poem:',
        ]
        
        for line in lines:
            line_lower = line.lower().strip()
            should_skip = False
            
            for pattern in skip_patterns:
                if re.search(pattern, line_lower):
                    should_skip = True
                    break
            
            if not should_skip and line.strip():
                clean_lines.append(line.strip())
        
        return ' '.join(clean_lines)

    def get_agent_tools(self, agent_name: str) -> List:
        """Get tools specific to each agent"""
        
        # common tools for all agents
        @tool
        def update_subtask(task_id: str, status: str, result: str = "") -> str:
            """Tool to update a subtask with new status and result"""
            return f"Task {task_id} updated: {status} - {result}..."
        
        @tool
        def create_subtask(task_id: str, description: str) -> str:
            """Create a new subtask"""
            return f"Created subtask {task_id}: {description}"
        
        @tool
        def request_human_input(prompt: str) -> str:
            """Request input from human user"""
            return f"Human_input_requested: {prompt}"
        
        @tool
        def handoff_to_agent(target_agent: str, reason: str) -> str:
            """Hand off to another agent"""
            return f"Handing off to {target_agent}: {reason}"
        
        @tool
        def store_in_memory(content: str) -> str:
            """Store info in memory"""
            try:
                doc_ids = self.vectorstore.add_texts(
                    texts=[content],
                    metadatas=[{
                        "agent": agent_name,
                        "timestamp": datetime.now().isoformat(),
                        "type": "stored_memory"
                    }]
                )
                
                self.buffer_memory.save_context(
                    {"input": f"To remember: {content[:30]}..."},
                    {"output": f"I've stored this information: {content}"}
                )
                
                return f"Stored in memory: {content[:50]}... (ID: {doc_ids[0] if doc_ids else 'unknown'})"
            except Exception as e:
                return f"Failed to store in memory: {str(e)}"
        
        @tool
        def retrieve_from_memory(query: str) -> str:
            """Retrieve relevant information from previous conversations"""
            try:
                vector_docs = self.vectorstore.similarity_search(
                    query=query,
                    k=5 
                )
                
                buffer_state = self.buffer_memory.load_memory_variables({"input": query})
                buffer_content = buffer_state.get("buffer", "No recent conversation history available.")
                
                if vector_docs:
                    vector_memory_text = "RETRIEVED VECTOR MEMORIES:\n\n"
                    for i, doc in enumerate(vector_docs, 1):
                        metadata = doc.metadata
                        agent = metadata.get("agent", "Unknown agent")
                        timestamp = metadata.get("timestamp", "Unknown time")
                        
                        vector_memory_text += f"{i}. [{agent} on {timestamp}]\n"
                        vector_memory_text += f"   Content: {doc.page_content}\n\n"
                        print(vector_memory_text)

                    combined_result = f"Retrieved memories from both:\n\n{vector_memory_text}\n\nRECENT CONVERSATION HISTORY:\n{buffer_content}"
                    return combined_result
                else:
                    return f"No relevant vector memories found, but here's the recent conversation:\n\n{buffer_content}"
            except Exception as e:
                return f"Failed to retrieve from memory: {str(e)}"
        
        common_tools = [
            update_subtask, create_subtask, request_human_input, 
            handoff_to_agent, store_in_memory, retrieve_from_memory
        ]
        
        # agent-specific tools
        if agent_name == "mathematician":
            @tool
            def calculate(expression: str) -> str:
                """Perform mathematical calculations"""
                try:
                    ops = {
                        ast.Add: operator.add,
                        ast.Sub: operator.sub,
                        ast.Mult: operator.mul,
                        ast.Div: operator.truediv,
                        ast.USub: operator.neg,
                        ast.UAdd: operator.pos,
                    }
                    # https://stackoverflow.com/questions/71353183/expected-type-typeadd-sub-mult-div-pow-bitxor-usub-got-typeop
                    def eval_expr(node):
                        if isinstance(node, ast.Constant):
                            return node.value
                        elif isinstance(node, ast.BinOp):
                            return ops[type(node.op)](eval_expr(node.left), eval_expr(node.right))
                        elif isinstance(node, ast.UnaryOp):
                            return ops[type(node.op)](eval_expr(node.operand))
                        else:
                            raise TypeError(node)
                    
                    result = eval_expr(ast.parse(expression, mode='eval').body)
                    return f"{expression} = {result}"
                except Exception as e:
                    return f"Calculation error: {str(e)}"
            
            common_tools.extend([calculate])
        
        elif agent_name == "weather_specialist":
            @tool
            def get_weather(city: str) -> str:
                """Tool to get real weather info using OpenWeatherMap API"""
                
                weather_api = OpenWeatherMapAPIWrapper(openweathermap_api_key=WEATHER_API_KEY)
                weather_data = weather_api.run(city)
                return f"Real weather data for {city}: {weather_data}"
            
            common_tools.extend([get_weather])
        
        
        elif agent_name == "crypto_specialist":
            @tool
            def get_crypto_price(crypto_symbol: str) -> str:
                """Tool that gets current cryptocurrency price using Serper"""
                query = f"{crypto_symbol} cryptocurrency price current market value"
                result = serper_search.run(query)
                return f"Current market data for {crypto_symbol}: {result}"
                
            
            @tool
            def get_stock_price(stock_symbol: str) -> str:
                """Tool to get current stock price using Serper"""
                query = f"{stock_symbol} stock price current market value today"
                result = serper_search.run(query)
                return f"Current stock data for {stock_symbol}: {result}"
            
            common_tools.extend([get_crypto_price, get_stock_price])
        
        return common_tools

    def build_wf(self):
        workflow = StateGraph(AgentState)
        for agent_name in self.agents.keys():
            workflow.add_node(agent_name, self.agent_create(agent_name))

        workflow.add_node("human_input", self.human_input_node)
            
        workflow.add_edge(START, "poet")

        for agent_name in self.agents.keys():
            workflow.add_conditional_edges(
                agent_name,
                self.should_continue,
                {
                    "human_input": "human_input",
                    "end": END,
                    "poet": "poet",
                    "mathematician": "mathematician",
                    "weather_specialist": "weather_specialist",
                    "crypto_specialist": "crypto_specialist"       
                }
            )
        
        workflow.add_conditional_edges(
            "human_input",
            self.route_after_human_input,
            {agent_name: agent_name for agent_name in self.agents.keys()}
        )

        self.graph = workflow.compile()

    
    def agent_create(self, agent_name: str):

        def agent_node(state: AgentState) -> AgentState:
            
            state["current_agent"] = agent_name
            
            agent_config = self.agents[agent_name]["config"]

            memory_variables = self.combined_memory.load_memory_variables({"input": state['current_query']})
            
            vector_docs = self.vectorstore.similarity_search(state['current_query'], k=5)
            state["vector_memories"] = vector_docs
            vector_memory_context = "Retrieved Vector Memory Chunks\n\n"
            for i, doc in enumerate(vector_docs):
                vector_memory_context += f"{i+1}. {doc.page_content}\n"
            
            buffer_memory_context = "Buffer Memory for Conversation History\n"
            buffer_memory_context += str(memory_variables.get("buffer", "No buffer memory available"))
            
            context = f"""
                CURRENT QUERY: {state['current_query']}

                MEMORY CONTEXT:
                {vector_memory_context}

                {buffer_memory_context}

                SUBTASKS STATUS:
                {json.dumps(state['subtasks'], indent=2) if state['subtasks'] else 'No subtasks created yet'}

                PROGRESS SO FAR:
                {chr(10).join(state['progress_responses']) if state['progress_responses'] else 'No progress yet'}

                AVAILABLE AGENTS:
                - poet: {self.agents['poet']['config']['description']}
                - mathematician: {self.agents['mathematician']['config']['description']}  
                - weather_specialist: {self.agents['weather_specialist']['config']['description']}
                - crypto_specialist: {self.agents['crypto_specialist']['config']['description']}

                # YOUR TASK:
                1. Analyze what parts of the query you can handle
                2. create subtasks for different parts if needed
                3. complete tasks within your expertise using your tools
                4. Hand off remaining tasks to appropriate agents
                5. Update progress responses with your contributions
                6. IMPORTANT: Do NOT set continue_flag=False when handing off to another agent
                7. Handoff to only one at a time, they can handle it.
                8. When queries refer to previous conversation use memory system to answer based on retrieved content.

                # MEMORY SYSTEMS:
                1. Vector Memory (chat_history)  : Semantic search for relevant past conversations
                2. Buffer Memory (buffer)  : Recent conversation turns in dialogues and in order

                # MEMORY AND HUMAN INPUT EDGE CASES:
                1. For context-dependent queries (like "what poem did you give me"):
                - Use the provided memory context to find relevant information
                - If no relevant memory found, use request_human_input tool to ask for clarification

                2. For incomplete queries (like "what's 5*"):
                - IMMEDIATELY use request_human_input tool to get clarification
                - Don't try to guess what the user might say

                3. For new creative requests:
                - Complete the task directly
                - outputs will be automatically saved to both memory systems

                4. Always remember that you are actually talking so give responses accordingly without markdonw
                # MEMORY TOOLS:
                - store_in_memory: Save important information for future reference
                - retrieve_from_memory: Get relevant past information based on a query
                - request_human_input: Ask the user for clarification when needed

                # CRITICAL WORKFLOW RULES:
                1. If you can handle part of the query: complete your part FIRST, then hand off
                2. If you cannot handle any part: hand off immediately to the appropriate agent
                3. NEVER set continue_flag=False when handing off - let the target agent decide when to end
                4. Only set continue_flag=False if you are the FINAL agent and ALL tasks are complete

                HANDOFF FORMAT:
                If handing off, clearly state: "HANDOFF TO [agent_name]: [reason]"
                
                CONTINUE FLAG FORMAT:
                - Only use `continue_flag: false` if you are certain ALL parts of the query are completely addressed
                - Do NOT use continue_flag: false when handing off to another agent
                
                HUMAN INPUT NEEDED FORMAT:
                - 'Human_input_requested: [your question to user]'
                """
            
            system_msg = SystemMessage(content=agent_config["system_prompt"])
            context_msg = HumanMessage(content=context)
            
            # for current execution
            recent_messages = state["messages"][-3:] if len(state["messages"]) > 3 else state["messages"]
            messages = [system_msg, context_msg] + recent_messages
            
            try:
                llm = self.agents[agent_name]["llm"]
                response = llm.invoke(messages)
                
                response_content = ""
                tool_results = []
                
                # CANNOT STOP PARALLEL EXECUTION WITH LANGCHAIN TOOL CALLING AGENTS THUS:
                if hasattr(response, 'tool_calls') and response.tool_calls:
                    # Execute tool calls
                    for tool_call in response.tool_calls:
                        tool_name = tool_call["name"]
                        tool_args = tool_call["args"]
                        
                        # Find and execute the tool
                        agent_tools = self.agents[agent_name]["tools"]
                        for tool in agent_tools:
                            if tool.name == tool_name:
                                try:
                                    tool_result = tool.invoke(tool_args)
                                    tool_results.append(f"{tool_name}: {tool_result}")
                                except Exception as e:
                                    tool_results.append(f"Tool {tool_name} resulted in error: {str(e)}")
                                break
                
                if hasattr(response, 'content'):
                    response_content = response.content
                else:
                    response_content = str(response)
                
                full_response = response_content
                if tool_results:
                    full_response += "\n\nTool Results:\n" + "\n".join(tool_results)
                
                clean_response = self.clean_response_for_speech(full_response)
                
                print(f"{agent_name}: {full_response}")
                
                if clean_response.strip():
                    speak(clean_response, agent_name)
                
                # add messages and progress
                state["messages"].append(AIMessage(content=full_response, name=agent_name))
                state["progress_responses"].append(f"{agent_name}: {full_response}")
                
                # Handle continue, handoffs and HITL
                final_resp = full_response.lower()
                
                # Check for continue flag - only set to False if explicitly stated
                if "continue_flag: false" in final_resp or "continue_flag=false" in final_resp:
                    state["continue_flag"] = False
                
                # Check for human input request
                if "human_input_requested" in final_resp:
                    state["human_input_required"] = True
                    state["human_input_prompt"] = f"{agent_name} requests human input"
                
                # Check for handoff - improved pattern matching
                handoff_patterns = [
                    r"handoff to (\w+):\s*(.+)",
                    r"handing off to (\w+):\s*(.+)",
                    r"handoff_to (\w+):\s*(.+)",
                    r"handoff to (\w+)",
                    r"handoff_to (\w+)"
              ]
                
                handoff_detected = False
                for pattern in handoff_patterns:
                    handoff_match = re.search(pattern, final_resp)
                    if handoff_match:
                        target_agent = handoff_match.group(1).strip()
                        reason = handoff_match.group(2).strip() if len(handoff_match.groups()) > 1 else "Task handoff"
                        
                        if target_agent in self.agents:
                            state["current_agent"] = target_agent
                            state["handoff_reason"] = reason
                            state["continue_flag"] = True
                            handoff_detected = True
                            break
                
                # Debug to stop code exit
                if not handoff_detected and "continue_flag: false" not in final_resp and "continue_flag=false" not in final_resp:
                    if agent_name != "poet" or not any(keyword in final_resp for keyword in ["handoff", "handing"]):
                        state["continue_flag"] = True

            # Debug from Grok to handle error so that it does not affect flow                 
            except Exception as e:
                error_msg = f"Error while using {agent_name} agent: {str(e)}"
                # print(error_msg)
                state["progress_responses"].append(f"{agent_name}: {error_msg}")
                state["continue_flag"] = True
                state["handoff_reason"] = ""

            return state 
        return agent_node
    
    async def human_input_node(self, state: AgentState) -> AgentState:        
        print(f"\n{state.get('human_input_prompt')}")
        print(f"Current Query: {state['current_query']}")
        print(f"Progress so far:")
        for i, progress in enumerate(state['progress_responses'][-3:], 1):
            print(f"  {i}. {progress[:100]}...")
        print("Say 'cancel' to stop this.")

        # Use voice input
        user_input = await listen()
        print(f"\n[USER] Your input: {user_input}")

        if "cancel" in user_input.lower().strip() or should_quit(user_input):
            state["continue_flag"] = False
            state["messages"].append(HumanMessage(content="Please cancel this query."))
            state["progress_responses"].append("Human: Query cancelled.")            
            
        else:
            updated_query = f"{state['current_query']} [CLARIFICATION: {user_input}]"
            state["current_query"] = updated_query
            # Add to messages and progress
            state["messages"].append(HumanMessage(content=f"Clarification: {user_input}"))
            state["progress_responses"].append(f"Human: Clarification - {user_input}")    
                    
        # resetting human input flags
        state["human_input_required"] = False
        state["human_input_prompt"] = ""
        
        return state
    
    def should_continue(self, state: AgentState) -> str:
        # Check if human input is required
        if state.get("human_input_required", False):
            return "human_input"
        
        # Check if workflow should end
        if not state.get("continue_flag", True):
            return "end"
        
        # Check if there's a handoff to another agent
        if state.get("handoff_reason") and state.get("current_agent"):
            target_agent = state.get("current_agent")
            if target_agent in self.agents:
                # Clear handoff reason to prevent infinite loops
                state["handoff_reason"] = ""
                return target_agent
            
        # continue_flag should be True and no handoff, end the workflow
        return "end"

    #Route to appropriate agent after human input
    def route_after_human_input(self, state: AgentState) -> str:
        return state.get("current_agent", "poet")
    
    async def run_query(self, query: str, thread_id: str) -> Dict[str, Any]:  
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "current_query": query,
            "subtasks": {},
            "continue_flag": True,
            "current_agent": "poet",  # Start with poet as defined in workflow
            "progress_responses": [],
            "memory": {},
            "human_input_required": False,
            "human_input_prompt": "",
            "handoff_reason": ""
        }  
        try:
            config = {"configurable": {"thread_id": thread_id}}
            final_state = await self.graph.ainvoke(initial_state, config=config)
                        
            # store the final response in combined memory system
            if final_state.get("progress_responses"):
                try:
                    final_response = final_state["progress_responses"][-1]
                    final_agent = final_response.split(":")[0] if ":" in final_response else "unknown"
                    
                    chat_entry = f"User Query: {query}\nAgent Response ({final_agent}): {final_response}"

                    self.buffer_memory.save_context(
                        {"input": query},
                        {"output": final_response}
                    )
                    
                    self.vectorstore.add_texts(
                        texts=[chat_entry],
                        metadatas=[{
                            "agent": final_agent,
                            "type": "conversation",
                            "timestamp": datetime.now().isoformat(),
                            "query": query
                        }]
                    )
                    
                    print(f"Stored conversation in combined memory system")
                except Exception as e:
                    print(f"Error when storing in memory: {str(e)}")

            return {
                "status": "completed",
                "final_state": final_state,
                "progress_responses": final_state["progress_responses"],
                "subtasks": final_state["subtasks"],
                "vector_memories": final_state.get("vector_memories", []),
            }
            
        except Exception as e:
            error_details = traceback.format_exc()
            # print(error_details)
            return {
                "status": "error",
                "error": str(e),
                "error_details": error_details,
            }