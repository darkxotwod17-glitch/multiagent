# Implementation
1. My first approach was to use create_react_agent, create_swarm and create_handoff tool, link all tools and run the graph but i faced multiple issues like deadlocks, parallel tool calling, and the langgraph codes kept breaking. After spending 3 entire days to try and fix that by asking on reddit, github issues, slack I decided to do it myself. Define the swarm states, tool calling agent, my own handoff logic and everything with langchain langgraph but just not using the wrappers available in it.

2. First defined an agent and called it with the current create_agent_node code without any functions a single main code.

3. After that worked defined the AgentState and MultiAgentSwarm with whatever I thought would be needed and eliminated when i didnt have a need for those variables.

4. Tools to modify the state

5. Created multiple agents and test in a graph

6. Strengthen prompt and make it fit the output parsers (create_handoff_tool use node=="__interrupt__") so making llm generate something similar instead and parsing that

7. Doing the same for HITL - Couldve gone for interrupts and commands like in the previous week's task but I was already in so defined parsing logic same way for HITL

8. Implement vector and buffer memory in a sample script, test it together(Used agno last time so had to get familiar with using memory in langchain) then implement with a similar logic in app.py

9. Use deepgram to connect voice input output. Giving diff voices based on parsing

10. Connect websearch for agent - Crypto the Realist.

11. Connect weather api for agent - Cast the Optimist for weather reports.


# Personas
1. Poet with Creative Persona - Writes 2 line poems about any topic to show creativity.
   
2. Matt the Math Expert - Can solve math problems with tools and is a Teaching Expert - Persona

3. Crypto the Realist - An agent with Realist persona who uses SERPER to look for results about shares stocks and crypto and gives realistic and practical advice on investing

4. Cast the Optimisit - A weather forecast agent with openweatherapi connected to it. Uses the api to get real time data and always provides an optimistic response despite rain or sunny.

# Architecture :
1. AgentState : The datastructure that maintains context and state across agents. This is what is used in StateGraph.

2. MultiAgentSwarm : Built this class to get manual control over data flow using inspiration from other langgraph_swarm and autogen, agno. Agno's team shows a similar structure allowing users for 
 multiple options like memory, models, tools, etc. Using the vector memory like its being used in retrievalqachain in the prompt with chat_history. One issue here is the model requires the memory_key to be named chat_history so even though I'm using combined memory right now Vector DB is the one thats being used properly as per requirements. Allowed to use custom agents. ESPECIALLY FOR TOOL CALLS (TO MAKE IT SEQUENTIAL).

4. agent_create to create agents are bind tools to the agents with a common prompt and agent-specific prompt from AgentConfig

5. Prompts contain versy specific instructions for HITL, Handoffs and Continue_flag

6. Parsing for the above condition to check agent responses with appropriate graph conditional edge handling

7. Graph with all the edges to satisfy above link with routing

8. Deepgram Text to Speech and Speech to Text with parsing for response and agent specific voices






# Source
https://github.com/langchain-ai/langgraph-swarm-py/issues


https://dev.to/sreeni5018/building-multi-agent-systems-with-langgraph-swarm-a-new-approach-to-agent-collaboration-15kj

https://python.langchain.com/docs/how_to/tool_calling_parallel/

https://github.com/deepgram-devs/prerecorded-audio-notebook

