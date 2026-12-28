# Multi-agent system architectures and coordination patterns
A system in which there are multiple AI agents communicate and perform tasks like in a Group Chat.

## Architectural Types
1. **Centralized Networks** : A central unit contains the global knowledge base and connects the agent and oversees their working. Easy for the agents to communicate but when central unit fails the entire system fails.
2. **Decentralized Networks** : Agents share information with neighbouring agents and failure of one agent does cause the entire system to crash.
3. **Hierarchical structure** : Agents with varying level of authority make decisions and complete the task.
4. **Holonic structure** : Agents are organized into holons which are self-organizing and can dynamically merge or seperate based on coordination needs. Entity with interconnected sub-agents.
5. **Coalition Structure** : Agents temporarily group together to boost performance to achieve a common goal.

# Agent roles, specialization, and task delegation
- **Agent Roles** help define the purpose of the agent so that it knows what its supposed to do and the system knows when to call that agent.
- **Specialization** is when we make the agent focus on a specific domain and boosting its knowledge in that domain so that it can be specialized in that domain.
- **Task Delegation** is how a agentic system assigns tasks to each agent and monitors the flow and generation of responses.

# Communication protocols and message passing between agents
1. **Agent2Agent Protocol** : A2A is how agents communicate with each other and interact. It is a standardized way agents use to send, recieve and interpret messages to complete sub-tasks to attain the goal.
   - Discovers each other's skills and capabilities with Agent Cards
   - Determine interaction type
   - Oversee execution of drafted plan
2. **Model Context Protocol** : MCP is a technique by which AI models connect and interact with tools, APIs, knowledge bases and other external resources.
   - Host with MCP client
   - MCP server
   - Config
   - Data Sources and Tools

AGENT TO AGENT - A2A
AGENT TO TOOL - MCP

# Collaborative problem-solving and distributed decision-making
**Collaborative problem-solving** is when multiple agents group together with all the knowledge, plans and actions to solve a problem that is divided into subtasks and solved parralelly using multiple agents to attain the goal response.  

**Distributed Decision Making Strategies:**  
1. Voting system where agents vote and make decisions.
2. Game Theory
3. Consensus Building
4. Market based coordination by bidding
