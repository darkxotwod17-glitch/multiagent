# LangChain Handoff Pattern Implementation

This guide explains how to implement AutoGen's handoff pattern using LangChain instead of AutoGen, providing you with the flexibility to use handoffs while staying within your allowed frameworks.

## Overview

The handoff pattern is a multi-agent design pattern where agents can delegate tasks to other specialized agents using special tool calls. This creates a more natural and efficient way to handle complex, multi-domain requests.

## Key Concepts

### 1. Message Protocol
- **UserTask**: Contains user input and conversation context
- **AgentResponse**: Response from an agent, potentially with handoff instructions
- **ConversationContext**: Enhanced context tracking across handoffs

### 2. Agent Types
- **Triage Agent**: Routes requests to appropriate specialists
- **Specialized Agents**: Handle specific domains (grocery, meal, gym, etc.)
- **Handoff Tools**: Special tools that transfer control between agents

### 3. Agent Registry
- Manages all agents in the system
- Routes messages between agents
- Maintains conversation context across handoffs

## Implementation Files

### 1. `langchain_handoff.py`
Basic implementation of the handoff pattern with:
- Simple message protocol
- Basic agent classes
- Handoff tool system
- Registry for agent management

### 2. `advanced_handoff.py`
Enhanced implementation with:
- Sophisticated conversation context
- Advanced tool integration
- Better error handling
- Intent analysis and entity extraction
- Integration with your existing database and APIs

### 3. `handoff_integration.py`
Shows how to integrate the handoff system with your existing code

## Key Differences from Your Current LangGraph System

| Aspect | Current LangGraph | LangChain Handoff |
|--------|------------------|-------------------|
| **Agent Communication** | Sequential workflow | Dynamic handoffs |
| **Task Routing** | Pre-planned by HeadAgent | Dynamic based on conversation |
| **Context Preservation** | State passed through nodes | Rich conversation context |
| **Agent Specialization** | All agents run for each task | Only relevant agents activated |
| **Flexibility** | Fixed workflow | Adaptive routing |

## Advantages of Handoff Pattern

1. **Natural Conversation Flow**: Agents can transfer control when they encounter requests outside their expertise
2. **Efficient Resource Usage**: Only relevant agents are activated
3. **Better Context Preservation**: Conversation context is maintained across handoffs
4. **Scalability**: Easy to add new specialized agents
5. **Error Recovery**: Agents can transfer back to triage if they can't handle a request

## Usage Examples

### Basic Usage
```python
from advanced_handoff import AdvancedHandoffSystem

# Initialize the system
system = AdvancedHandoffSystem()

# Process user input
response = await system.chat("I just bought some groceries")
print(response)
```

### Interactive Chat
```python
# Start interactive session
await system.interactive_chat()
```

### Integration with Existing Code
```python
from handoff_integration import HybridSystem

hybrid = HybridSystem()
response = await hybrid.process_with_langchain_handoff("What's for dinner?")
```

## Agent Specializations

### Triage Agent
- **Role**: Primary router and conversation starter
- **Capabilities**: Intent analysis, agent selection
- **Handoffs**: To all specialist agents

### Grocery Agent
- **Role**: Inventory management and shopping
- **Tools**: `add_grocery_item`, `get_grocery_inventory`, `search_web`
- **Handoffs**: To meal (for recipes), advice (for nutrition)

### Meal Agent
- **Role**: Recipe suggestions and meal planning
- **Tools**: `add_meal_plan`, `get_grocery_inventory`
- **Handoffs**: To grocery (for ingredients), gym (for nutrition coordination)

### Gym Agent
- **Role**: Fitness and workout guidance
- **Tools**: `log_workout`
- **Handoffs**: To meal (for nutrition), advice (for health guidance)

### Advice Agent
- **Role**: Health tips and lifestyle advice
- **Tools**: `search_web`
- **Handoffs**: To meal (for nutrition), gym (for fitness)

### Weather Agent
- **Role**: Weather information and forecasts
- **Tools**: `search_web`
- **Handoffs**: To gym (for outdoor activities), advice (for weather-related health)

## Conversation Flow Examples

### Example 1: Grocery to Meal Handoff
```
User: "I just bought milk, eggs, and flour"
Triage: Analyzes intent → Handoff to Grocery Agent
Grocery: Adds items to inventory → Handoff to Meal Agent
Meal: "Great! With milk, eggs, and flour, I can suggest pancakes..."
```

### Example 2: Complex Multi-Agent Flow
```
User: "I want to get fit and eat healthier"
Triage: Broad request → Handoff to Advice Agent
Advice: General wellness advice → Handoff to Gym Agent
Gym: Workout suggestions → Handoff to Meal Agent
Meal: Nutrition advice and meal planning
```

## Configuration and Customization

### Adding New Agents
```python
class CustomAgent(AdvancedHandoffAgent):
    def __init__(self):
        super().__init__(
            name="custom",
            role_description="Custom specialist",
            system_prompt="Your custom system prompt...",
            tools=[custom_tool1, custom_tool2],
            handoff_targets={
                "triage": "For general routing",
                "other_agent": "For specific handoffs"
            }
        )

# Register the agent
system.registry.register_agent(CustomAgent())
```

### Custom Tools
```python
@tool
def custom_tool(parameter: str) -> str:
    """Custom tool description"""
    # Your tool implementation
    return "Tool result"
```

## Best Practices

1. **Clear Agent Boundaries**: Each agent should have a well-defined specialty
2. **Appropriate Handoffs**: Only handoff when the current agent can't handle the request
3. **Context Preservation**: Maintain conversation context across handoffs
4. **Error Handling**: Implement fallbacks for failed handoffs
5. **Tool Integration**: Use tools to perform actual actions, not just provide information

## Migration from LangGraph

To migrate from your current LangGraph system:

1. **Identify Agent Roles**: Map your current agents to the handoff pattern
2. **Define Handoff Rules**: Determine when each agent should transfer control
3. **Preserve Tools**: Integrate your existing tools with the new agents
4. **Test Gradually**: Start with simple handoffs and gradually add complexity

## Running the System

### Prerequisites
```bash
pip install langchain langchain-openai chromadb sqlite3
```

### Basic Execution
```python
python advanced_handoff.py
```

### Integration Testing
```python
python handoff_integration.py
```

## Troubleshooting

### Common Issues
1. **Infinite Handoff Loops**: Implement maximum handoff limits
2. **Context Loss**: Ensure conversation context is properly passed
3. **Tool Execution Errors**: Add proper error handling in tools
4. **Agent Not Found**: Verify agent registration in the registry

### Debug Mode
Enable debug logging to trace handoff flows:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Future Enhancements

1. **Machine Learning Intent Classification**: Replace rule-based intent analysis
2. **Advanced Context Management**: Implement more sophisticated context tracking
3. **Performance Optimization**: Add caching and async optimizations
4. **UI Integration**: Connect with web or mobile interfaces
5. **Analytics**: Add conversation flow analytics and optimization

This handoff pattern provides a more natural and flexible way to handle multi-domain conversations while maintaining the benefits of specialized agents. It's particularly effective for complex personal assistant scenarios where users might have requests spanning multiple domains in a single conversation.