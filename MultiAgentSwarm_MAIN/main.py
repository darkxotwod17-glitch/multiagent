import asyncio

from datetime import datetime
from dotenv import load_dotenv
from MultiAgentSwarm import MultiAgentSwarm
from deep import listen, should_quit

load_dotenv()


async def main():
    
    swarm = MultiAgentSwarm()
    
    thread_id = f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    while True:
        try:
            user_input = await listen()
            print(f"\n You: {user_input}")
            
            # Check if user wants to quit
            if should_quit(user_input):
                print("Exited System")
                break
            
            if user_input.strip():
                print(f"\n🔄 Processing query through agent swarm...")
                result = await swarm.run_query(user_input, thread_id)
                
                if result["status"] == "completed":
                    print(f"\n---------Tasks Completed----------")

                else:
                    print(f"\nError: {result['error']}")
                    if 'error_details' in result:
                        print("\nError details:")
                        print(result['error_details'])
            else:
                print("No input detected. Please try again.")

        except Exception as e:
            print(f"\nUnexpected error: {str(e)}")

if __name__ == "__main__":
    asyncio.run(main())