from strands.hooks import AgentInitializedEvent, HookProvider, HookRegistry, MessageAddedEvent
from bedrock_agentcore.memory import MemoryClient
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
logger = logging.getLogger("agentcore-memory")


class MortgageAssistantMemoryHookAbstract(HookProvider):
    """An abstract class extending Strands provided HookProvider class. 

        This class should be extended and on_message_added() should be overriden to customise memory related behaviors
    """
    def __init__(self, agent_name: str, memory_client: MemoryClient, memory_id: str, actor_id: str, session_id: str):
        self.agent_name = agent_name
        self.memory_client = memory_client
        self.memory_id = memory_id
        self.actor_id = actor_id
        self.session_id = session_id

    def register_hooks(self, registry: HookRegistry) -> None:
        """Register memory hooks"""
        registry.add_callback(MessageAddedEvent, self.on_message_added)
        registry.add_callback(AgentInitializedEvent, self.on_agent_initialized)
        
    def on_agent_initialized(self, event: AgentInitializedEvent):
        """Load recent conversation history when agent starts"""
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - AgentInitializedEvent")
        logger.info(event)
        
        short_term_context = self.get_short_term_context()
        event.agent.system_prompt += short_term_context
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - Short term context added to system prompt:")
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - System_prompt: {event.agent.system_prompt}")

    def on_message_added(self, event: MessageAddedEvent):
        pass

    def process_saving_message(self, messages):
        # if the message does not have meaningful to store, skip 
        if "text" not in messages[-1]["content"][0].keys():
            logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - Skipping creating memory record as this is no \"text\" in this message")
            return

        messages_to_store = [(messages[-1]["content"][0]["text"], messages[-1]["role"])]
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - Creating a memory record")
        self.save_messages_to_memory(messages_to_store)

    def process_long_term_memory_retrieval(self, messages):
        # for a user query, find corresponding long term context, and add it to the message as context
        if messages[-1]["role"] == "user" and "toolResult" not in messages[-1]["content"][0]:
            logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - fetching long term memory as context")
            user_query = messages[-1]["content"][0]["text"]
            long_term_context = self.get_long_term_context(user_query)
            messages[-1]["content"][0]["text"] = (
                f"Customer Context:\n{long_term_context}\n\n{user_query}"
            )
            logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - long term context added to message:")
            logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - {messages[-1]["content"][0]["text"]}")
        
    def save_messages_to_memory(self, messages_to_store):
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - message to store: {messages_to_store}")
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - Creating a memery record using create_event")
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - memory_id: {self.memory_id}")
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - actor_id: {self.actor_id}")
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - session_id: {self.session_id}")
        
        try:
            self.memory_client.create_event(
                memory_id=self.memory_id,
                actor_id=self.actor_id,
                session_id=self.session_id,
                messages=messages_to_store
            )
            logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - memory record created")

        except Exception as e:
            logger.error(f"[{self.__class__.__name__}] - {self.agent_name} - Failed to store message: {e}")
            logger.error(f"[{self.__class__.__name__}] - {self.agent_name} - Error occurred: {str(e)}")

    def get_long_term_context(self, user_query):
        long_term_context = ""
        try:
            # Retrieve customer facts and preference
            long_term_context_list = []
            
            namespaces_to_query = [f"mortgage_assistant/{self.actor_id}/facts", 
                                f"mortgage_assistant/{self.actor_id}/preferences"]
            for namespace in namespaces_to_query:
                logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - get_long_term_context() | namespaces: {namespace}")
                
                memories = self.memory_client.retrieve_memories(
                    memory_id=self.memory_id,
                    namespace=namespace.format(actorId=self.actor_id),
                    query=user_query,
                    top_k=3
                )
                
                for memory in memories:
                    if isinstance(memory, dict):
                        content = memory.get('content', {})
                        if isinstance(content, dict):
                            text = content.get('text', '').strip()
                            if text:
                                long_term_context_list.append(text)
            
            # Inject customer context into the query
            if long_term_context_list:
                long_term_context = "\n".join(long_term_context_list)
                logger.info(f"Retrieved {len(long_term_context_list)} customer context records")
                
        except Exception as e:
            logger.error(f"Failed to retrieve long term memory: {e}")
            
        return long_term_context
        
    def get_short_term_context(self):
        short_term_context = ""
        try:
            # Get last 5 conversation turns
            recent_turns = self.memory_client.get_last_k_turns(
                memory_id=self.memory_id,
                actor_id=self.actor_id,
                session_id=self.session_id,
                k=5,
                branch_name="main"
            )

            if recent_turns:
                # Format conversation history for context
                context_messages = []
                for turn in recent_turns:
                    for message in turn:
                        role = message['role'].lower()
                        content = message['content']['text']
                        context_messages.append(f"{role.title()}: {content}")

                context = "\n".join(context_messages)
                short_term_context = f"\n\nRecent conversation history:\n{context}\n\nContinue the conversation naturally based on this context."
            
                logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - ✅ Loaded {len(recent_turns)} recent conversation turns")
                # logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - short_term_context: {context}")
            else:
                logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - No previous conversation history found")

        except Exception as e:
            logger.error(f"[{self.__class__.__name__}] - {self.agent_name} - Failed to load conversation history: {e}")
        
        return short_term_context
    

class MortgageAssistantSupervisorMemoryHook(MortgageAssistantMemoryHookAbstract):
    """Memory hook for supervisor agents in Strands, where all user visible messages will pass through.
    
        This class overriding on_message_added method to 
        1. save the message to agentcore memory
        2. retrieve long-term memory related to the user query
    """
    def on_message_added(self, event: MessageAddedEvent):
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - MessageAddedEvent")
        messages = event.agent.messages
        self.process_saving_message(messages)
        self.process_long_term_memory_retrieval(messages)


class MortgageAssistantSubAgentMemoryHook(MortgageAssistantMemoryHookAbstract):
    """Memory hook for sub-agents in Strands, where user messages are repeated, and agent messages
        could be overwritten by the supervisor agent. 
    
        This class overriding on_message_added method to retrieve long-term memory related to the user query
    """
    def on_message_added(self, event: MessageAddedEvent):
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - MessageAddedEvent")
        messages = event.agent.messages
        logger.info(f"[{self.__class__.__name__}] - {self.agent_name} - messages: {messages}")
