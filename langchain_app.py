import boto3
from langchain_aws import ChatBedrock
from langchain_core.prompts import (
    ChatPromptTemplate,
    SystemMessagePromptTemplate,
    HumanMessagePromptTemplate,
    MessagesPlaceholder,
)
from langchain_core.messages import HumanMessage, AIMessage
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import TextLoader
from langchain_community.embeddings import BedrockEmbeddings
import os, tempfile
session_store = {}

'''
1. Create LLM
2. Create Prompt
3. Create Chain
4. Invoke model
'''
def generate_session_history(session_id:str) -> InMemoryChatMessageHistory:
    try:
        if session_id not in session_store:
            session_store[session_id] = InMemoryChatMessageHistory()
        return session_store[session_id]
    except Exception as e:
        print(f"Exception occured in generate_session_history method :: {str(e)}")

def create_llm():
    try:
        llm = ChatBedrock(
            model_id="meta.llama3-8b-instruct-v1:0",
            region_name="us-east-1",
            model_kwargs={
                "max_gen_len": 512,    # ✅ Llama uses max_gen_len (NOT maxTokenCount)
                "temperature": 0.7,
                "top_p": 0.9
            }
        )
        return llm
    except Exception as e:
        print(f"Exception occured in create_llm method :: {str(e)}")

def create_prompt():
    try:
        prompt = ChatPromptTemplate.from_messages([
            SystemMessagePromptTemplate.from_template(
                "You are a {role}. Answer concisely and helpfully."
            ),
            MessagesPlaceholder(variable_name="history"),
            HumanMessagePromptTemplate.from_template(
                "Question: {question}"
            )
        ])
        return prompt
    except Exception as e:
        print(f"Exception occured in create_prompt method :: {str(e)}")

def create_chain(llm_created, prompt_created):
    try:
        basic_chain = prompt_created | llm_created | StrOutputParser()

        chain_with_history = RunnableWithMessageHistory(
            basic_chain,
            generate_session_history,
            input_messages_key="question",
            history_messages_key="history"
        )
        return chain_with_history
    
    except Exception as e:
        print(f"Exception occured in create_chain method :: {str(e)}")

def chat(chain, role, session_id):
    try:
        print(f"Role:: {role}")
        print(f"session_id:: {session_id}")

        while True:
            try:
                user_input = input("You: ").strip()

                if not user_input:
                    continue

                if user_input.lower() in ['exit','quit']:
                    print(f"Good Bye!!! Session Ended")
                    break
                
                if user_input.lower() in ['history']:
                    session_history = generate_session_history(session_id)
                    if not session_history.messages:
                        print("No history data found")
                    else:
                        for msg in session_history.messages:
                            speaker = "You " if isinstance(msg,HumanMessage) else "Bot"
                            print(f"{speaker}:: {msg.content[0:100]}")
                            print("----")
                    continue

                if user_input.lower() in ['clear']:
                    session_store[session_id] = InMemoryChatMessageHistory()
                    print("chat history cleared!!!")
                    continue
                
                result = chain.invoke({
                    "role": role,
                    "question": user_input
                },
                config = {"configurable":{"session_id":session_id}}
                )

                print("="*60)
                print(result)
            except KeyboardInterrupt:
                print("Cant interrupted!! Bye")
                break
            except Exception as e:
                print("Exception occured !!")
                break
    except Exception as e:  
        print(f"Exception occured in chat method :: {str(e)}")
def main():
    try:
        print("Inside main")
        role_inp = "DevOps expert"
        session_id = "user_session_1"

        llm_created = create_llm()
        prompt_created = create_prompt()
        basic_chain = create_chain(llm_created, prompt_created)

        chat(basic_chain,role_inp,session_id)
    except Exception as e:
        print("Exception occured inside main")

if __name__== "__main__":
    main()