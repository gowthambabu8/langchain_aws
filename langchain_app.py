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


'''
1. Create LLM
2. Create Prompt
3. Create Chain
4. Invoke model
'''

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
        return basic_chain
    except Exception as e:
        print(f"Exception occured in create_chain method :: {str(e)}")

def main():
    try:
        print("Inside main")
        role_inp = "DevOps expert"
        question_inp = "What is the difference between EKS and ECS?"

        llm_created = create_llm()
        prompt_created = create_prompt()
        basic_chain = create_chain(llm_created, prompt_created)

        result = basic_chain.invoke({
            "role": role_inp,
            "history": [],                # empty history for a one-shot call
            "question": question_inp
        })

        print("="*60)
        print(result)
    except Exception as e:
        print("Exception occured inside main")

if __name__== "__main__":
    main()