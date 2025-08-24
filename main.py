from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

import os

load_dotenv()

def main():

    summary_template = """
    Given the information {information} about a person I want you to create:
    1. A short summary
    2. Two insteresting facts
    """

    prompt_tempate = PromptTemplate(
        template=summary_template, 
        input_variables=['information']
    )

    # llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0.7)
    llm = ChatOllama(model="gpt-oss", temperature=0.7, base_url="http://localhost:11434")
    
    information = """
    Name: Marco
    Age: 30
    Profession: Software Engineer
    Hobbies: Hiking, Reading, Traveling
    Location: San Francisco, CA
    """

    chain = prompt_tempate | llm

    response = chain.invoke({'information': information})
    print(response)



if __name__ == "__main__":
    main()
