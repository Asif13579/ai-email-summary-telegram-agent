from huggingface_hub import InferenceClient
from config.settings import HF_API_KEY
#from langchain_community.chat_models import ChatOllama
from langchain_ollama import ChatOllama

llm=ChatOllama(model="llama3:latest")

# client = InferenceClient(
#     model="mistralai/Mistral-7B-Instruct-v0.2",
#     token=HF_API_KEY
# )

def extract_job_info(email_text):

    prompt = f"""
    You are an email analyzer. You have to classify emails as job related or ml ai data science related or other.

    Classify email type:

    JOB
    AI_RELATED
    OTHER

    Return JSON ONLY in this format:

    {{
    "type": "",
    "company": "",
    "role": "",
    "location": "",
    "experience": "",
    "apply_link": "",
    "company_link": "",
    "skills": [],
    "summary": []
    }}

    Rules:
    - skills must list key technologies (Python, NLP, AWS, SQL, LLM etc)
    - summary must contain 2–3 bullet points
    - if not JOB, skills can be empty
    - output must be valid JSON
    - do not include markdown

    Email:
    {email_text}
    """

    response=llm.invoke(prompt)
    # response = client.chat_completion(
    #     messages=messages,
    #     max_tokens=512,
    #     temperature=0.1
    # )

    return response.content

if __name__ == "__main__":
    sample_email = """
    Subject: AI Engineer Job Opportunity

    Hi, we are hiring an AI Engineer.
    Experience: 2+ years
    Skills: Python, NLP, LLM, AWS
    Apply at: https://example.com
    """

    result = extract_job_info(sample_email)
    print("\nFINAL OUTPUT:\n")
    print(result)