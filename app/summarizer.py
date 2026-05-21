from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline
import time

# =========================
# LOAD MODEL
# =========================
pipe=pipeline("text-generation",model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",device_map="auto",max_new_tokens=256,temperature=0.2)

# =========================
# EMAIL SUMMARY
# =========================

def summarize_email(email_text):
    messages=[
    {
        "role":"system",
        "content":"You are an AI assistant that summarizes emails into concise bullet points."
    },
    {
        "role":"user",
        "content":f"Summarize this email in 3 concise bullet points:\n\n{email_text}"
    }
    ]
    prompt=pipe.tokenizer.apply_chat_template(
        messages, tokenize=False,add_generation_prompt=True
    )
    start=time.time()
    response=pipe(
        prompt,max_new_tokens=120,temperature=0.3,do_sample=True,return_full_text=False,clean_up_tokenization_spaces=False
    )
    summary=response[0]["generated_text"]
    return {
        "summary":summary,
        "latency": round(time.time()-start,2)
    }

# =========================
# LANGCHAIN LLM
# =========================
# llm=HuggingFacePipeline(pipeline=pipe)

# # =========================
# # EMAIL SUMMARY
# # =========================
# def summarize_email(email_text):
#     prompt=f"""
#     Summarize this email in 3 concise bullet points:

#     {email_text}
#     """
#     response=llm.invoke(prompt)

#     return response

# if __name__=="__main__":
#     sample_email = """
#     Hi Team,

#     The client meeting has been rescheduled to Friday 4 PM.
#     Please prepare the updated AI architecture deck and share
#     the deployment status before the meeting.

#     Also ensure all pending bugs are resolved.

#     Thanks,
#     Manager
#     """

#     summary = summarize_email(sample_email)

#     print("\n===== EMAIL SUMMARY =====\n")
#     print(summary)

# =========================
# MAIN
# =========================
if __name__ == "__main__":

    sample_email = """
    Hi Team,

    The client meeting has been rescheduled to Friday 4 PM.
    Please prepare the updated AI architecture deck and share
    the deployment status before the meeting.

    Also ensure all pending bugs are resolved.

    Thanks,
    Manager
    """

    result = summarize_email(sample_email)

    print("\n===== EMAIL SUMMARY =====\n")
    print(result["summary"])

    print(f"\nLatency: {result['latency']}s")