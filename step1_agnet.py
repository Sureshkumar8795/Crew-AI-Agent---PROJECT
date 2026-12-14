from crewai import Agent, LLM  ## இது CrewAI-ல் AI Agent உருவாக்கவும், AI Model connect செய்யவும் தேவையான Agent மற்றும் LLM classes-ஐ import செய்கிறது.
from dotenv import load_dotenv

load_dotenv()

llm = LLM(
    model="groq/openai/gpt-oss-120b",
    temperature=0.3
)

researcher = Agent(
    role="Market Research Analyst",

    goal="Understand the AI training market",

    backstory=""" 
    You are an experienced market research analyst.
    You understand AI education and business trends.
    """,

## Backstory என்பது ஒரு AI Agent-க்கு அதன் அனுபவம், அறிவு மற்றும் பின்னணியைச் சொல்லி, அது எப்படி வேலை செய்ய வேண்டும் என்று புரிய வைப்பது.

    llm=llm,

    verbose=True ##verbose=True என்பது Agent வேலை செய்யும்போது அதன் செயல்பாடுகள் மற்றும் ஒவ்வொரு படியையும் detailed-ஆக terminal-ல் காட்ட உதவும்.
)

result = researcher.kickoff( ## researcher.kickoff() என்பது Researcher Agent-ஐ இயக்கி, அதற்குக் கொடுத்த வேலையைச் செய்யத் தொடங்குகிறது.
    "Explain the AI training market in India "
    "and identify five business opportunities."
)

print(result)