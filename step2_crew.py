from crewai import Agent, Task, Crew, Process, LLM
from dotenv import load_dotenv

load_dotenv()

llm = LLM(
    model="groq/openai/gpt-oss-120b",
    temperature=0.3
)

# AGENT 1
researcher = Agent(
    role="Market Researcher",
    goal="Research the target business market",
    backstory="You are an experienced market researcher.", 
    llm=llm,
    verbose=True
)

# AGENT 2
analyst = Agent(
    role="Business Analyst",
    goal="Analyse business opportunities",
    backstory="You are an expert business analyst.",
    llm=llm,
    verbose=True
)

# TASK 1
research_task = Task(
    description="""
    Research the AI training market in Tamil Nadu.
    Identify five potential business opportunities.
    Explain your findings.
    """,
    expected_output="Detailed market research report",
    agent=researcher
)

# TASK 2
analysis_task = Task(
    description="""
    Analyse the market research.
    Identify the best opportunities,
    target customers and business needs.
    """,
    expected_output="Business opportunity analysis",
    agent=analyst,
    context=[research_task]
)

# CREATE CREW 
crew = Crew(
    agents=[researcher, analyst],
    tasks=[research_task, analysis_task],
    process=Process.sequential,
    verbose=True
)

result = crew.kickoff()

print(result)
