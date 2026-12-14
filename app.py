
import os
import streamlit as st

from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import SerperDevTool 
## SerperDevTool என்பது AI Agent இணையத்தில் Google Search மூலம் தகவல்களைத் தேட உதவும் ஒரு tool.
 
load_dotenv()


## - Agent – AI worker உருவாக்க.
## - Task – Agent-க்கு வேலை கொடுக்க.
## - Crew – பல Agents-ஐ ஒன்றாக இணைக்க.
## - Process – Agents எந்த வரிசையில் வேலை செய்ய வேண்டும் என்பதைத் தீர்மானிக்க.
## - LLM – Agent பயன்படுத்தும் AI model-ஐ connect செய்ய.
## Simple example: Agent = Worker, Task = Work, Crew = Team, Process = Workflow, LLM = Brain.

# -------------------------
# 1. CONFIGURATION
# -------------------------

st.set_page_config(
    page_title="AI Lead Generation",
    page_icon="🤖",
    layout="wide"
)

llm = LLM(
    model="groq/openai/gpt-oss-120b",
    temperature=0.2
)

search_tool = SerperDevTool() ## SerperDevTool என்பது AI Agent இணையத்தில் Google Search மூலம் தகவல்களைத் தேட உதவும் ஒரு tool.

# -------------------------
# 2. CREATE AGENTS
# -------------------------

researcher = Agent(
    role="Market Research Specialist",
    goal="Research the target market and find relevant companies",
    backstory="You are an expert market researcher.",  ## Backstory என்பது ஒரு AI Agent-க்கு அதன் அனுபவம், அறிவு மற்றும் பின்னணியைச் சொல்லி, அது எப்படி வேலை செய்ய வேண்டும் என்று புரிய வைப்பது.
    tools=[search_tool],
    llm=llm,
    verbose=True ##verbose=True verbose=True என்பது Agent வேலை செய்யும்போது அதன் செயல்பாடுகள் மற்றும் ஒவ்வொரு படியையும் detailed-ஆக terminal-ல் காட்ட உதவும்.

)

lead_finder = Agent(
    role="Lead Generation Specialist",
    goal="Discover potential business leads with website evidence",
    backstory="You specialize in finding relevant business prospects.",
    tools=[search_tool],
    llm=llm,
    verbose=True
)

analyst = Agent(
    role="Business Lead Analyst",
    goal="Evaluate and score potential leads",
    backstory="You are an experienced B2B business analyst.",
    llm=llm,
    verbose=True
)

email_writer = Agent(
    role="B2B Outreach Specialist",
    goal="Write personalized professional outreach emails",
    backstory="You are an expert in professional business communication.",
    llm=llm,
    verbose=True
)

reporter = Agent(
    role="Business Report Manager",
    goal="Prepare a clear final lead generation report",
    backstory="You are an expert business reporting specialist.",
    llm=llm,
    verbose=True
)

# -------------------------
# 3. CREATE TASKS
# -------------------------

def create_crew(niche, location, service):

## def create_crew(niche, location, service): என்பது Business niche, Location, Service ஆகியவற்றை input-ஆகப் பெற்று, அதற்கேற்ற AI Agents மற்றும் Tasks கொண்ட Crew-வை உருவாக்கும் Python function.

    research_task = Task(
        description=f"""
        Research the business market for {niche}
        in {location}.

        Understand market demand, customer segments
        and potential business opportunities.

        Use web search and include source URLs.
        Do not invent companies or facts.
        """,
        expected_output="Market research with source URLs",
        agent=researcher
    )

## இது கொடுத்த Business niche மற்றும் Location-ஐ வைத்து market research செய்ய Agent-க்கு instruction கொடுக்கிறது.
## {} இதன் பெயர் Curly Braces (சுருள் அடைப்புக்குறிகள்). Python-ல் இது Dictionary-யையும் குறிக்கும்.
## Docstring என்பது ஒரு function, class அல்லது module என்ன வேலை செய்கிறது என்பதை விளக்கப் பயன்படுத்துகிறோம்.


    lead_task = Task(
        description=f"""
        Find up to 10 real companies in {location}
        related to {niche}.

        For every company provide:
        - Company name
        - Official website if found
        - Business description
        - Evidence of relevance
        - Source URLs

        Search independently and verify details
        against available search evidence.

        Do not invent contact details.
        """,
        expected_output="List of potential business leads with evidence",
        agent=lead_finder,
        context=[research_task]
    )

    analysis_task = Task(
        description=f"""
        Analyse all potential leads.

        Our service is: {service}

        Score each lead from 1 to 10 based on
        how relevant the company appears to our service.

        Explain the reason for each score.
        Mark missing or uncertain information.
        Do not claim a company needs our service
        without supporting evidence.
        """,
        expected_output="Ranked lead analysis with explanations",
        agent=analyst,
        context=[research_task, lead_task]
    )

    email_task = Task(
        description="""
        Create a personalized professional outreach
        email draft for each high-scoring lead.

        Use only available company evidence.
        Do not invent recipient names or email addresses.

        Include:
        - Subject
        - Greeting
        - Business-specific opening
        - Relevant service proposal
        - Call to action
        """,
        expected_output="Personalized outreach email drafts",
        agent=email_writer,
        context=[analysis_task]
    )

    report_task = Task(
        description="""
        Prepare a complete business lead generation report.

        Include:
        1. Market overview
        2. Company lead list
        3. Lead scores and reasons
        4. Outreach email drafts
        5. Source URLs
        6. Recommendations

        Use Markdown formatting.
        Separate verified facts from assumptions.
        """,
        expected_output="Complete Markdown lead generation report",
        agent=reporter,
        context=[
            research_task,
            lead_task,
            analysis_task,
            email_task
        ]
    )

    # -------------------------
    # 4. CREATE CREW
    # -------------------------

    crew = Crew(  ## crew = Crew() என்பது பல AI Agents மற்றும் Tasks-ஐ ஒன்றாக இணைத்து ஒரு team உருவாக்கப் பயன்படுகிறது.
        agents=[
            researcher,
            lead_finder,
            analyst,
            email_writer,
            reporter
        ],

        tasks=[
            research_task,
            lead_task,
            analysis_task,
            email_task,
            report_task
        ],

        process=Process.sequential, ## Process.sequential என்பது AI Agents ஒவ்வொருவராக வரிசையாக தங்களுடைய Task-ஐ முடிக்கச் சொல்லும்.
        verbose=True
    )

    return crew


# -------------------------
# 5. STREAMLIT UI
# -------------------------

st.title("🤖 AI Business Lead Generation")
st.write("Research, discover and analyse business leads using AI agents.")

col1, col2 = st.columns(2)

with col1:
    niche = st.text_input(
        "Business niche",
        placeholder="AI Training Companies"
    )

    location = st.text_input(
        "Target location",
        placeholder="Tamil Nadu, India"
    )

with col2:
    service = st.text_input(
        "Your service",
        placeholder="Corporate AI Training"
    )

    st.info("Five AI agents will collaborate to generate your report.")

if st.button("🚀 Generate Business Leads", type="primary"):

    if not niche or not location or not service:
        st.warning("Please fill in all fields.")

    elif not os.getenv("GROQ_API_KEY") or not os.getenv("SERPER_API_KEY"):
        st.error("Please configure both API keys in your .env file.")

    else:
        try:
            with st.spinner("AI agents are working..."):

                crew = create_crew(
                    niche,
                    location,
                    service
                )

                result = crew.kickoff()

            st.success("Research completed!")

            st.subheader("📊 Final Business Report")

            st.markdown(str(result))

            st.download_button(
                "Download Report",
                data=str(result),
                file_name="business_lead_report.md",
                mime="text/markdown"
            )

        except Exception as e:
            st.error(f"An error occurred: {e}")
