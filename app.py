import streamlit as st
from pypdf import PdfReader
from langchain_groq import ChatGroq 
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import List

class SWOT(BaseModel):
    strengths: List[str] = Field(description="Internal capabilities, assets, or core competencies.")
    weaknesses: List[str] = Field(description="Internal vulnerabilities, missing resources, or operational bottlenecks.")
    opportunities: List[str] = Field(description="External market trends, unserved niches, or macro shifts.")
    threats: List[str] = Field(description="External competitive, regulatory, or macroeconomic risks.")

class Force(BaseModel):
    rating: str = Field(description="High, Medium, or Low")
    analysis: str = Field(description="Brief justification based on the case data.")

class FiveForces(BaseModel):
    threat_of_new_entrants: Force
    bargaining_power_of_suppliers: Force
    bargaining_power_of_buyers: Force
    threat_of_substitutes: Force
    competitive_rivalry: Force

class Lesson(BaseModel):
    lesson: str = Field(description="The core strategic takeaway.")
    context: str = Field(description="How this specific company proved or disproved this business theory.")

class CaseSummary(BaseModel):
    swot: SWOT
    porters_five_forces: FiveForces
    key_lessons: List[Lesson]

st.set_page_config(page_title="MBA Case Study Summarizer", layout="wide")
st.title("💼 MBA Case Study Copilot (Free Edition)")
st.subheader("Upload a business case to extract SWOT, Porter's Five Forces, and Key Takeaways")

uploaded_file = st.file_uploader("Upload Case Study (PDF)", type=["pdf"])

if uploaded_file is not None:
    with st.spinner("Extracting text from PDF..."):
        reader = PdfReader(uploaded_file)
        case_text = ""
        for page in reader.pages:
            case_text += page.extract_text() + "\n"
    
    st.success("PDF loaded successfully!")
    
    if st.button("Generate Strategic Analysis", type="primary"):
        with st.spinner("Groq LPUs analyzing case data instantly..."):
            try:
                llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)
                structured_llm = llm.with_structured_output(CaseSummary)
                
                prompt_template = ChatPromptTemplate.from_messages([
                    ("system", (
                        "You are an expert McKinsey consultant and Harvard Business School professor. "
                        "Analyze the provided business case study thoroughly. Extract specific facts, "
                        "metrics, and frameworks. Do not generalize; rely only on the text provided."
                    )),
                    ("user", "Analyze the following case study text:\n\n{text}")
                ])
                
                chain = prompt_template | structured_llm
                result = chain.invoke({"text": case_text})
                
                tab1, tab2, tab3 = st.tabs(["📊 SWOT Analysis", "🛡️ Porter's Five Forces", "💡 Key Lessons"])
                
                with tab1:
                    st.header("SWOT Analysis")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.success("### 💪 Strengths")
                        for s in result.swot.strengths: st.write(f"- {s}")
                        st.info("### 🔮 Opportunities")
                        for o in result.swot.opportunities: st.write(f"- {o}")
                    with col2:
                        st.warning("### ⚠️ Weaknesses")
                        for w in result.swot.weaknesses: st.write(f"- {w}")
                        st.error("### 🚨 Threats")
                        for t in result.swot.threats: st.write(f"- {t}")
                        
                with tab2:
                    st.header("Porter's Five Forces")
                    forces = result.porters_five_forces
                    forces_dict = {
                        "Threat of New Entrants": forces.threat_of_new_entrants,
                        "Bargaining Power of Suppliers": forces.bargaining_power_of_suppliers,
                        "Bargaining Power of Buyers": forces.bargaining_power_of_buyers,
                        "Threat of Substitutes": forces.threat_of_substitutes,
                        "Competitive Rivalry": forces.competitive_rivalry
                    }
                    for name, data in forces_dict.items():
                        with st.expander(f"**{name}** — :orange[{data.rating}]"):
                            st.write(data.analysis)
                            
                with tab3:
                    st.header("Executive Key Takeaways")
                    for idx, item in enumerate(result.key_lessons):
                        st.markdown(f"#### {idx+1}. {item.lesson}")
                        st.caption(f"**Case Context:** {item.context}")
                        st.write("---")
                        
            except Exception as e:
                st.error(f"An error occurred during analysis: {e}")
