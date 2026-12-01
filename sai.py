import io
import re
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import PyPDF2

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


# ============================================================
# SMART HIRE AI - TWO RESUME COMPARISON
# ============================================================

st.set_page_config(
    page_title="SmartHire AI | Resume Analyzer",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ------------------------- CUSTOM DESIGN --------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {font-family:'Poppins',sans-serif;}
.stApp {
    background: linear-gradient(135deg, #f6f0ff 0%, #eee4ff 52%, #f5efff 100%);
    color: #35205f;
}
.block-container {max-width:1280px;padding-top:1.5rem;padding-bottom:3rem;}

/* Main title: purple + blue blend */
.hero-title {
    text-align:center;
    font-family:Arial, Helvetica, sans-serif;
    font-size:clamp(3rem,6vw,4.6rem);
    font-weight:800;
    letter-spacing:1px;
    margin-bottom:0;
    color:#32105f;
    background:none;
    -webkit-background-clip:initial;
    background-clip:initial;
    text-shadow:none;
}
.hero-subtitle {
    text-align:center;color:#6841a5;font-size:1.08rem;
    font-weight:600;margin:.35rem 0 1.6rem;
}

/* Section headings use purple, blue and pink accents */
.section-title {
    font-size:1.65rem;font-weight:800;color:#6d28d9;
    margin:1.6rem 0 .9rem;text-shadow:0 2px 0 #fff,0 3px 9px rgba(109,40,217,.16);
}
.result-heading {font-size:1.3rem;font-weight:800;color:#2563eb;margin:1rem 0 .5rem;}
h1, h2, h3 {color:#6d28d9;}
h2:nth-of-type(2n) {color:#2563eb;}
h3:nth-of-type(3n) {color:#db2777;}

.glass-card {
    background:linear-gradient(120deg,rgba(255,255,255,.97),rgba(239,230,255,.96));
    border:2px solid #c4b5fd;border-radius:20px;padding:20px 23px;
    color:#35205f;box-shadow:0 8px 24px rgba(109,40,217,.12);
}
div[data-testid="stMetric"] {
    background:linear-gradient(145deg,#ffffff,#f4eaff);
    border:2px solid #c4b5fd;padding:17px;border-radius:18px;
    box-shadow:0 6px 18px rgba(37,99,235,.10);
}
div[data-testid="stMetricLabel"] {color:#7e22ce;font-weight:700;}
div[data-testid="stMetricValue"] {color:#4f46e5;font-weight:800;}
div[data-testid="stFileUploader"] {
    background:rgba(255,255,255,.88);border:2px dashed #a78bfa;
    border-radius:16px;padding:13px;color:#35205f;
}
.stTextInput input,.stTextArea textarea {
    background:#fff!important;color:#35205f!important;
    border:1.5px solid #a78bfa!important;border-radius:12px!important;
}
.stTextInput label,.stTextArea label,.stFileUploader label,
.stMarkdown p,.stMarkdown li {color:#44316b;}
.stButton>button,.stDownloadButton>button {
    background:linear-gradient(90deg,#7c3aed 0%,#9333ea 48%,#2563eb 100%);
    color:#fff;border:1px solid #c4b5fd;border-radius:13px;
    font-weight:800;padding:.72rem 1.15rem;
    box-shadow:0 5px 16px rgba(109,40,217,.18);
}
.stButton>button:hover,.stDownloadButton>button:hover {
    color:#fff;border:1px solid #db2777;filter:brightness(1.06);
}
div[data-testid="stTabs"] button {color:#6d28d9;font-weight:700;}
hr {border-color:#c4b5fd;}
.footer {text-align:center;color:#6841a5;font-size:.9rem;padding-top:1.5rem;font-weight:600;}
.word-card {border-radius:14px;padding:13px 16px;margin:8px 0;border:1.5px solid;}
.word-good {background:#fce7f3;border-color:#f9a8d4;color:#9d174d;}
.word-bad {background:#eaf2ff;border-color:#93c5fd;color:#1e40af;}
.skill-good {background:#eee4ff;border-color:#a78bfa;color:#5b21b6;}
.skill-bad {background:#fce7f3;border-color:#f9a8d4;color:#9d174d;}
[data-testid="stAlert"] {border-radius:14px;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero-title">🤖 SmartHire AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-subtitle">✨ Intelligent Resume Screening & Candidate Comparison ✨</div>',
    unsafe_allow_html=True
)
st.markdown("""
<div class="glass-card">
📌 <b>Welcome to SmartHire AI!</b><br>
Upload two PDF resumes, provide the same job description for both candidates,
and compare their text similarity, required skills, education keywords and experience indicators.
</div>
""", unsafe_allow_html=True)


# ------------------------- SKILLS DATABASE ------------------

SKILLS = [
    "python", "java", "c", "c++", "c#", "sql", "excel", "power bi",
    "tableau", "machine learning", "deep learning", "data analysis",
    "data science", "statistics", "pandas", "numpy", "html", "css",
    "javascript", "communication", "problem solving", "data visualization",
    "scikit-learn", "git", "github", "mysql", "mongodb", "react",
    "node.js", "django", "flask", "tensorflow", "pytorch", "nlp",
    "computer vision", "aws", "azure", "linux", "leadership", "teamwork",
    "project management", "data structures", "artificial intelligence",
    " Power BI".strip().lower(), "matplotlib", "seaborn", "excel"
]

EDUCATION_TERMS = [
    "bachelor", "b.tech", "btech", "b.sc", "bsc", "bachelor of science",
    "master", "m.tech", "mtech", "m.sc", "msc", "mba", "phd",
    "computer science", "information technology", "data science",
    "diploma", "degree"
]


# ------------------------- TEXT UTILITIES -------------------

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z0-9+#.\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def extract_pdf_text(uploaded_pdf):
    """Extract selectable text from a PDF. Scanned PDFs may need OCR."""
    reader = PyPDF2.PdfReader(io.BytesIO(uploaded_pdf.getvalue()))

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise ValueError("This PDF is password-protected. Upload an unlocked PDF.") from exc

    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")

    return clean_text(" ".join(pages))


def extract_skills(text):
    text = clean_text(text)
    found = []

    for skill in SKILLS:
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, text):
            found.append(skill)

    return sorted(set(found))


def extract_job_keywords(job_description):
    """Extract useful individual keywords from the job description."""
    words = re.findall(r"\b[a-zA-Z][a-zA-Z+#.]{2,}\b", clean_text(job_description))
    ignored = set(ENGLISH_STOP_WORDS) | {
        "years", "year", "work", "working", "role", "team", "candidate",
        "ability", "strong", "good", "required", "requirements", "responsibilities",
        "including", "preferred", "knowledge", "skills", "skill"
    }
    # Keep unique keywords in their original appearance order.
    return list(dict.fromkeys(word for word in words if word not in ignored))


def compare_job_words(resume_text, job_description):
    keywords = extract_job_keywords(job_description)
    resume_words = set(re.findall(r"\b[a-zA-Z][a-zA-Z+#.]{2,}\b", clean_text(resume_text)))
    matched = [word for word in keywords if word in resume_words]
    missing = [word for word in keywords if word not in resume_words]
    return matched, missing


def extract_education_terms(text):
    text = clean_text(text)
    return sorted({term for term in EDUCATION_TERMS if term in text})


def estimate_experience_years(text):
    """
    Heuristic only: detects phrases such as '3 years experience'.
    It does not calculate employment dates or verify experience.
    """
    text = clean_text(text)
    patterns = [
        r"(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)\s+(?:of\s+)?(?:work\s+)?experience",
        r"experience\s+(?:of\s+)?(\d+(?:\.\d+)?)\+?\s*(?:years|year|yrs|yr)"
    ]

    values = []
    for pattern in patterns:
        for match in re.findall(pattern, text):
            try:
                values.append(float(match))
            except ValueError:
                pass

    return max(values) if values else None


def calculate_text_similarity(resume_text, job_description):
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    try:
        matrix = vectorizer.fit_transform([
            clean_text(resume_text),
            clean_text(job_description)
        ])
    except ValueError as exc:
        raise ValueError(
            "Not enough meaningful text to calculate similarity. "
            "Please provide a detailed job description and readable PDFs."
        ) from exc

    score = cosine_similarity(matrix[0:1], matrix[1:2])[0][0] * 100
    return float(score)


def analyze_candidate(resume_text, job_description):
    job_skills = extract_skills(job_description)
    candidate_skills = extract_skills(resume_text)

    matched = sorted(set(job_skills) & set(candidate_skills))
    missing = sorted(set(job_skills) - set(candidate_skills))

    if job_skills:
        skill_coverage = (len(matched) / len(job_skills)) * 100
    else:
        skill_coverage = 0.0

    text_similarity = calculate_text_similarity(resume_text, job_description)
    matched_words, missing_words = compare_job_words(resume_text, job_description)

    # Combined screening indicator: 70% text similarity + 30% detected skill coverage.
    # This is a project-defined score, not a probability of hiring.
    combined_score = (0.70 * text_similarity) + (0.30 * skill_coverage)

    return {
        "text_similarity": round(text_similarity, 2),
        "skill_coverage": round(skill_coverage, 2),
        "combined_score": round(combined_score, 2),
        "candidate_skills": candidate_skills,
        "matched_skills": matched,
        "missing_skills": missing,
        "matched_words": matched_words,
        "missing_words": missing_words,
        "education_terms": extract_education_terms(resume_text),
        "experience_years": estimate_experience_years(resume_text)
    }


# ------------------------- INPUTS ----------------------------

st.markdown('<div class="section-title">📂 Upload Your Two Resumes</div>', unsafe_allow_html=True)

col_a, col_b = st.columns(2)

with col_a:
    st.markdown("### 🧑‍💻 Candidate A")
    name_a = st.text_input("Candidate A name", "Candidate A", key="candidate_a_name")
    file_a = st.file_uploader("Upload Candidate A resume (PDF)", type=["pdf"], key="candidate_a_pdf")

with col_b:
    st.markdown("### 👩‍💻 Candidate B")
    name_b = st.text_input("Candidate B name", "Candidate B", key="candidate_b_name")
    file_b = st.file_uploader("Upload Candidate B resume (PDF)", type=["pdf"], key="candidate_b_pdf")

st.markdown('<div class="section-title">💼 Job Requirements</div>', unsafe_allow_html=True)
job_title = st.text_input("Job title", placeholder="Example: Junior Python Developer")
job_description = st.text_area(
    "Paste the job description",
    height=180,
    placeholder="Include responsibilities, qualifications, required technical skills and experience..."
)

st.caption("💡 Tip: Include the important skills in the job description so the skill comparison can detect them.")


# ------------------------- ANALYSIS --------------------------

if st.button("🚀 Compare & Analyze Resumes", type="primary", use_container_width=True):
    if file_a is None or file_b is None:
        st.warning("📎 Please upload both PDF resumes.")
    elif len(job_description.strip()) < 20:
        st.warning("📝 Please enter a more detailed job description (at least 20 characters).")
    else:
        try:
            with st.spinner("🤖 SmartHire AI is reading and comparing both resumes..."):
                text_a = extract_pdf_text(file_a)
                text_b = extract_pdf_text(file_b)

                if len(text_a) < 20 or len(text_b) < 20:
                    raise ValueError(
                        "One or both PDFs contain too little selectable text. "
                        "If the PDF is a scanned image, OCR is required."
                    )

                analysis_a = analyze_candidate(text_a, job_description)
                analysis_b = analyze_candidate(text_b, job_description)

                st.session_state["smart_hire_results"] = {
                    "A": {"name": name_a.strip() or "Candidate A", "text": text_a, **analysis_a},
                    "B": {"name": name_b.strip() or "Candidate B", "text": text_b, **analysis_b},
                    "job_title": job_title.strip() or "Job role",
                    "job_description": job_description
                }

            st.success("✅ Both resumes have been analyzed!")
        except Exception as error:
            st.error(f"⚠️ Analysis error: {error}")


# ------------------------- RESULTS --------------------------

if "smart_hire_results" in st.session_state:
    data = st.session_state["smart_hire_results"]
    a, b = data["A"], data["B"]

    st.divider()
    st.markdown('<div class="section-title">📊 Resume Comparison Dashboard</div>', unsafe_allow_html=True)
    st.markdown(f"**Role being analyzed:** {data['job_title']}")

    m1, m2, m3 = st.columns(3)
    m1.metric(f"🧑 {a['name']}", f"{a['combined_score']:.2f}%")
    m2.metric(f"👩 {b['name']}", f"{b['combined_score']:.2f}%")
    m3.metric("📐 Score Difference", f"{abs(a['combined_score'] - b['combined_score']):.2f} points")

    st.markdown("### 🌈 Overall Screening Score")
    overall_df = pd.DataFrame({
        "Candidate": [a["name"], b["name"]],
        "Screening Score (%)": [a["combined_score"], b["combined_score"]]
    })

    overall_fig = px.bar(
        overall_df, x="Candidate", y="Screening Score (%)",
        color="Candidate", text="Screening Score (%)",
        color_discrete_sequence=["#3B82F6", "#EC4899"],
        range_y=[0, 100], title="Combined Screening Indicator"
    )
    overall_fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    overall_fig.update_layout(
        paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(255,255,255,0)",
        font_color="#30204f", title_font_color="#7136b5",
        yaxis=dict(range=[0, 112], ticksuffix="%"), showlegend=False
    )
    st.plotly_chart(overall_fig, use_container_width=True)

    st.markdown("### 🧩 Score Breakdown")
    breakdown = pd.DataFrame({
        "Candidate": [a["name"], a["name"], b["name"], b["name"]],
        "Measure": ["Text Similarity", "Required Skill Coverage",
                    "Text Similarity", "Required Skill Coverage"],
        "Percentage": [
            a["text_similarity"], a["skill_coverage"],
            b["text_similarity"], b["skill_coverage"]
        ]
    })
    breakdown_fig = px.bar(
        breakdown, x="Candidate", y="Percentage", color="Measure",
        barmode="group", text="Percentage",
        color_discrete_map={
            "Text Similarity": "#3B82F6",
            "Required Skill Coverage": "#EC4899"
        },
        range_y=[0, 110], title="Text Similarity vs Skill Coverage"
    )
    breakdown_fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    breakdown_fig.update_layout(
        paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(255,255,255,0)",
        font_color="#30204f", title_font_color="#7136b5",
        yaxis=dict(ticksuffix="%")
    )
    st.plotly_chart(breakdown_fig, use_container_width=True)

    st.markdown("### 🎯 Colourful Progress Indicators")
    progress_a, progress_b = st.columns(2)
    with progress_a:
        st.markdown(f"**🟢 {a['name']} — {a['combined_score']:.2f}%**")
        st.progress(int(round(a["combined_score"])))
        st.caption(f"Text: {a['text_similarity']:.2f}% | Skills: {a['skill_coverage']:.2f}%")
    with progress_b:
        st.markdown(f"**🟣 {b['name']} — {b['combined_score']:.2f}%**")
        st.progress(int(round(b["combined_score"])))
        st.caption(f"Text: {b['text_similarity']:.2f}% | Skills: {b['skill_coverage']:.2f}%")

    st.divider()
    st.markdown("### 🧠 Required Skills Comparison")
    job_skills = extract_skills(data["job_description"])

    if job_skills:
        skill_rows = []
        for skill in job_skills:
            skill_rows.append({
                "Required Skill": skill,
                a["name"]: "✅ Matched" if skill in a["matched_skills"] else "❌ Not detected",
                b["name"]: "✅ Matched" if skill in b["matched_skills"] else "❌ Not detected"
            })
        st.dataframe(pd.DataFrame(skill_rows), use_container_width=True, hide_index=True)

        skills_chart_data = pd.DataFrame({
            "Candidate": [a["name"], b["name"]],
            "Matched Skills": [len(a["matched_skills"]), len(b["matched_skills"])],
            "Not Detected": [len(a["missing_skills"]), len(b["missing_skills"])]
        }).melt(id_vars="Candidate", var_name="Skill Status", value_name="Number of Skills")

        skills_fig = px.bar(
            skills_chart_data, x="Candidate", y="Number of Skills",
            color="Skill Status", barmode="group", text="Number of Skills",
            color_discrete_map={"Matched Skills": "#3B82F6", "Not Detected": "#EC4899"},
            title="Required Skills: Matched vs Not Detected"
        )
        skills_fig.update_layout(
            paper_bgcolor="rgba(255,255,255,0)", plot_bgcolor="rgba(255,255,255,0)",
            font_color="#30204f", title_font_color="#7136b5"
        )
        st.plotly_chart(skills_fig, use_container_width=True)
    else:
        st.info("No skills from the built-in skills list were detected in the job description.")

    st.divider()
    st.markdown("### 🎓 Education & Experience Indicators")
    edu_a, edu_b = st.columns(2)
    with edu_a:
        st.markdown(f"**🧑 {a['name']}**")
        st.write("Education keywords:", ", ".join(a["education_terms"]) if a["education_terms"] else "No listed keywords detected")
        st.write("Experience phrase detected:", f"{a['experience_years']} years" if a["experience_years"] is not None else "Not detected")
    with edu_b:
        st.markdown(f"**👩 {b['name']}**")
        st.write("Education keywords:", ", ".join(b["education_terms"]) if b["education_terms"] else "No listed keywords detected")
        st.write("Experience phrase detected:", f"{b['experience_years']} years" if b["experience_years"] is not None else "Not detected")

    st.divider()
    st.markdown("### 🔍 Detailed Candidate Review")
    tab_a, tab_b = st.tabs([f"🧑 {a['name']}", f"👩 {b['name']}"])

    for tab, candidate in [(tab_a, a), (tab_b, b)]:
        with tab:
            st.markdown(f"#### 📌 {candidate['name']}")
            st.write(f"**Combined screening indicator:** {candidate['combined_score']:.2f}%")
            st.write(f"**Text similarity:** {candidate['text_similarity']:.2f}%")
            st.write(f"**Required skill coverage:** {candidate['skill_coverage']:.2f}%")
            st.markdown("**✅ Matched required skills**")
            if candidate["matched_skills"]:
                st.success(" · ".join(candidate["matched_skills"]))
            else:
                st.info("No required skills from the keyword list were detected.")
            st.markdown("**⚠️ Skills not selected / not detected**")
            if candidate["missing_skills"]:
                st.markdown(
                    '<div class="word-card skill-bad">😢 <b>Not selected / missing skills:</b><br>'
                    + " · ".join(candidate["missing_skills"]) + '</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="word-card skill-good">😊 All required skills from the skill list were detected!</div>',
                    unsafe_allow_html=True
                )

            st.markdown('<div class="result-heading">📝 Job Description Word Matching</div>', unsafe_allow_html=True)
            if candidate["matched_words"]:
                st.markdown(
                    '<div class="word-card word-good">😊 <b>Matched words:</b><br>'
                    + " · ".join(candidate["matched_words"]) + '</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="word-card word-bad">😢 No matching job-description keywords were detected.</div>',
                    unsafe_allow_html=True
                )

            if candidate["missing_words"]:
                st.markdown(
                    '<div class="word-card word-bad">😢 <b>Unmatched / missing words:</b><br>'
                    + " · ".join(candidate["missing_words"]) + '</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    '<div class="word-card word-good">😊 All extracted job-description keywords were found!</div>',
                    unsafe_allow_html=True
                )
            with st.expander("📄 View extracted resume text"):
                st.write(candidate["text"])

    st.divider()
    st.markdown("### 🏆 Comparison Summary")
    difference = abs(a["combined_score"] - b["combined_score"])
    if a["combined_score"] > b["combined_score"]:
        st.success(f"⭐ {a['name']} has the higher project screening indicator by {difference:.2f} points.")
    elif b["combined_score"] > a["combined_score"]:
        st.success(f"⭐ {b['name']} has the higher project screening indicator by {difference:.2f} points.")
    else:
        st.info("🤝 Both candidates have the same project screening indicator.")

    st.caption(
        "⚠️ These are project-defined text and keyword indicators, not hiring probabilities or objective measures "
        "of candidate quality. Education and experience are simple keyword/phrase detections and may be incomplete. "
        "Review original resumes and assess candidates consistently with human judgment."
    )

    st.divider()
    st.markdown("### 📥 Download Detailed Comparison Report")
    report = pd.DataFrame({
        "Candidate": [a["name"], b["name"]],
        "Combined Screening Indicator (%)": [a["combined_score"], b["combined_score"]],
        "Text Similarity (%)": [a["text_similarity"], b["text_similarity"]],
        "Required Skill Coverage (%)": [a["skill_coverage"], b["skill_coverage"]],
        "Matched Skills": [", ".join(a["matched_skills"]), ", ".join(b["matched_skills"])],
        "Not Detected Skills": [", ".join(a["missing_skills"]), ", ".join(b["missing_skills"])],
        "Matched Job Words": [", ".join(a["matched_words"]), ", ".join(b["matched_words"])],
        "Unmatched Job Words": [", ".join(a["missing_words"]), ", ".join(b["missing_words"])],
        "Education Keywords": [", ".join(a["education_terms"]), ", ".join(b["education_terms"])],
        "Experience Phrase (years)": [a["experience_years"], b["experience_years"]]
    })
    st.download_button(
        "⬇️ Download Comparison Report (CSV)",
        data=report.to_csv(index=False).encode("utf-8"),
        file_name="SmartHire_AI_Detailed_Comparison.csv",
        mime="text/csv"
    )

st.markdown("""
<div class="footer">
💜 <b>SmartHire AI — Intelligent Resume Screening</b><br>
Developed by Beyreddi Madhushalini &amp; Midatana Hasini<br>
✨ Python | NLP | Machine Learning | Streamlit | Plotly
</div>
""", unsafe_allow_html=True)
