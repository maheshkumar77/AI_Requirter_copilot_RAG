from pypdf import PdfReader
from sentence_transformers import SentenceTransformer, util
import re

# ----------------------------------------------------
# Read Resume PDF
# ----------------------------------------------------

reader = PdfReader("001.pdf")

resume_text = ""

for page in reader.pages:
    page_text = page.extract_text()

    if page_text:
        resume_text += page_text + "\n"

# ----------------------------------------------------
# Read Job Description TXT
# ----------------------------------------------------

with open("002.txt", "r", encoding="utf-8") as file:
    job_text = file.read()

# ----------------------------------------------------
# Read Skills Database
# ----------------------------------------------------

with open("skill.txt", "r", encoding="utf-8") as file:
    skills_db = [skill.strip() for skill in file.readlines()]

# ----------------------------------------------------
# Extract Name
# ----------------------------------------------------

name = "Not Found"

lines = resume_text.split("\n")

for line in lines:

    line = line.strip()

    if line != "":

        if (
            "@" not in line
            and "phone" not in line.lower()
            and "email" not in line.lower()
            and len(line.split()) <= 4
        ):

            name = line
            break

# ----------------------------------------------------
# Extract Email
# ----------------------------------------------------

emails = re.findall(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
    resume_text,
)

email = emails[0] if emails else "Not Found"

# ----------------------------------------------------
# Extract Phone Number
# ----------------------------------------------------

phones = re.findall(
    r"(?:\+91[-\s]?)?[6-9]\d{9}",
    resume_text,
)

phone = phones[0] if phones else "Not Found"

# ----------------------------------------------------
# Extract Skills from Resume
# ----------------------------------------------------

resume_skills = []

for skill in skills_db:

    if skill.lower() in resume_text.lower():

        resume_skills.append(skill)

# ----------------------------------------------------
# Extract Skills from Job Description
# ----------------------------------------------------

job_skills = []

for skill in skills_db:

    if skill.lower() in job_text.lower():

        job_skills.append(skill)

resume_set = set(resume_skills)
job_set = set(job_skills)

matched_skills = sorted(list(resume_set & job_set))
missing_skills = sorted(list(job_set - resume_set))
extra_skills = sorted(list(resume_set - job_set))

# ----------------------------------------------------
# ATS Score
# ----------------------------------------------------

if len(job_set) > 0:

    ats_score = (len(matched_skills) / len(job_set)) * 100

else:

    ats_score = 0

# ----------------------------------------------------
# Sentence Transformer Similarity
# ----------------------------------------------------

print("\nLoading AI Model...\n")

model = SentenceTransformer("all-MiniLM-L6-v2")

resume_embedding = model.encode(
    resume_text,
    convert_to_tensor=True,
)

job_embedding = model.encode(
    job_text,
    convert_to_tensor=True,
)

similarity = util.cos_sim(
    resume_embedding,
    job_embedding,
)

overall_similarity = similarity.item() * 100

# ----------------------------------------------------
# Print Report
# ----------------------------------------------------

print("=" * 80)
print("ATS RESUME REPORT")
print("=" * 80)

print("\nCandidate Details")
print("-" * 80)

print("Name :", name)
print("Email:", email)
print("Phone:", phone)

print("\nResume Skills")
print("-" * 80)

for skill in resume_skills:
    print("✓", skill)

print("\nRequired Skills")
print("-" * 80)

for skill in job_skills:
    print("✓", skill)

print("\nMatched Skills")
print("-" * 80)

for skill in matched_skills:
    print("✓", skill)

print("\nMissing Skills")
print("-" * 80)

for skill in missing_skills:
    print("✗", skill)

print("\nExtra Skills")
print("-" * 80)

for skill in extra_skills:
    print("•", skill)

print("\nATS Score")
print("-" * 80)

print(f"{ats_score:.2f}%")

print("\nOverall Semantic Similarity")
print("-" * 80)

print(f"{overall_similarity:.2f}%")

print("=" * 80)

if ats_score >= 90:

    print("Excellent Match")

elif ats_score >= 75:

    print("Good Match")

elif ats_score >= 60:

    print("Average Match")

else:

    print("Needs Improvement")

print("=" * 80)