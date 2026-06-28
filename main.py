from pypdf import PdfReader

reader=PdfReader("sampe.pdf")

text=""
for page in reader.pages:
    text += page.extract_text() + "\n\n----- New Page -----\n\n"

print(text)

