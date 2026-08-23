"""
make_sample_pdf.py
-------------------
NOT part of the RAG system. This is just a one-off helper to create a
small sample PDF (a fake "Leave Policy" document) so you have something
to test extract.py / chunker.py / etc. with, without needing to find
your own PDF first.

You can delete this file once you have your own real PDFs to test with.
"""

from fpdf import FPDF

pdf = FPDF()

pdf.add_page()
pdf.set_font("Helvetica", size=14)
pdf.cell(0, 10, "Company Leave Policy", ln=True)
pdf.set_font("Helvetica", size=11)
pdf.ln(5)
pdf.multi_cell(0, 8,
    "Section 1: Annual Leave\n"
    "All full-time employees are entitled to 18 days of paid annual "
    "leave per calendar year. Leave accrues monthly at a rate of 1.5 "
    "days per month. Unused annual leave can be carried forward to the "
    "next year, up to a maximum of 10 days. Any leave beyond this cap "
    "will be forfeited on December 31st.\n\n"
    "Section 2: Sick Leave\n"
    "Employees are entitled to 12 days of paid sick leave per year. "
    "A medical certificate is required for sick leave exceeding 2 "
    "consecutive days."
)

pdf.add_page()
pdf.set_font("Helvetica", size=11)
pdf.multi_cell(0, 8,
    "Section 3: Maternity and Paternity Leave\n"
    "Female employees are entitled to 26 weeks of paid maternity leave. "
    "Male employees are entitled to 2 weeks of paid paternity leave, "
    "to be taken within 3 months of the child's birth.\n\n"
    "Section 4: Work From Home Policy\n"
    "Employees may work from home up to 2 days per week, subject to "
    "manager approval. Requests must be submitted at least 24 hours "
    "in advance through the HR portal."
)

pdf.output("data/sample.pdf")
print("Created data/sample.pdf")
