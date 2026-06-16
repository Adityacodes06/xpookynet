from fpdf import FPDF

class PDF(FPDF):
    def header(self):
        self.set_font("helvetica", "B", 16)
        self.cell(0, 10, "XpookyNet: Summary & Practical Guide", border=False, align="C", new_x="LMARGIN", new_y="NEXT")
        self.ln(10)
        
    def footer(self):
        self.set_y(-15)
        self.set_font("helvetica", "I", 8)
        self.cell(0, 10, f"Page {self.page_no()}", align="C")

    def chapter_title(self, title):
        self.set_font("helvetica", "B", 14)
        self.set_fill_color(200, 220, 255)
        self.cell(0, 8, title, border=False, fill=True, new_x="LMARGIN", new_y="NEXT")
        self.ln(4)

    def chapter_body(self, text):
        self.set_font("helvetica", "", 11)
        self.multi_cell(0, 6, text)
        self.ln(5)

pdf = PDF()
pdf.add_page()

summary_text = (
    "XpookyNet is a deep learning architecture (Convolutional Neural Network) designed to detect quantum "
    "entanglement by analyzing the density matrices of quantum states. By representing a density matrix "
    "as a 2D multi-channel 'image' (real and imaginary parts), XpookyNet uses convolutional filters to "
    "learn the spatial correlations and structural patterns indicative of quantum entanglement. The model "
    "can act as a binary classifier (Entangled vs. Separable), a multi-class classifier (for various "
    "entanglement partitions in >2 qubit systems), and a regressor to predict the Entanglement of Formation (EoF)."
)
pdf.chapter_title("1. Summary")
pdf.chapter_body(summary_text)

results_text = (
    "Based on the original paper (Kookani et al., 2024), XpookyNet achieves near-perfect accuracy on clean "
    "quantum states (approaching 100%). When tested against realistic hardware noise (depolarizing, amplitude "
    "damping, and phase damping channels), the model maintains high robustness, outperforming purely analytical "
    "methods that lack tolerance to statistical variance. In 'Incomplete Tomography' tests - where only a fraction "
    "of the required Pauli measurements are taken (e.g., 3 out of 15) - the model can still accurately infer "
    "the presence of entanglement with high fidelity."
)
pdf.chapter_title("2. Key Results")
pdf.chapter_body(results_text)

adv_text = (
    "- Noise Tolerance: Highly robust against simulated decoherence and quantum gate noise.\n"
    "- Incomplete Data: Can detect entanglement even when full quantum state tomography is not available.\n"
    "- Computational Speed: Once trained, feed-forward inference is extremely fast compared to complex iterative "
    "tomography solvers or full partial trace operations.\n"
    "- Flexibility: Can learn empirical boundaries for non-ideal physical hardware without strict analytical models."
)
pdf.chapter_title("3. Advantages")
pdf.chapter_body(adv_text)

disadv_text = (
    "- Exponential Scaling Limitation: The input to the model is a full density matrix, which scales exponentially "
    "(2^n x 2^n) with the number of qubits 'n'. This makes it fundamentally incapable of running on large systems "
    "(>10 qubits).\n"
    "- Data Hunger: Requires large datasets of density matrices for training, which are computationally expensive "
    "to simulate for anything beyond small qubit numbers.\n"
    "- Overkill for Perfect Data: If an exact, clean density matrix is already known, using a CNN is unnecessary, "
    "as analytical equations (like the PPT criterion) provide perfect, immediate answers."
)
pdf.chapter_title("4. Disadvantages & Limitations")
pdf.chapter_body(disadv_text)

where_text = (
    "Where it IS useful:\n"
    "1. Near-Term Quantum Hardware (NISQ): Benchmarking and characterizing small logic gates (2-4 qubits) in actual "
    "laboratories where hardware noise makes traditional mathematical boundaries blurry.\n"
    "2. Rapid Lab Diagnostics: Quickly verifying entanglement from partial experimental measurements to save calibration time.\n"
    "\n"
    "Where it is NOT useful:\n"
    "1. Scalable Quantum Computing: You cannot use this for a 50-qubit processor. Storing a 50-qubit density matrix "
    "is impossible on classical computers, and acquiring it experimentally is equally impossible.\n"
    "2. Pure Mathematical Theory: It does not replace exact criteria when dealing with perfect, noiseless state vectors."
)
pdf.chapter_title("5. Where to Use & Practical Applications")
pdf.chapter_body(where_text)

pdf.output("XpookyNet_Practical_Guide.pdf")
print("PDF generated successfully.")
