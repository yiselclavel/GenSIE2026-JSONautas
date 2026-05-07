# GenSIE2026-YiDiArCaDe

Participation in GenSIE 2026 (<https://github.com/gia-uh/gensie>)

## Description

### Measures

| Pipelines  | Model          | Micro-F1 | Hardware              | Timeout | Environment | Quantization |
|------------|----------------|----------|-----------------------|---------|------------|--------------|
| baseline   | Salamadra7b    | 0.0169   | CPU:i5-10 RAM:16GB    | 60      | LM Studio | IQ4_NL |
| prompting  | Salamadra7b    |          |                       |         | LM Studio |  IQ4_NL |
| rag        | Salamadra7b    | 0.0674   | CPU:i5-10 RAM:16GB    | 60      | LM Studio |  IQ4_NL |
| baseline   | llama 3.2 1b   | 0.0888   | CPU:i5-10 RAM:16GB    | 120     | LM Studio |  Q8_0 |
| prompting  | llama 3.2 1b   |          |                       |         | LM Studio |  Q8_0 |
| rag        | llama 3.2 1b   |          | CPU:i5-10 RAM:16GB    |         | LM Studio |  Q8_0 |

### Technical setup

### Specific runtime requirements

### Pipelines

* prompt_eng: Standard prompt-based extraction.
* rag: RAG-based extraction.
* gcdecoding: Extraction based on Grammar-Constrained Decoding.


### Members

| Name | Affiliation | Role |
| :--- | :--- | :--- |
| Yisel Clavel Quintero  |   University of Holguín (UHO) | PhD Student, Associate Professor  | 
| Dionis López Ramos |   University of Oriente (UO) |  PhD, Professor | 
| Derek Naharai Herrera Domínguez |   University of Computer Science (UCI) |  Pre-grade Student | 
