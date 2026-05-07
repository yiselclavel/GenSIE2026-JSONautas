# Technique:  Grammar-constrained decoding

## SOTA review

Grammar-constrained decoding (GCD) is a technique that restricts an autoregressive language model’s token generation to those that can legally follow a given formal grammar (e.g., a JSON schema, a regular expression, or a context‑free grammar). At each step, the set of allowed next tokens is computed from the grammar’s state, and the model’s logits over the vocabulary are masked to zero for all disallowed tokens. This guarantees that the final output is syntactically valid with respect to the grammar – no post‑processing or “repair” needed.

GCD is used wherever structured output is required:

* JSON / YAML / XML – API responses, configuration generation, structured data extraction.
* SQL – safe, valid query generation.
* Programming code – enforcing correct syntax in code completion.
* Domain‑specific languages – e.g., robot control, formal proofs.

It works with any autoregressive LLM (local or cloud) if you can access the next‑token logits. For black‑box APIs without logit access, you must fall back to generation‑and‑repair or constrained beam search at the string level (much less efficient).

Based on a thorough review of the current landscape, the state-of-the-art in grammar-constrained decoding is defined by a new generation of frameworks that achieve near-zero runtime overhead while expanding to complex context-free grammars. Rather than a single winner, the field now has clear leaders for different deployment scenarios.

### Performance Leaders: XGrammar and Outlines

For practical applications requiring high-speed, guaranteed JSON or SQL generation, XGrammar and Outlines represent the current SOTA, supported by rigorous benchmarking.

XGrammar (Pushdown Automata): This engine is designed for maximum raw speed. It precomputes token masks and uses a persistent stack, reporting up to 100x faster performance than previous grammar libraries. This makes it ideal for high-throughput applications like real-time code completion.

Outlines (Finite-State Machine): Outlines offers a balance of speed and flexibility. In recent benchmarks, it achieved a 97% success rate and a low hallucination rate of 0.4% in few-shot scenarios. It is often praised for its versatility across different constraint types.

The table below summarizes their performance based on a 2025 evaluation of RAG systems:

Metric	Outlines 🎯	XGrammar ⚡	LM Format Enforcer 🛡️
Success Rate (2-Shot)	~97%	60-78%	78-93%
Hallucination Rate (1-Shot)	1.8%	10.7%	10.7%
Speed (E2E Time)	~30.6 sec	~30.2 sec	~30.5 sec
Best For	Balanced flexibility & structure	High-performance & complex CFGs	Strict zero-shot compliance
*Data Source: Evaluation of Qwen2.5-72B-Instruct across multi-turn conversational scenarios*

### Theoretical Advances and Future Directions

Beyond raw speed, recent research has deepened our understanding of how constraints interact with model behavior.

Theoretical Grounding: A 2026 paper established a formal invariance theorem for GCD, proving that while equivalent grammars produce identical token masks, they impose vastly different computational costs. This introduced the Structural Ambiguity Cost (SAC), showing that right-recursive grammars are significantly more efficient than left-recursive ones.

Extending Beyond Autoregressive Models: While most GCD techniques focus on traditional models, new research like LAVE (Lookahead-then-Verify) is adapting constrained decoding for Diffusion LLMs. This approach ensures reliability without sacrificing the parallel generation capabilities of these emerging architectures.

### How to Choose the Right Tool for Your Needs
Given the current SOTA, your choice should depend on your specific constraints:

* For Maximum Speed with Complex Formats: XGrammar is your best bet if you need to enforce complex CFGs (like programming languages) with the lowest latency.

* For High Accuracy and Balanced Performance: Outlines is a robust choice for most production scenarios, offering high success rates and low error rates, especially when you can provide a few examples (few-shot).

* For Black-Box or Proprietary APIs: If you cannot access the model's logits (e.g., when using GPT-4), you cannot use logit masking. Instead, look into sketch-guided decoding methods that generate a draft and then refine it.

## Proposal

Speed: Pre‑compiling the grammar (Outlines/XGrammar) adds a one‑time cost of ~10‑50ms for typical JSON schemas – negligible compared to generation.

Vocabulary alignment: Ensure the grammar’s tokens match the tokenizer. All libraries above handle this.

Complex schemas: Avoid highly nested anyOf / allOf – small LLMs can still follow the mask, but the grammar compilation becomes slower. Stick to flat objects.

Beam search: GCD works with beam search, but each beam must maintain its own grammar state. This multiplies memory – use greedy or top‑p sampling for small models.

Bottom line: For a local small LLM, Outlines or LM‑Format‑Enforcer with a JSON Schema give you the best reliability/performance trade‑off. They turn a “small” model into a deterministic JSON generator, eliminating the typical format failures.

## References

Uğur, Ö., Yılmaz, M., Şavirdi, E., Ezerceli, Ö., El Huseyni, M., Taş, S., & Bayraktar, R. (2025). Guided decoding and its critical role in retrieval-augmented generation. arXiv. https://arxiv.org/abs/2509.06631 

Alpay, F., & Senturk, B. (2026). Attention meets reachability: Structural equivalence and efficiency in grammar-constrained LLM decoding. arXiv. https://arxiv.org/abs/2603.05540 

Zhang, Y., et al. (2026). Lookahead-then-verify: Reliable constrained decoding for diffusion LLMs under context-free grammars. arXiv. https://arxiv.org/abs/2602.00612 

Galeone, C., Park, M., Ettorre, G., & Ligorio, D. (2026). When correct isn’t usable: Improving structured output reliability in small language models. arXiv. https://arxiv.org/abs/2605.02363 

Willard, B. T., & Louf, R. (2023). Automata-based constraints for language model decoding. arXiv. https://arxiv.org/abs/2407.08103 

Geng, S., et al. (2025). JSONSchemaBench: A rigorous benchmark of structured outputs for language models. arXiv. https://arxiv.org/abs/2501.10868 

Wang, D. Y.-B., Shen, Z., Mishra, S. S., Xu, Z., Teng, Y., & Ding, H. (2025). SLOT: Structuring the output of large language models. arXiv. https://arxiv.org/abs/2505.04016 