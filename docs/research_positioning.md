# Research Positioning

## Relationship to the person's field

This prototype is aligned with a background that combines software engineering systems, cloud/distributed systems, natural language processing, data visualization, and enterprise AI application development. The project focuses on a narrow but realistic problem in AI-assisted payment workflows: interpreting natural-language requests while respecting workflow state and control constraints.

The topic connects directly to experience in enterprise payment lifecycles, AI-driven automation, deterministic workflow behavior, slot extraction, guardrails, Java/SQL/JavaScript application engineering, full-stack development, and document or NLP-oriented AI systems.

## Practical relevance

Payment workflow assistants cannot rely only on surface-level natural-language intent. The same request can be safe, questionable, or unsafe depending on status, amount, recent bank-detail changes, and the type of operation being requested. For example, checking a payment status is low risk, while changing bank details or generating a payment file under the wrong status requires stronger controls.

This prototype isolates that practical issue into a reproducible research experiment. It does not attempt to build a broad enterprise product. Instead, it studies one implementation question: whether combining text features with workflow-state features and deterministic guardrails improves risk routing compared with simple keyword matching.

## Demonstration of technical implementation ability

The repository demonstrates the ability to translate a research idea into a working technical artifact by including:

- Synthetic data generation with explicit assumptions.
- A baseline method for comparison.
- An improved lightweight model.
- Deterministic guardrail logic.
- Reproducible experiment scripts.
- Evaluation metrics and visualization.
- Documentation of methodology, limitations, and future work.
- Unit tests for core behavior.

The design emphasizes reproducibility, interpretability, modular code, and a realistic connection between AI methods and enterprise workflow constraints. It is intentionally small enough to run on a laptop while still being more substantive than a simple demonstration.
