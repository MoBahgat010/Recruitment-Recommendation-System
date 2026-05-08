## Required Workflow

The first steps to start the project are:

1. **Build embeddings**
   - Precompute embeddings before running large ranking jobs.
   - This keeps the hybrid matcher fast and reproducible.

2. **Rank candidates or explain matches**
   - Skill normalization is applied **on the fly** during matching.
   - The original data is never modified; normalization happens in memory only.

## Approach

The matcher follows a hybrid strategy:

- semantic similarity from local embeddings
- lexical overlap from text matching
- skill overlap using normalized skills
- experience fit against `minYears`
- optional location fit

The output is deterministic for the same input data and model setup.

## Scoring Formula

The ranking score combines multiple signals:

- must-have skill match
- nice-to-have skill match
- experience fit
- semantic similarity
- lexical overlap
- location fit

The score is explainable through a weighted reasons list, and each reason includes evidence from the candidate or job fields.

## Skill Normalization

Skill normalization is applied **on the fly** during matching—not saved to a separate file.

This design choice preserves the original data without modification. The normalization happens in memory during ranking and explain operations.

It supports:

- case-insensitive matching
- alias mapping such as:
  - `JS` -> `JavaScript`
  - `TS` -> `TypeScript`
  - `ReactJS` -> `React`
  - `Node` -> `Node.js`
- trimming whitespace
- deduplication

This keeps the matching stable even when the source data uses different spellings for the same skill.

**Note:** In real-world systems, skills would typically be normalized and stored in the database before indexing, ensuring consistency at the data layer. This project normalizes on the fly to keep the original candidates/jobs data unchanged.

## CLI Usage

### Build embeddings

```bash
python -m app.build_embeddings --out outputs/embeddings.npz
```

### Rank candidates for one job

```bash
python -m app.rank --job-id j-001 --top-k 10 --out outputs/j-001.json
```

### Explain one candidate

```bash
python -m app.explain --job-id j-001 --candidate-id c-002
```

### Run all jobs

```bash
python -m app.demo --out-dir outputs/
```

## Output Format

The ranked output includes:

- `jobId`
- `topK`
- `results`
- `meta`

Each result includes:

- `candidateId`
- `score`
- `matchedSkills`
- `missingMustHaveSkills`
- `missingNiceToHaveSkills`
- `reasons`
- `summary`
- `insights`

## Example Output

```json
{
  "jobId": "j-001",
  "topK": 10,
  "results": [
    {
      "candidateId": "c-002",
      "score": 0.87,
      "matchedSkills": ["React", "TypeScript", "React Query"],
      "missingMustHaveSkills": ["CSS"],
      "missingNiceToHaveSkills": ["Storybook"],
      "reasons": [
        { "type": "must_have_match", "evidence": "React, TypeScript", "weight": 0.50 },
        { "type": "nice_to_have_match", "evidence": "React Query", "weight": 0.15 },
        { "type": "experience_fit", "evidence": "5 years >= 3", "weight": 0.20 }
      ],
      "summary": "Strong fit for data-heavy React apps; excellent state + caching."
    }
  ],
  "meta": {
    "approach": "option-b-hybrid-v1",
    "generatedAt": "2026-02-08T00:00:00Z"
  }
}
```

## Trade-offs

- The hybrid approach is more expressive than a pure keyword baseline.
- It is still lightweight enough to run locally.
- Deterministic property keep the output stable and easy to inspect.
- Embedding quality depends on the chosen local model and available hardware.

## Future Improvements

- Upgrade to **BGE-M3 embedding model** for richer semantic representation across multiple embedding dimensions.
- Add **bge-reranker** on top of the embedding stage to refine candidate rankings using cross-encoder scoring. In addition that it aligns semantically with the embedding model producing more reliable results.
- Use a light-weight **LLM**, like Qwen3.5-0.8B, to generate richer, more contextual insights (strengths, skill gaps, next steps) instead of rule-based heuristics.

## Time Spent

Time spent: **4.5 hours**
