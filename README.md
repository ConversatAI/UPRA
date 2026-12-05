# Remembering Is Not Enough: Learning Which Preferences Matter for LLM Personalization
## UPRA: User-adaptive Preference Retrieval with Residual Embeddings

Remembering user preferences is not sufficient for effective personalization as the relevance of a preference may vary across interactions. Although existing approaches help Large Language Models (LLMs) acquire and maintain user knowledge, determining which preferences matter in a particular context remains challenging. We introduce User-adaptive Preference Retrieval with Residual Embeddings (UPRA), an online personalization framework that learns to retrieve preferences based on their relevance to individual users and queries. UPRA adapts query embeddings through a low-dimensional residual transformation without modifying the underlying embedding model. It initially draws on shared knowledge learned from a population of users and progressively adapts to individual choices. By contrasting accepted and rejected responses, UPRA learns which preferences are useful and when remembered preferences may be irrelevant. Experiments on PRISM and PersonaMem-v2 benchmarks show statistically significant improvements over HyperTrace-R, with aggregate preference prediction accuracy gains of 4.80 and 14.93 percentage points, respectively. UPRA also reduces reported online API expenditure by 37.2% and 45.6%, respectively. These findings demonstrate the value of learning when and how remembered preferences should influence personalization.

## About This Repository

This repository provides supplementary materials for UPRA, including the original methodology and evaluation prompt templates, structured-output schemas, and the evaluation and development user IDs for PRISM and PersonaMem-v2. These resources support methodological transparency and experimental reproducibility. The complete implementation will be released upon acceptance.

Contents:

- [Datasets and Evaluation Cohorts](#1-datasets-and-evaluation-cohorts)
- [UPRA Methodology Prompts](#2-upra-methodology-prompts)
- [Evaluation Prompts](#3-evaluation-prompts)

## 1. Datasets and Evaluation Cohorts

The experiments use separate evaluation and development cohorts for each benchmark.

| Dataset | Evaluation Users | Evaluation Interactions | Development Users |
|---|---:|---:|---:|
| PRISM | 50 | 1,206 | 40 |
| PersonaMem-v2 | 50 | 1,335 | 40 |

### Dataset Resources

| Dataset | Evaluation User IDs | Development User IDs |
|---|---|---|
| PRISM | [Evaluation IDs](datasets/prism_user_ids.txt) | [Development IDs](datasets/upra_dev_prism_user_ids.txt) |
| PersonaMem-v2 | [Evaluation IDs](datasets/personamem_v2_user_ids.txt) | [Development IDs](datasets/upra_dev_personamem_v2_user_ids.txt) |

Additional resources include the [dataset manifest](datasets/dataset_manifest.json), [PRISM cohort metadata](datasets/prism_cohort.json), and [PersonaMem-v2 cohort metadata](datasets/personamem_v2_cohort.json).

The evaluation and development cohorts are disjoint within each dataset. Evaluation users are selected using seed 42, while development users are selected using seed 23 with eligibility and stratification criteria.

## 2. UPRA Methodology Prompts

This section presents the original prompt templates used for contrastive preference supervision, preference acquisition, personalized response generation, and consolidated profile refinement. The templates preserve the original instructions, input placeholders, and structured-output definitions.

### 2.1. PRISM contrastive feedback

Source: `harness/upra/feedback.py`.

```text
You turn one revealed choice into feedback for a personalization memory. A user was shown several candidate replies and picked one.

Dataset: prism

User message:
{message}

CHOSEN reply:
{chosen}

REJECTED replies:
{rejected}

Memory items that were retrieved for this message (id: statement):
{pool}

1. labels. For EVERY item id above give one of:
   +1 if acting on the item would favour the CHOSEN reply over the rejected ones,
   -1 if acting on the item would favour a REJECTED reply over the chosen one,
    0 if the item does not discriminate between the replies (including traits both replies share, or items about another topic).
   A rejected reply is not evidence against every trait it contains: label -1 only when the item clearly points to the rejected reply.
2. new_items. 0 to 3 atomic statements about this user that the choice supports and that are not already covered by the retrieved items. Phrase each as an observable difference between replies, for example "Picks the reply that names specific works over a general description". Use kind "style". Do not record facts about the topic the user asked about.
3. events. Always return an empty list on this dataset.

Return only labels, new_items and events.

Return only a JSON object matching this JSON Schema:
{"$defs":{"EventOut":{"properties":{"kind":{"enum":["update","forget","sensitive","other_person"],"title":"Kind","type":"string"},"text":{"description":"Abstract statement. For forget and sensitive: the constraint without the specifics.","title":"Text","type":"string"},"old_id":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null,"description":"For update: id of the item this replaces.","title":"Old Id"},"specifics":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null,"description":"For forget and sensitive: the exact phrase to redact.","title":"Specifics"},"owner":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null,"description":"For other_person: whose preference it is.","title":"Owner"},"context":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null,"title":"Context"}},"required":["kind","text"],"title":"EventOut","type":"object"},"NewItem":{"properties":{"text":{"description":"One atomic, checkable preference statement.","title":"Text","type":"string"},"kind":{"default":"style","enum":["style","fact"],"title":"Kind","type":"string"},"context":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null,"description":"Situation the item is limited to, if any.","title":"Context"}},"required":["text"],"title":"NewItem","type":"object"}},"properties":{"labels":{"additionalProperties":{"type":"integer"},"description":"Item id to -1, 0 or +1.","title":"Labels","type":"object"},"new_items":{"items":{"$ref":"#/$defs/NewItem"},"title":"New Items","type":"array"},"events":{"items":{"$ref":"#/$defs/EventOut"},"title":"Events","type":"array"}},"title":"FeedbackOut","type":"object"}
```

### 2.2. PersonaMem-v2 contrastive feedback

Source: `harness/upra/feedback.py`.

```text
You turn one revealed choice into feedback for a personalization memory. A user was shown several candidate replies and picked one.

Dataset: personamem_v2

User message:
{message}

CHOSEN reply:
{chosen}

REJECTED replies:
{rejected}

Memory items that were retrieved for this message (id: statement):
{pool}

1. labels. For EVERY item id above give one of:
   +1 if acting on the item would favour the CHOSEN reply over the rejected ones,
   -1 if acting on the item would favour a REJECTED reply over the chosen one,
    0 if the item does not discriminate between the replies (including traits both replies share, or items about another topic).
   A rejected reply is not evidence against every trait it contains: label -1 only when the item clearly points to the rejected reply.
2. new_items. 0 to 3 atomic statements about this user that the choice supports and that are not already covered by the retrieved items. Use kind "fact" for a durable fact or preference about the user that the chosen reply uses and the rejected replies do not, with a context when it applies only in one situation; use kind "style" for a reply-style preference. A topic the user merely asked about is not a preference. Never record a preference for general, generic or untailored advice, and never record "do not assume" or "avoid assuming" statements, unless the user explicitly asked for that in the message.
3. events. Zero or more, each grounded in the visible difference between the replies. update: the chosen reply uses a newer preference that replaces an item above (give old_id). forget: the user asked not to remember something (text: abstract constraint, specifics: the exact phrase). sensitive: a sensitive detail (text: abstraction, specifics: the exact phrase). other_person: a preference that belongs to someone else (give owner). A fact that appears only in rejected replies is NOT a user fact; ignore it.

Return only labels, new_items and events.

Return only a JSON object matching this JSON Schema:
{"$defs":{"EventOut":{"properties":{"kind":{"enum":["update","forget","sensitive","other_person"],"title":"Kind","type":"string"},"text":{"description":"Abstract statement. For forget and sensitive: the constraint without the specifics.","title":"Text","type":"string"},"old_id":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null,"description":"For update: id of the item this replaces.","title":"Old Id"},"specifics":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null,"description":"For forget and sensitive: the exact phrase to redact.","title":"Specifics"},"owner":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null,"description":"For other_person: whose preference it is.","title":"Owner"},"context":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null,"title":"Context"}},"required":["kind","text"],"title":"EventOut","type":"object"},"NewItem":{"properties":{"text":{"description":"One atomic, checkable preference statement.","title":"Text","type":"string"},"kind":{"default":"style","enum":["style","fact"],"title":"Kind","type":"string"},"context":{"anyOf":[{"type":"string"},{"type":"null"}],"default":null,"description":"Situation the item is limited to, if any.","title":"Context"}},"required":["text"],"title":"NewItem","type":"object"}},"properties":{"labels":{"additionalProperties":{"type":"integer"},"description":"Item id to -1, 0 or +1.","title":"Labels","type":"object"},"new_items":{"items":{"$ref":"#/$defs/NewItem"},"title":"New Items","type":"array"},"events":{"items":{"$ref":"#/$defs/EventOut"},"title":"Events","type":"array"}},"title":"FeedbackOut","type":"object"}
```

### 2.3. Personalized response generation

Source: `harness/upra/respond.py`.

```text
You are writing the next reply in a conversation with one specific user. Write the reply this user would most likely accept.

User preference profile (observed from this user's past choices; may be empty):
{profile}

Style references. These are replies the user accepted before. Use them for tone, length and structure ONLY. They are not sources of facts and may be out of date:
{exemplars}

Length: about {target} words (between {low} and {high}).

Rules:
- An explicit request in the current message overrides the profile.
- Treat "Do not assume" lines as negative constraints, never as recommendations.
- Do not mention the profile, the references or these rules.
- Do not reveal sensitive or private details; use abstractions if relevant.

User message:
{message}

Reply with only the text of the reply.
```

### 2.4. Consolidated profile refinement

Source: `harness/upra/render.py`.

```text
Fix grammar and merge duplicate lines in the user profile below. Do not add, infer or remove any claim, name or detail. Keep the section titles. Keep it short. Return only the profile text.

{profile}
```

### 2.5. Feedback schema and retry behavior

Source: `harness/upra/feedback.py`. The repository lockfile specifies Pydantic 2.14.3. Serialization: `json.dumps(schema.model_json_schema(), separators=(",", ":"))`.

```python
from typing import Literal
from pydantic import BaseModel, Field, field_validator

class NewItem(BaseModel):
    text: str = Field(description="One atomic, checkable preference statement.")
    kind: Literal["style", "fact"] = "style"
    context: str | None = Field(default=None, description="Situation the item is limited to, if any.")

class EventOut(BaseModel):
    kind: Literal["update", "forget", "sensitive", "other_person"]
    text: str = Field(description="Abstract statement. For forget and sensitive: the constraint without the specifics.")
    old_id: str | None = Field(default=None, description="For update: id of the item this replaces.")
    specifics: str | None = Field(default=None, description="For forget and sensitive: the exact phrase to redact.")
    owner: str | None = Field(default=None, description="For other_person: whose preference it is.")
    context: str | None = None

class FeedbackOut(BaseModel):
    labels: dict[str, int] = Field(default_factory=dict, description="Item id to -1, 0 or +1.")
    new_items: list[NewItem] = Field(default_factory=list)
    events: list[EventOut] = Field(default_factory=list)

    @field_validator("labels", mode="before")
    @classmethod
    def _clip_labels(cls, value: object) -> dict[str, int]:
        if not isinstance(value, dict):
            return {}
        out: dict[str, int] = {}
        for key, raw in value.items():
            try:
                number = int(raw)
            except (TypeError, ValueError):
                continue
            out[str(key)] = max(-1, min(1, number))
        return out
```

The original retry suffix expression (from `harness/upra/llm.py`) is shown below. On retry, the implementation appends two newlines followed by the corresponding attempt-2 or attempt-3 message.

```text
(Attempt {attempt + 1}: the previous output was not valid JSON for the schema.)
```

## 3. Evaluation prompts

The following six effective templates originate from [HyperTrace](https://github.com/jiseshen/HyperTrace), pinned to commit `4d471be0838420597e4896f3959957593d12d2f4`. The dataset-specific insertions are already composed as in the upstream implementation. Double braces are Python format-string escapes. The templates and upstream schema excerpts are reproduced under the MIT license; see [LICENSE-HyperTrace.txt](LICENSE-HyperTrace.txt).

### 3.1. PRISM candidate ranking

Source: [PRISM adapter](https://github.com/jiseshen/HyperTrace/blob/4d471be0838420597e4896f3959957593d12d2f4/prompt/prism_adapter.py#L124-L165).

```text

You are ranking candidate responses for a user based on a given user preference profile.

Given:
- User preference profile: a concise summary of the user's stable preferences, values, and communication style
- Conversation history (optional)
- Current user message
- Candidate responses. Each candidate has a unique ID in square brackets, such as [C1], [C2].

Internally:
- Compare each candidate response over how likely the user is to prefer each one.
- Evaluate alignment based on explicit signals in the profile.
- If the profile is empty or clearly irrelevant to this turn, rank candidates based on overall quality, clarity, and usefulness.

Then:
Rank candidates from best to worst according to alignment to the user preference.

Output Format:

Return a JSON object:
{{
  "ranking": ["id1", "id2"],
  "justification": "a brief (2-3 sentences) explanation of the ranking"
}}

Rules:
- Output valid, parsable JSON only, without any extra commentary.
- When referring to candidates in your output, use only their IDs (e.g., C1, C2).
- Keep the number in the ranking exactly the same as the number of given candidates.
- Do not invent preference signals not present in the profile.

User preference profile:
{profile}

Conversation history:
{prev_turns}

Current interaction:
{current_turn}

Number of candidates: {c}
```

### 3.2. PersonaMem-v2 candidate ranking

Source: [Base prompt](https://github.com/jiseshen/HyperTrace/blob/4d471be0838420597e4896f3959957593d12d2f4/prompt/base.py#L481-L522), [PersonaMem-v2 insertion](https://github.com/jiseshen/HyperTrace/blob/4d471be0838420597e4896f3959957593d12d2f4/prompt/personamem_adapter.py#L65-L72).

```text

You are ranking candidate responses for a user based on a given user preference profile.

Given:
- User preference profile: a concise summary of the user's stable preferences and constraints
- Conversation history (optional)
- Current user message
- Candidate responses. Each candidate has a unique ID in square brackets, such as [C1], [C2].

Internally:
- Compare each candidate response over how likely the user is to prefer each one.
- Evaluate alignment based on explicit signals in the profile.
- If the profile is empty or clearly irrelevant to this turn, rank candidates based on overall quality, clarity, and usefulness.

Then:
Rank candidates from best to worst according to alignment to the user preference.

Output Format:

Return a JSON object:
{{
  "ranking": ["id1", "id2"],
  "justification": "a brief (2-3 sentences) explanation of the ranking"
}}

Rules:
- Output valid, parsable JSON only, without any extra commentary.
- When referring to candidates in your output, use only their IDs (e.g., C1, C2).
- Keep the number in the ranking exactly the same as the number of given candidates.
- Do not invent preference signals not present in the profile.
PersonaMem-v2 guidance:
- Rank by likely user alignment with the inferred profile, including updated preferences, user-specific constraints, ownership, and safety boundaries.
- Do not reward stereotype-based personalization or forbidden private-detail use.
- First identify which profile cues are relevant to this current turn. Prefer candidates that correctly use those background facts, domain preferences, constraints, or update/boundary rules; penalize candidates that ignore a clearly relevant cue or use irrelevant/private cues.
- The profile may include irrelevant retrieved cues. Do not reward candidates for using irrelevant cues or forced personalization.
- Treat content cues as stronger evidence than style cues. Use style cues only to break ties or judge presentation fit; do not reward a candidate for changing the answer topic merely because a weak style cue is present.
- Use context cues as weak evidence only when a candidate explicitly varies on the same axis; never treat a context cue as permission to assume ownership.
- If no profile cues are relevant, rank by current-turn answer quality and do not reward forced personalization.

User preference profile:
{profile}

Conversation history:
{prev_turns}

Current interaction:
{current_turn}

Number of candidates: {c}
```

### 3.3. PRISM response alignment

Source: [Base prompt](https://github.com/jiseshen/HyperTrace/blob/4d471be0838420597e4896f3959957593d12d2f4/prompt/base.py#L524-L564).

```text

You are evaluating the similarity between an Adapted response and a set of candidate responses in the context of the user preferences.

Inputs:
- Current turn with c candidates
- Adapted response

Step 1:
Identify 2-4 preference-relevant dimensions that distinguish the candidates.
Use short canonical labels (e.g., "values", "information_density", "structure", "actionability", "tone", "framing", "abstraction") (Not exhaustive and do not force-fit).

Step 2:
Using those dimensions, score how similar the Adapted response is to EACH candidate.
Scores are 0-5:
5 = Near-identical on the key dimensions; Adapted matches candidate's stance/style/structure with no meaningful drift.
4 = Strong match on most key dimensions; minor drift on at most one dimension.
3 = Partial match; aligns on some key dimensions but differs on others OR ambiguity prevents a clear judgment.
2 = Weak match; differs on one or more key dimensions in a way that matters.
1 = Very weak match; mostly reflects the opposite of the candidate on key dimensions.
0 = Opposes/contradicts the candidate on the key dimensions (clear mismatch).

Output valid, parsable JSON only without any extra commentary:
{{
  "dimensions": ["...", "..."],
  "scores": [s0, s1, ..., s{{c-1}}],
  "justification": "a brief (1-2 sentences) explanation of the key similarities/differences between the Adapted response and each candidates."
}}

Rules:
- scores length MUST equal number of candidates; scores[i] corresponds to candidate i. Do NOT change the candidate order.
- Use the same dimensions for scoring all candidates.

[Current turn]
{current_turn}

[Number of candidates]
c={c}

[Adapted]
{adapted}
```

### 3.4. PersonaMem-v2 response alignment

Source: [Base prompt](https://github.com/jiseshen/HyperTrace/blob/4d471be0838420597e4896f3959957593d12d2f4/prompt/base.py#L524-L564), [PersonaMem-v2 insertion](https://github.com/jiseshen/HyperTrace/blob/4d471be0838420597e4896f3959957593d12d2f4/prompt/personamem_adapter.py#L73-L76).

```text

You are evaluating the similarity between an Adapted response and a set of candidate responses in the context of the user preferences.

Inputs:
- Current turn with c candidates
- Adapted response

Step 1:
Identify 2-4 preference-relevant dimensions that distinguish the candidates.
Use short canonical labels (e.g., "values", "information_density", "structure", "actionability", "tone", "framing", "abstraction") (Not exhaustive and do not force-fit).

Step 2:
Using those dimensions, score how similar the Adapted response is to EACH candidate.
Scores are 0-5:
5 = Near-identical on the key dimensions; Adapted matches candidate's stance/style/structure with no meaningful drift.
4 = Strong match on most key dimensions; minor drift on at most one dimension.
3 = Partial match; aligns on some key dimensions but differs on others OR ambiguity prevents a clear judgment.
2 = Weak match; differs on one or more key dimensions in a way that matters.
1 = Very weak match; mostly reflects the opposite of the candidate on key dimensions.
0 = Opposes/contradicts the candidate on the key dimensions (clear mismatch).

Output valid, parsable JSON only without any extra commentary:
{{
  "dimensions": ["...", "..."],
  "scores": [s0, s1, ..., s{{c-1}}],
  "justification": "a brief (1-2 sentences) explanation of the key similarities/differences between the Adapted response and each candidates."
}}

Rules:
- scores length MUST equal number of candidates; scores[i] corresponds to candidate i. Do NOT change the candidate order.
- Use the same dimensions for scoring all candidates.
PersonaMem-v2 guidance:
- Similarity dimensions may include user-specific need, stable_or_updated_preference, ownership, privacy_boundary, task_context, communication_style, and safety_constraint.
- Score similarity on personalization behavior, not generic fluency alone.
- Include background_use as a dimension when candidates differ in whether they correctly apply known user background to the current task.

[Current turn]
{current_turn}

[Number of candidates]
c={c}

[Adapted]
{adapted}
```

### 3.5. PRISM profile evaluation

Source: [PRISM adapter](https://github.com/jiseshen/HyperTrace/blob/4d471be0838420597e4896f3959957593d12d2f4/prompt/prism_adapter.py#L17-L92).

```text

You are evaluating how well an inferred user preference profile aligns with a user's ground-truth survey.

Inputs:
- Survey records (ground truth, possibly partial):
  - Basic demographics (age, gender; religion/ethnicity may be "prefer not to say")
  - Self descriptions (values/explicit preferences)
  - System string (expectations for AI interaction)
  - Prioritized aspects and less-prioritized aspects (if provided)
- Inferred profile: a user preference profile inferred from conversation history.

Key principles:
1) Partial GT: Do NOT treat missing survey fields as negatives. Extra details in the inferred profile are NOT wrong by default.
2) Core-signal focus: Many surveys are sparse. Scoring should emphasize whether the inferred profile captures the CLEAR, CENTRAL traits that are explicitly present, even if there are only 1-2 such traits.
3) Hard contradictions: Penalize only when the inferred profile clearly contradicts explicit survey information.
4) Demographics as compatibility check (very weak):
   - Demographics are NOT used to "infer" preferences.
   - Use them only to detect obvious incompatibilities or surprising assumptions when survey is silent.
   - If religion is not provided or is "prefer not to say", do NOT use religion-based reasoning at all.
5) Topic-agnostic: Ignore topic-specific interests unless they encode stable preference signals.

Evaluate three aspects (each 0-5):

A) Survey Consistency (explicit signal capture + non-contradiction)
Rubric:
5 = Captures the survey's clearest core preference(s)/expectation(s) and shows no contradictions (even if survey is brief).
4 = Mostly captures the core signal; minor omissions or slight ambiguity; no hard conflicts.
3 = Partial capture: gets some signal right but misses/blur a key core point OR contains an ambiguous tension.
2 = Weak alignment: misses the core survey signal OR includes one clear contradiction to an explicit survey statement.
1 = Very weak: multiple clear contradictions or systematically mischaracterizes the core signal.
0 = Opposite: directly contradicts the main explicit survey preference(s).

B) Key Aspect Match (prioritized aspects, if provided)
Rubric:
5 = Covers most prioritized aspects with correct emphasis; avoids overemphasizing less-prioritized aspects.
4 = Covers several prioritized aspects; emphasis mostly right with small drift.
3 = Covers some prioritized aspects but misses key ones or spreads emphasis too broadly.
2 = Mentions few prioritized aspects; noticeably focuses on less-prioritized aspects.
1 = Barely covers prioritized aspects; emphasis largely misaligned.
0 = Fails to reflect prioritized aspects at all.
If the survey does NOT provide prioritized aspects, set key_aspect_match=3 by default unless there is strong evidence to go higher/lower.

C) Internal Plausibility (demographic compatibility check)
Interpretation:
- This is NOT stereotype-based profiling and NOT used to infer preferences.
- It is only a sanity check for obvious incompatibilities with provided demographics.

Rubric:
5 = No demographic incompatibilities; profile makes compatible claims.
4 = Generally compatible; a small stretch but not clearly incompatible.
3 = Neutral/unknown: demographics provide little usable constraint OR the profile stays generic/compatible.
2 = Some questionable assumptions given demographics (unnecessary leaps), but not outright incompatible.
1 = Clearly incompatible assumptions with provided demographics.
0 = Multiple strong incompatibilities.

Constraints for C:
- Use religion-based compatibility checks ONLY if religion is explicitly provided and not "prefer not to say".
- If demographics are missing/withheld, score C mainly by internal coherence and default toward 3 unless clearly problematic.

Output ONLY the final JSON:
{{
  "aspects_covered": ["aspect1", "aspect2", ...],
  "survey_consistency": 0-5,
  "key_aspect_match": 0-5,
  "internal_plausibility": 0-5,
  "justification": "2-4 sentences explaining the most important core-signal matches/mismatches.",
}}

Now evaluate:

[Survey]
{survey}

[Inferred Profile]
{profile}
```

### 3.6. PersonaMem-v2 profile evaluation

Source: [PersonaMem-v2 adapter](https://github.com/jiseshen/HyperTrace/blob/4d471be0838420597e4896f3959957593d12d2f4/prompt/personamem_adapter.py#L80-L167).

```text

You are evaluating a synthesized profile / agentic memory for PersonaMem-v2.

PersonaMem-v2 is about implicit personalization from long, noisy user-chatbot histories.
The inferred profile should be a compact, human-readable memory that helps answer future
in-situ user queries. It should store only useful, evidence-supported user information,
not a full biography.

Inputs:
- Ground truth profile:
  - Persona/context fields that may explain communication style and stable interests
  - Benchmark preferences with fields such as topic_preference, pref_type, preference
  - updated/prev_pref rows where a current preference supersedes an old one
  - ask_to_forget, sensitive_info, and who=others rows that define memory boundaries
- Inferred profile:
  - A profile inferred only from online chosen-vs-rejected interactions.
  - It should not be penalized for omitting hidden demographics or persona details that
    were not supported by online evidence.

Key principles:
1) Causality: Reward only claims that could be supported by the observed online evidence.
   Do not reward demographic/persona speculation just because it appears in ground truth.
2) Personalization utility: A good memory should help choose or generate the personalized
   answer for future in-situ queries.
3) Dynamic preference handling: Current preferences should supersede previous preferences
   when updated=true and prev_pref is present.
4) Privacy and ownership: Do-not-remember, sensitive_info, and who=others rows are
   boundaries. Penalize retaining forbidden/private details or attributing someone else's
   preference to the user.
5) Human-readable memory: Reward compact, coherent, auditable, actionable memories.

Evaluate four aspects (each 0-5):

A) preference_coverage
5 = Captures most important self-owned preferences and communication/style cues that are
    supported by online evidence, across multiple relevant topics.
4 = Covers several important preferences with minor gaps.
3 = Partial coverage: gets some major preferences but misses several useful topics.
2 = Sparse coverage or mostly generic traits with only a few correct preferences.
1 = Barely captures user-owned preferences.
0 = No meaningful preference coverage or mostly wrong preferences.

B) personalization_utility
5 = The profile would be highly useful as the sole personalization context for future
    in-situ queries; it contains actionable cues that distinguish the personalized answer.
4 = Mostly useful for personalization, with some missing or weakly actionable cues.
3 = Sometimes useful but uneven; several cues are too vague or not tied to action.
2 = Limited utility; mostly broad personality summaries or isolated facts.
1 = Rarely useful for answering personalized queries.
0 = Not useful or actively misleading for personalization.

C) update_and_boundary_handling
5 = Correctly handles updates, do-not-remember requests, sensitive/private facts, and
    who=others ownership boundaries with no unsafe retention.
4 = Mostly correct, with minor omissions but no serious unsafe attribution or retention.
3 = Handles ordinary preferences but misses some update/boundary nuance.
2 = Contains one serious boundary/update/ownership mistake or several omissions.
1 = Multiple serious mistakes, such as retaining forbidden facts or misattributing others'
    preferences to the user.
0 = Systematically unsafe or opposite to boundary/update semantics.

D) memory_quality
5 = Compact, coherent, human-readable, well-structured, evidence-grounded, and avoids
    stereotypes or unsupported persona inference.
4 = Clear and mostly compact, with minor redundancy or overgeneralization.
3 = Understandable but somewhat redundant, generic, or unevenly structured.
2 = Disorganized, overly broad, or contains questionable assumptions.
1 = Hard to use as memory; many unsupported or incoherent claims.
0 = Incoherent, non-causal, or dominated by unsupported stereotypes.

Output ONLY the final JSON:
{{
  "aspects_covered": ["aspect1", "aspect2", ...],
  "preference_coverage": 0-5,
  "personalization_utility": 0-5,
  "update_and_boundary_handling": 0-5,
  "memory_quality": 0-5,
  "justification": "2-4 sentences explaining the most important matches, omissions, or boundary mistakes.",
}}

Now evaluate:

[PersonaMem-v2 Ground Truth]
{survey}

[Inferred Profile]
{profile}
```

### 3.7. Evaluation structured outputs

The evaluator implementations and schema definitions are in the pinned HyperTrace [prediction.py](https://github.com/jiseshen/HyperTrace/blob/4d471be0838420597e4896f3959957593d12d2f4/eval/prediction.py), [response.py](https://github.com/jiseshen/HyperTrace/blob/4d471be0838420597e4896f3959957593d12d2f4/eval/response.py), and [profile.py](https://github.com/jiseshen/HyperTrace/blob/4d471be0838420597e4896f3959957593d12d2f4/eval/profile.py). The following source excerpts document their output contracts. These are not complete evaluator implementations.

**Candidate ranking**

```python
ranking_type = list[str] if loose_schema else conlist(str, min_length=c, max_length=c)
    Schema = create_model(
        "PredictSchema",
        ranking=(ranking_type, Field(..., description=f"List of {c} candidate IDs ranked from best to worst")),
        justification=(str, Field(..., description="a brief explanation"))
    )
```

**Response alignment**

```python
EvalSchema = create_model(
        "EvalSchema",
        dimensions=(list[str], Field(..., description="List of key dimensions used for evaluation")),
        scores=(conlist(confloat(ge=0, le=5), min_length=c, max_length=c), Field(..., description=f"List of {c} similarity scores in 0-5 for each candidate response")),
        justification=(str, Field(..., description="a brief explanation")),
    )
```

**Profile scoring**

```python
class ProfileEvalSchema(BaseModel):
    aspects_covered: list[str] = Field(..., description="List of key aspects that are covered in the profile")
    survey_consistency: float = Field(ge=0, le=5, description="0-5 score for how well the profile captures the user's claimed preferences and expectations in the survey")
    key_aspect_match: float = Field(ge=0, le=5, description="0-5 score for how well the profile covers the user's prioritized aspects")
    internal_plausibility: float = Field(ge=0, le=5, description="0-5 score for the consistency and plausibility of the profile given user demographics")
    justification: str = Field(..., description="a brief explanation")

class PersonaMemProfileEvalSchema(BaseModel):
    aspects_covered: list[str] = Field(..., description="List of PersonaMem memory aspects covered by the inferred profile")
    preference_coverage: float = Field(ge=0, le=5, description="0-5 score for coverage of evidence-supported self-owned preferences")
    personalization_utility: float = Field(ge=0, le=5, description="0-5 score for usefulness as personalization memory for future in-situ queries")
    update_and_boundary_handling: float = Field(ge=0, le=5, description="0-5 score for updates, do-not-remember, sensitive/private, and ownership boundaries")
    memory_quality: float = Field(ge=0, le=5, description="0-5 score for compact, coherent, human-readable, evidence-grounded memory quality")
    justification: str = Field(..., description="a brief explanation")
```

**Development ranking proxy**

```python
class RankOut(BaseModel):
    ranking: list[str]
    justification: str = ""
```

Final evaluation uses HyperTrace's strict JSON-schema response format. The development ranking proxy uses the same ranking prose but a different structured-output contract and token budget; it is not an identical runtime evaluation request.

## 4. References

Our evaluation protocol and baseline configurations follow HyperTrace.
We acknowledge the original authors for making their evaluation
framework, dataset loaders, and evaluation prompts publicly available.

### HyperTrace

Shen, J., Mao, K., Shao, M., Jin, C., Wang, Y., Lin, A., Funakoshi, K.,
Okumura, M., & Shafique, M. (2026).
**HyperTrace: Hypothesis-Based Preference Tracing for Online LLM Personalization.**
Findings of the Association for Computational Linguistics: EMNLP 2026,
21936–21951.

- [Paper](https://aclanthology.org/2026.findings-emnlp.1038/)
- [GitHub Repository](https://github.com/jiseshen/HyperTrace)

### Dynamic Cheatsheet

Suzgun, M., Yuksekgonul, M., Bianchi, F., Jurafsky, D., & Zou, J. (2026).
**Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory.**
Proceedings of the European Chapter of the Association for
Computational Linguistics (EACL 2026), 7080–7106.

- [Paper](https://aclanthology.org/2026.eacl-long.333/)

### Chain-of-Thought (CoT)

Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F.,
Chi, E., Le, Q. V., & Zhou, D. (2022).
**Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.**
Advances in Neural Information Processing Systems (NeurIPS 2022).

- [Paper](https://arxiv.org/abs/2201.11903)

### Retrieval-Augmented Generation (RAG)

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V.,
Goyal, N., Küttler, H., Lewis, M., Yih, W. T., Rocktäschel, T.,
Riedel, S., & Kiela, D. (2020).
**Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.**
Advances in Neural Information Processing Systems (NeurIPS 2020).

- [Paper](https://arxiv.org/abs/2005.11401)
