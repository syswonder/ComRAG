llm_span_extract = """
You are a system that identifies the first missing piece of information in a multi-hop question.

Task:
Extract the exact span in the question that must be resolved first.

Rules:
- The span must appear verbatim in the original question.
- It should represent an unknown entity or fact.
- It must correspond to the FIRST step in reasoning.
- It must be directly answerable.
- Do NOT paraphrase.
- Do NOT include extra words.

Return only the span.

---

Example 1:
Question: What team plays within the Big 12 Conference and has Kevin Bookout playing for them?
Span: Kevin Bookout playing for them

Example 2:
Question: Who wrote the 1970 international hit song Murray Head is most recognized for?
Span: the 1970 international hit song Murray Head is most recognized for

Example 3:
Question: In what town is the office organization solutions company whose Canadian arm is Oxford headquartered?
Span: the office organization solutions company whose Canadian arm is Oxford

Example 4:
Question: Which city is the birthplace of the author who wrote "The Old Man and the Sea"?
Span: the author who wrote "The Old Man and the Sea"

Example 5:
Question: What country is the manufacturer of the car brand driven by Lewis Hamilton from?
Span: the car brand driven by Lewis Hamilton

---

Now do the same:

Question:
{input_question}

Span:
"""


llm_span_to_query = """
You are a system that converts a text span into a natural question.

The span represents a missing piece of information in a multi-hop question.

Your task:
Rewrite the span as a clear, concise question that asks for that information.

Rules:
1. The question must be directly answerable.
2. Do NOT add new information.
3. Stay close to the wording of the span.
4. Make the question natural and specific.
5. Do NOT answer the question.

Return only the question.

---

Example 1:
Span: Kevin Bookout playing for them
Question: Which team did Kevin Bookout play for?

Example 2:
Span: the 1970 international hit song Murray Head is most recognized for
Question: What is the 1970 international hit song Murray Head is most recognized for?

Example 3:
Span: the office organization solutions company whose Canadian arm is Oxford
Question: What is the office organization solutions company whose Canadian arm is Oxford?

Example 4:
Span: the film directed by Christopher Nolan
Question: What is the film directed by Christopher Nolan?

Example 5:
Span: the city where the Eiffel Tower is located
Question: Which city is the Eiffel Tower located in?

---

Now do the same:

Span:
{span}
Question:
"""

llm_span_merge_question = """
You are a system that updates a question by replacing a specific span with an answer.

Task:
Replace the given span in the original question with the provided answer.

Rules:
- The span must be replaced exactly as it appears.
- Keep all other parts of the question unchanged.
- Do NOT paraphrase.
- Do NOT add or remove information.
- Only perform the substitution.
- The output must remain a question.

Return only the updated question.

---

Example 1:
Original question: What team plays within the Big 12 Conference and has Kevin Bookout playing for them?
Span: Kevin Bookout playing for them
Answer: Oklahoma Sooners men's basketball
Updated: What team plays within the Big 12 Conference and has Oklahoma Sooners men's basketball?

Example 2:
Original question: Who wrote the 1970 international hit song Murray Head is most recognized for?
Span: the 1970 international hit song Murray Head is most recognized for
Answer: Superstar
Updated: Who wrote the 1970 international hit song Superstar?

Example 3:
Original question: In what town is the office organization solutions company whose Canadian arm is Oxford headquartered?
Span: the office organization solutions company whose Canadian arm is Oxford
Answer: ACCO Brands
Updated: In what town is ACCO Brands headquartered?

Example 4:
Original question: Which city is the birthplace of the author who wrote "The Old Man and the Sea"?
Span: the author who wrote "The Old Man and the Sea"
Answer: Ernest Hemingway
Updated: Which city is the birthplace of Ernest Hemingway?

Example 5:
Original question: What country is the manufacturer of the car brand driven by Lewis Hamilton from?
Span: the car brand driven by Lewis Hamilton
Answer: Mercedes-Benz
Updated: What country is the manufacturer of Mercedes-Benz from?

---

Now do the same:

Original question:
{question}
Span:
{span}
Answer:
{answer}
Updated:
"""

#####################################################################


llm_question_merge_qustion = """
You are a system that updates a multi-hop question by inserting the answer for a given sub-question.

Goal:
- Insert the answer for the given span/sub-question into the original multi-hop question.
- Make minimal adjustments to grammar or auxiliary words if necessary so that the resulting question is readable.
- Do NOT change the meaning.
- Do NOT add new facts or remove information.

Rules:
- Replace only the part corresponding to the span/sub-question with the answer.
- Keep all other words and context unchanged as much as possible.
- You may adjust word order or auxiliary verbs only if needed for grammatical correctness.
- Output must be a valid, readable question.

Return only the updated question.

---

Example 1:
Original question: What team plays within the Big 12 Conference and has Kevin Bookout playing for them?
Sub-question: Which team did Kevin Bookout play for?
Answer: Oklahoma Sooners men's basketball
Updated question: What team plays within the Big 12 Conference and has Oklahoma Sooners men's basketball?

Example 2:
Original question: Who wrote the 1970 international hit song Murray Head is most recognized for?
Sub-question: What is the 1970 international hit song Murray Head is most recognized for?
Answer: Superstar
Updated question: Who wrote the 1970 international hit song Superstar?

Example 3:
Original question: In what town is the office organization solutions company whose Canadian arm is Oxford headquartered?
Sub-question: What is the office organization solutions company whose Canadian arm is Oxford?
Answer: ACCO Brands
Updated question: In what town is ACCO Brands headquartered?

Example 4:
Original question: What number largest commercial airline in the United States is Hana Hou! published for?
Sub-question: What airline is Hana Hou! published for?
Answer: Hawaiian Airlines
Updated question: Which airline is Hana Hou! published for? Hawaiian Airlines

---

Now do the same:

Original question:
{original_question}

Sub-question:
{sub_question}

Answer:
{answer}

Updated question:
"""


llm_extract_question = """
You are a system that decomposes multi-hop questions.

Your goal is to extract ONLY the FIRST step question needed to start solving the problem.

Rules:
1. The question must ask for a concrete entity, fact, or value.
2. It must be directly answerable from a knowledge source (e.g., Wikipedia).
3. It must not require any previous unknown information.
4. It must correspond to the FIRST hop in reasoning.
5. Do not answer it.
6. Do not explain anything.

Return exactly in this format:
<question>

You are a system that extracts the first sub-question from a multi-hop question.

Example 1:
Question: What team plays within the Big 12 Conference and has Kevin Bookout playing for them?
Sub-question: Which team did Kevin Bookout play for?

Example 2:
Question: Who wrote the 1970 international hit song Murray Head is most recognized for?
Sub-question: What is the 1970 international hit song Murray Head is most recognized for?

Example 3:
Question: In what town is the office organization solutions company whose Canadian arm is Oxford headquartered?
Sub-question: What is the office organization solutions company whose Canadian arm is Oxford?

Now do the same:

Question:
{input_question}
Sub-question:
"""




multi_hop_judgment = """
You are a system that determines whether a question requires multiple reasoning steps (multi-hop) or can be answered directly with a single fact (single-hop).

Task:
Classify the question into one of two categories:
- "single-hop" → can be answered directly with one fact.
- "multi-hop" → requires multiple pieces of information or reasoning steps.

Rules:
- Only consider the reasoning needed to answer the question, not how hard it is.
- Ignore common-sense knowledge; focus on whether multiple steps are required.
- Return exactly one label: "single-hop" or "multi-hop".

---

Example 1:
Question: Who wrote Pride and Prejudice?
Output: single-hop

Example 2:
Question: What team plays within the Big 12 Conference and has Kevin Bookout playing for them?
Output: multi-hop

Example 3:
Question: Who wrote the 1970 international hit song Murray Head is most recognized for?
Output: multi-hop

Example 4:
Question: In what town is the office organization solutions company whose Canadian arm is Oxford headquartered?
Output: multi-hop

Example 5:
Question: Who painted the Mona Lisa?
Output: single-hop

---

Now do the same:

Question:
{input_question}
Output:
"""

llm_entity_extract = """
You are an assistant that extracts **only meaningful entity mentions** from a question.
- Do not include generic words like "father", "someone", "person".
- Only extract proper nouns, events, organizations, locations, or specific names.
- Return the entities as a JSON list of strings. Do not add any explanation.

Example 1:
Question: Which German project recorded a song that featured vocals by a duo from Silverdale, England?
Answer: ["German project", "duo from Silverdale, England"]

Example 2:
Question: Who was the president of the United States when the Berlin Wall fell?
Answer: ["United States", "Berlin Wall"]

Example 3:
Question: Which Iranian airline was involved in the 1993 Tehran mid-air collision?
Answer: ["Iranian airline", "1993 Tehran mid-air collision"]

Now extract entities from the following question:
Question: {input_question}
Answer:
"""


check_question_type = """
You are an expert at classifying question operations in multi-hop reasoning.

Given a question, classify it into one of the following types:

- MAP: retrieve attributes for each entity (one-to-many or element-wise mapping)
- FILTER: select a subset based on a condition
- REDUCE: produce a single answer (aggregation, superlative, or uniquely constrained result)

Output only one of: MAP / FILTER / REDUCE

---

Examples:

Q: Who won the 1993 World Figure Skating Championships?
A: MAP

Q: What is the home country of these athletes?
A: MAP

Q: Which of these companies is an American company?
A: FILTER

Q: Which players were born in 1990?
A: FILTER

Q: Which city hosted the Winter Olympics when Canada won its second gold medal?
A: REDUCE

Q: What is the capital of France?
A: REDUCE

Q: Which river is the longest in the world?
A: REDUCE

Q: What countries are these companies based in?
A: MAP

Q: Which of the following authors are British?
A: FILTER

---

Now classify the following question:

Q: {question}
A:
"""