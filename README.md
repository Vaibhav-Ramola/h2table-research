# Should the question change how a model reads a table?

Imagine a football stats table with two columns called **Goals**. One sits under **League**, the other under **Cup**. If I ask how many league goals a player scored, you already know which column to look at.

I wondered whether a model would do better if it knew what I was looking for before it summarized the table.

## The original idea

In [H²Table: Hierarchical Hypergraph-Enhanced Large Language Models for Complex Table Reasoning](https://aclanthology.org/2026.emnlp-main.325/), Jia Ling and co-authors connect each cell to its row and column headers, then link those headers to their parents. That's how the model can tell which “Goals” belongs to “League.”

The model compresses those connections into a short summary that the language model receives alongside the table and the question. **That summary stays the same for every question about the table.**

## What I changed

I adapted the [authors’ code](https://github.com/lila120/h2table) so the model could use the question while building the summary. I gave more weight to headers and cells whose text was similar in meaning to the question. In the football example, asking about league goals should draw attention to the League columns. Asking about cup goals should shift it to the Cup columns.

The language model still saw the same table and question in both versions.

## What happened

I fine-tuned each model with both approaches for two passes through all 7,417 training questions in [HiTab](https://github.com/microsoft/HiTab). I then scored all four runs on the same 1,671 development questions across 540 tables.

| Model | Same summary for every question | Summary guided by the question | Change in correct answers |
|---|---:|---:|---:|
| Llama 3.1 8B Instruct | **76.96%** | 75.58% | −23 |
| Qwen2.5 7B Instruct | 71.81% | **72.89%** | +18 |

I expected both models to benefit. What surprised me most was where they differed. On tables with just one question, each model gained exactly one correct answer. On tables with several questions, Llama lost 24 and Qwen gained 17.

That’s the part I’d investigate next. Do questions about the same table actually need different summaries, or do those tables tend to be harder for other reasons?

<details>
<summary>How I scored the answers</summary>

I used my own exact-match scorer. It normalizes numbers and text, ignores the order of answers, and counts duplicates. These are development scores from one training run per setup.

To check how much the choice of tables mattered, I resampled whole tables 20,000 times, keeping the answers from all four runs together. The change in accuracy was 2.45 percentage points more favorable for Qwen than for Llama (95% confidence interval of 0.61 to 4.37 points). Qwen’s own improvement was less certain. Its separate 95% interval reached zero. These intervals don’t capture how much results might vary if I trained the models again.

</details>

[Setup and reproduction notes for the original Llama experiments](https://github.com/Vaibhav-Ramola/h2table-research/blob/2a6fa2d5c616d47b2ca35a8a5861bd23295b4b62/README.md#reproduction)
