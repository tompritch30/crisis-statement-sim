# PROMPTING: persona-simulation prompt design for Claude Sonnet 5.5 via `claude -p`

Researched 2026-12-11. Sources were opened on that date. Quotes are under 15 words each. **UNVERIFIED** marks a claim that is my inference or that I have not tested on Claude.

---

## A. Official Anthropic guidance that applies here

- **Give context and reasons, not bare rules.** "Claude can generalize from the explanation." The Best Practices page shows a rule paired with its reason beating the bare rule. https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices#add-context-to-improve-performance
- **Golden rule.** Treat Claude as "a brilliant but new employee who lacks context". Explain why the simulation exists and what a good answer looks like. (same page, "Be clear and direct")
- **Put the role in the system prompt.** "Even a single sentence makes a difference." For characters, the Increase Consistency page says to give detailed background, personality and quirks. https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/claude-prompting-best-practices#give-claude-a-role and https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/increase-consistency#keep-claude-in-character
- **Use XML tags to separate instructions, persona, stimulus and questions.** "Wrapping each type of content in its own tag … reduces misinterpretation." (Best Practices, "Structure prompts with XML tags")
- **Say what to do, not what not to do.** Best Practices, "Control the format of responses". A positive target works better than a ban list.
- **Name the specific anti-patterns.** The Opus 5.5 guide says a generic "avoid X" instruction "mostly swaps one default for another". What works is naming concrete patterns and extending the list after each pilot. The guide's example is frontend design; applying it to prose is my inference (**UNVERIFIED** for this task). https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-opus-5-5#frontend-design-defaults
- **Examples are strong steering, so use them with care.** The docs recommend "3–5 examples for best results", relevant and diverse, in `<example>` tags. In this study, examples would anchor the answers and reduce spread, so the recommendation is no answer examples. At most, show the JSON shape (my judgement, **UNVERIFIED**). (Best Practices, "Use examples effectively")
- **Prefill is gone.** Prefill on the last assistant turn is "no longer supported starting with Claude 4.6 models" and returns a 400 error. For JSON, use structured outputs. For refusals, Anthropic says clear prompting without prefill "should be sufficient". (Best Practices, "Migrating away from prefilled responses")
- **Structured outputs over prompt-only JSON.** "For guaranteed JSON schema conformance … use Structured Outputs." https://platform.claude.com/docs/en/test-and-evaluate/strengthen-guardrails/increase-consistency
- **Sonnet 5.5 specifics** (https://platform.claude.com/docs/en/build-with-claude/prompt-engineering/prompting-claude-sonnet-5-5):
  - Effort is the main control. API default is `high`. For chat or latency-sensitive work, "start at `medium` or `low`". Asking in the prompt to think less "doesn't reliably reduce its thinking".
  - JSON on reasoning tasks: with structured outputs the model "often answers without thinking first". Anthropic's fix for accuracy tasks is the line "Think the problem through before you answer." Our task is a gut reaction, not an accuracy task, so test with and without that line (**UNVERIFIED** which wins).
  - With structured outputs, treat `stop_reason: "max_tokens"` as a failure and retry.
  - Do not ask for reasoning in the response text. It invites the `reasoning_extraction` refusal category. "A short explanation of the answer" is still fine. A one-line in-character reaction is not internal reasoning, so I expect no refusal (**UNVERIFIED**).
  - Sonnet 5.5 refusal categories include `general_harms`, and "Benign work can also trigger this category". Log every refusal (`structured_output` missing) and do not silently drop it.
- **Temperature.** No current page I read documents temperature as a lever for 5.x models, and `claude -p` exposes no temperature flag (see B). So the spread between personas has to come from the persona and the prompt, not from sampling (**UNVERIFIED** whether the API accepts temperature on Sonnet 5.5; irrelevant for `claude -p`).
- **An earlier internal summary of the Opus 5.5 guide** agrees with the above:
  - Effort is the main control.
  - Use positive targets plus reasons.
  - Narrow instructions get followed literally and under-deliver.
  - "Double-check" instructions compound.
  - Name the specific anti-patterns.
  - Separate the writer from the judge.

## B. `claude -p` flags for this study (exact, tested on Claude Code 2.1.289 on Linux)

Recommended call, one persona per process:

```bash
claude -p \
  --model claude-sonnet-5-5 \
  --safe-mode \
  --system-prompt-file sys_<persona_id>.txt \
  --tools "" \
  --strict-mcp-config \
  --no-session-persistence \
  --output-format json \
  --json-schema "$(cat schema.json)" \
  --effort <low|medium|high> \
  < user_<persona_id>_<condition>.txt
```

What each flag does:

- `--system-prompt` / `--system-prompt-file` replaces the entire Claude Code system prompt. The CLI reference says it "Replaces the entire default prompt". `--append-*` would keep the coding-assistant identity, which is wrong for this study.
  - Claude Code v2.1.275 and later: a line containing only `__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__` gives the text above it its own cache breakpoint. Use it to separate the static instructions from the per-persona block.
  - Docs: https://code.claude.com/docs/en/cli-reference#system-prompt-flags
- `--safe-mode` is required in practice. Without it, the CLI loads the local user's own configuration (CLAUDE.md, memory, skills and MCP context), about 6,700 tokens, even with a custom system prompt and `--tools ""`. That contaminates every persona. `--safe-mode` removes it and keeps the CLI's login working.
  - `--bare` also strips this, but it needs `ANTHROPIC_API_KEY` ("OAuth and keychain are never read").
  - Measured proof (same call, prompt "Say OK."):

    ```
    == flags:                     total_in= 7075 thinking= 0
    == flags: --safe-mode         total_in= 388  thinking= 0
    == flags: --safe-mode --strict-mcp-config --disable-slash-commands   total_in= 388
    == flags: --effort low        total_in= 7075 thinking= 0
    ```
- `--tools ""` disables all built-in tools. Per the docs it removes `EndConversation` only when no MCP tools remain, so pair it with `--strict-mcp-config`.
- `--json-schema '<schema>'` returns schema-validated JSON in the `structured_output` field of the `--output-format json` envelope.
  - Docs: if the run ends without valid output (for example a refusal) "the response has no `structured_output` field", so check for it.
  - `format` is not enforced. Use `enum`, `minimum` and `maximum` instead.
  - Observed behaviour: it is implemented as a tool turn (`num_turns: 2`, `stop_reason: "tool_use"`, about 500 extra input tokens). `--max-turns 1` still succeeded.
  - Docs: https://code.claude.com/docs/en/headless#get-structured-output
  - Tested output:

    ```
    {"score": 7} 2 tool_use 921 ['claude-sonnet-5-5']          # --safe-mode + --json-schema
    success False {'score': 7} 2 completed                      # + --max-turns 1, prompt via stdin
    ```
- `--no-session-persistence` keeps each call stateless, so there is no carry-over between personas.
- `--effort low|medium|high|xhigh|max` exists. Default thinking on these trivial tests was 0 tokens. Pilot `low` against `high` on 10 personas before choosing (**UNVERIFIED** effect on spread).
- Not available: a temperature, top_p or seed flag (none in `claude --help`), and prefill.
- Envelope fields useful for logging: `total_cost_usd`, `modelUsage`, `usage.output_tokens_details.thinking_tokens`, `is_error`, `session_id`.

## C. Persona-prompt do / don't, from the research literature

**Do**

- **Render each survey row as a first-person backstory or interview, not as a label list.**
  - Argyle et al. condition on "thousands of socio-demographic backstories" from real survey rows. https://arxiv.org/abs/2209.06899
  - Anthology uses first-person life narratives and reports "up to 18% improvement" in matching human distributions over the Bio/QA baselines. https://arxiv.org/abs/2407.06576 (method details from https://arxiv.org/html/2407.06576)
- **Prefer interview-style framing over "You are a [race] [gender]".** Lutz et al. compared direct ("You are…"), third-person ("Think of…") and interview Q&A formats. The interview format gave the best opinion alignment, a result reported for OLMo-2-7B. Interview plus name priming gave the fewest stereotyped "marked words" across models. The larger models stereotyped more. Only open models were tested. https://arxiv.org/abs/2507.16076
- **Signal identity through names and facts, not adjectives.**
  - Wang et al. found identity-coded names were "more likely to represent in-group portrayals" than explicit labels. Neither method fully fixes misportrayal. https://arxiv.org/html/2402.01908
  - Both papers tested older open and GPT models. Whether this holds on Claude is **UNVERIFIED**.
- **Give the model more about the person than demographics.**
  - Park et al.: demographic-only agents scored 60.4% on the GSS, against 69.4% for interview-grounded agents (humans' own test-retest: 79.5%). https://arxiv.org/abs/2411.10109
  - Pew's 2026 digital twins (final model Claude Opus 4.6) cut error by adding extended profile variables. Their prompt allows incomplete knowledge and refusals, and tells the model not to show "more knowledge, precision or consistency than a real person would have". https://www.pewresearch.org/data-labs/2026/09/30/methodology-silicon-samples/
- **Randomise or reverse option order, and record which order each persona saw.** Without that adjustment, models show a bias "towards survey responses labeled with the letter "A"". After adjustment, answers trend toward uniform. https://arxiv.org/abs/2306.07951
- **Validate spread, not just means.** Check conditional variance, dimensionality and within-segment heterogeneity. Synthetic answers track the group mean too closely: "personas constrain synthetic answers much more strongly than they constrain the people". https://arxiv.org/abs/2611.27449
- **Pilot free-text first.** Direct numeric ratings "produce unrealistic response distributions". Asking for a free-text reaction and mapping it to the scale gave about 90% of human test-retest reliability. Worth a pilot arm here. https://arxiv.org/abs/2510.08338

**Don't**

- **Don't trust that demographics alone create spread.**
  - Persona variables explain "<10% variance" in human subjective annotations. https://arxiv.org/abs/2402.10811
  - Yet in models, persona attributes explain 0.47 to 0.62 of response variance, against 0.19 for humans (2611.27449). That is caricature by over-determination.
- **Don't add one dominant cue.** In 2611.27449, removing the three strongest cues halved persona-explained variance, and then the models "re-anchored" on the rest.
  - Present the assigned trust level as one ordinary trait among several, not as the headline.
  - Do not write sentences that tell the model how the trait should drive the answer.
- **Don't treat temperature, "be diverse" instructions or richer backstories as the cure.** In 2611.29805 these mostly add noise and cut test-retest reliability. Stable individual predispositions worked better: Latent-Predisposition Personas "introduces stable individual differences rather than noise". https://arxiv.org/abs/2611.29805
- **Don't assume steering fixes alignment.** Misalignment "persists even after explicitly steering" toward groups. Groups such as 65+ and widowed people are poorly represented. https://arxiv.org/abs/2303.17548
- **Don't read aggregate similarity as validity.**
  - Bisbee et al. found aggregate means looked close, but regressions on synthetic data led to different conclusions. https://doi.org/10.1017/pan.2024.5
  - Li et al. report "homogenization stems from prioritizing modal responses". https://arxiv.org/abs/2507.02919
- **Don't let the stimulus wording flatter the model's values.** Preference-trained assistants show sycophancy ("match user beliefs over truthful ones"). https://arxiv.org/abs/2310.13548
  - That paper is about agreeing with the user. Extending it to agreeing with "responsible-sounding" statements is my inference (**UNVERIFIED**).
  - Practical consequence: no evaluative words in condition names or surrounding text. Never "transparent statement" or "denial".
- **Don't expect hyper-rational or hyper-accurate humans.**
  - Park et al.: grounding did not fix "hyper-rationality in economic games".
  - Aher et al. found a "hyper-accuracy distortion". https://arxiv.org/abs/2208.10264
  - So name inattention, skimming and not owning the product as allowed outcomes.

## D. Recommended skeleton (structure only, no statement text)

One call per persona × condition. Everything above the boundary is identical across all 100 personas and 6 conditions, so it caches. Everything below varies.

**System prompt (file)**

1. `<purpose>`: one paragraph. This is a research simulation of how ordinary US households react to a product-safety news item. The study needs the real range of reactions: indifferent, busy, angry, trusting, confused, cynical. One person's honest answer is more useful than a balanced or sensible one.
   - Reason: Anthropic's context-plus-reason principle. A stated legitimate purpose should pre-empt refusals and moralising (**UNVERIFIED**; measure the refusal rate).
2. `<how_to_answer>`: positive targets, each with its reason.
   - Answer as this one person would in the next 24 hours, given their money, time, home and habits.
   - Use the words they would use.
   - They read it once, maybe skimmed it, on a phone or a TV chyron.
   - They may not have seen the news before.
   - "Don't know", "didn't really register" and "wouldn't bother" are valid.
   - Reason: Pew's "no more knowledge, precision or consistency than a real person" rule, plus the hyper-rationality findings.
3. `<patterns_that_are_wrong_here>`: a short named list, to be extended after each pilot (Opus 5.5 "name the pattern" advice).
   - Judging the statement as a communications professional would ("strong messaging", "takes accountability", "transparency").
   - Speaking as an AI or adding ethics commentary.
   - Defaulting to 50 or 5 when unsure.
   - Giving the "responsible citizen" answer the person would not actually do.
   - Making the person's race, region or income the reason for the reaction.
4. Line containing only `__SYSTEM_PROMPT_DYNAMIC_BOUNDARY__`.
   - Reason: caching of the static part (CLI v2.1.275+).
5. `<person>`: deterministic first-person interview built only from the RECS fields plus assigned trust. Q/A lines such as "How old are you? / Who lives with you? / What's your home like? / Roughly what does the household bring in?". Trust in big business goes in as one ordinary attitude line among others.
   - Optional A/B arm: a name consistent with the row instead of an explicit race label.
   - Reason: Argyle, Anthology and Lutz (interview format), Wang (names over labels), and 2611.27449 (no dominant cue).
   - Rule: never invent facts that are not in the data. Derived facts, such as "apartment" implying a small kitchen, are allowed only if a fixed rule table produces them, so they are reproducible.

**User prompt (stdin)**

1. One framing sentence: "Earlier today you came across this, from the company that makes your air fryer." Whether the person owns the product is a study design decision; keep the sentence identical across conditions.
2. `<statement>…</statement>` holding the stimulus verbatim. No condition label and no evaluative adjectives.
   - Reason: sycophancy and framing risk.
3. `<questions>`, in this order:
   - (a) A gut reaction in one or two sentences, in their own words. Ask for a reaction, not reasoning.
     - Reason: the free-text-first finding (2510.08338). Not asking for reasoning avoids the `reasoning_extraction` refusal.
   - (b) The 24-hour action. Options are listed in the persona's assigned order (forward or reversed) with neutral IDs, not A to E letters.
     - Reason: avoids the letter-A bias. Order is logged.
   - (c) 0-100 check-unit, 0-100 contact-company, trust 0-10 and buy-again 0-10, each with a one-line anchor for its endpoints.
   - (d) "What do you still want to know or get?" (short free text).
4. No answer examples. Format comes from `--json-schema`.

**JSON schema**

- `enum` for the action IDs.
- `integer` with `minimum`/`maximum` for the scales.
- `maxLength` on the free-text fields.
- `additionalProperties: false`.
- Field order follows the question order, reaction first. Whether property order in the schema affects the order of generation is **UNVERIFIED**.

**Run design that the prompt cannot fix**

- Temperature cannot be set, so run each persona × condition 2-3 times to estimate within-person variance. In 2611.27449, repeated generation added only 12% of human residual variance.
- Report the between-persona SD per measure against a human benchmark if one exists.
- Keep a separate judge pass to flag PR-speak and caricature.
- Extend the named-pattern list from what the judge finds.
