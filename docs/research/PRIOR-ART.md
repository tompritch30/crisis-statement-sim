# Prior art: LLM persona simulation for testing crisis statements

Researched 2026-12-11. Read-only public web + GitHub. Raw notes; decisions taken from it are in ../DECISIONS.md.

Conventions: every claim links to the page that was opened. **UNVERIFIED** = only seen in a search snippet, secondary source, or abstract without the number. Quotes are under 15 words. No number here is invented; where we computed something ourselves it says so.

---

## 1. How others build LLM personas from public data

| Work | Persona method | What worked (numbers) | Failure modes found |
|---|---|---|---|
| **Argyle et al. 2023, "Out of One, Many"** ([Political Analysis](https://www.cambridge.org/core/journals/political-analysis/article/out-of-one-many-using-language-models-to-simulate-human-samples/035D7C8A55B237942FB6DBAD7CAA4E49)) | "Silicon sampling": one first-person backstory per real ANES respondent (race, gender, age, ideology, party ID, interest, church attendance, discusses politics, patriotism, state). GPT-3. | Vote choice tetrachoric correlation with ANES 0.90 (2012), 0.92 (2016), 0.94 (2020). Two-party share e.g. 2012 Romney 0.391 sim vs 0.404 real. Study 3: mean Cramér's V difference 0.026. Study 1 cost $29. | Pure independents mismatched; mild partisan lean; outputs sometimes incoherent and need regex parsing. Defines 4 "algorithmic fidelity" criteria (Turing test, backward continuity, forward continuity, pattern correspondence). |
| **Park et al., "Generative Agent Simulations of 1,000 People" / revised "AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion"** ([arXiv 2411.10109](https://arxiv.org/abs/2411.10109), PDF text extracted) | 2-hour AI voice interviews with 1,052 US adults (American Voices Project protocol) + surveys; compared prompting with demographics only, self-written persona, survey, interview, combined. | GSS accuracy: demographics 60.4%, interview 69.4%, survey 69.3%, combined 72.8%, vs participants' own 2-week test-retest 79.5%. Big Five r: demographics 0.73, persona 0.75, combined 0.86 (human retest 0.95). Fine-tuned Qwen3.5-27B: 75.2% GSS. **Experiments: demographic simulation inflated effect sizes by a median 8.2x (combined 4.9x), yet simulated vs real effect sizes correlated r = 0.92 across 5 studies.** | Eight named distortions: biased means, compressed variance, distorted distributions, over-correlated items, collapse onto one dimension, ideological sorting, amplified effects, hyper-rationality. Demographic sims "agree with a generic simulation 75% of the time" vs the real person 61%. Persona sims leaned 15.6 points toward the demographic stereotype. In 1 of 5 studies demographic sims produced a significant effect where humans had none (d = 0.23 vs 0.04). Note: the original v1 "85% normalized accuracy" headline is superseded by this revision; I did not re-open v1, so treat 85% as **UNVERIFIED** for citation. |
| **Anthology (Moon et al., EMNLP 2024)** ([arXiv HTML](https://arxiv.org/html/2407.06576v4)) | Base models (Llama-3-70B, Mixtral-8x22B) generate life stories from "Tell me about yourself" at T=1.0; each backstory is then given the demographic survey; backstories matched to real respondents by greedy or Hungarian max-weight matching on demographic probability. | Pew ATP waves 34, 92, 99. Llama-3-70B greedy-matched Anthology beat Bio and QA baselines on Wasserstein distance in all three waves (e.g. W92 0.313 vs 0.348 Bio / 0.371 QA). Headline "up to 18%" distribution and "27%" consistency gains are for greedy vs random matching on W34. | Gap to humans remains large: human-vs-human WD 0.057-0.091 vs best model 0.227-0.313. Results are model-dependent (Mixtral Bio beat Anthology on W99). |
| **Santurkar et al. 2023, "Whose Opinions Do LMs Reflect?" (OpinionQA)** ([arXiv 2303.17548](https://arxiv.org/abs/2303.17548), PDF text extracted) | 1,498 Pew ATP questions, 60 US demographic groups; representativeness = 1 - Wasserstein between model and human opinion distributions; steering via QA / BIO / PORTRAY context. | Robust to template and answer-order permutation (their App. B.4). Every one of 60 human groups is more representative of the US than any model tested. | RLHF models skew liberal, educated, wealthy and collapse to the modal answer (text-davinci-003 gave ">99% approval" of Biden). Poorly represented groups: 65+, Mormon, widowed. Steering helps but "none of the disparities ... disappear." |
| **Bisbee et al. 2024, "Synthetic Replacements for Human Survey Data?"** ([Political Analysis](https://doi.org/10.1017/pan.2024.5), PDF text extracted) | ChatGPT-3.5 given ANES-respondent personas, 11 feeling thermometers, T=1. | Synthetic means all within 1 SD of ANES means. | "Far smaller standard deviations"; 48% of regression coefficients significantly different from ANES, and sign flips in 32% of those; subgroup means off by 0.5-1 SD (10-20 thermometer points); same prompt gave different results April vs July 2023; sensitive to small prompt wording changes. Temperature raises variance (their SI 2). |
| **PersonaHub (Tencent, Ge et al. 2024)** ([arXiv 2406.20094](https://arxiv.org/abs/2406.20094)) | 1 billion personas "automatically curated from web data", built for synthetic data generation (maths, instructions, NPCs). | Scale and diversity of roles. | Not tied to US demographic marginals; no representativeness evaluation on the abstract page; data CC BY-NC-SA 4.0 per repo badge (see section 6). Reject as a sampling frame. |
| **NVIDIA Nemotron-Personas-USA** ([HF dataset](https://huggingface.co/datasets/nvidia/Nemotron-Personas-USA), [blog](https://huggingface.co/blog/nvidia/nemotron-personas-usa)) | Synthetic personas "aligned with" Census/BLS distributions; fields age, sex, marital status, education, occupation, city/state/zip, persona text. | CC BY 4.0, direct parquet download, no gating seen. ~1M rows in viewer (blog says 6M). | No income field in the open version. Census alignment is the vendor's claim (**UNVERIFIED**). Good for texture, not as the evidential backbone. |
| **SSR (Maier et al. 2025, PyMC Labs)** ([arXiv 2510.08338](https://arxiv.org/html/2510.08338)) | Personas with demographics give free-text purchase intent; text embedded and compared with 5 reference statements per Likert point (6 reference sets averaged). GPT-4o, Gemini-2.0-flash, T=0.5, 2 samples per persona. | 57 product surveys, 9,300 human responses. SSR reached 90% of human test-retest "correlation attainment" (ranking of concepts) with KS similarity 0.88 (GPT-4o). Direct Likert: ~80% attainment but KS only 0.26-0.39. | Direct Likert answers piled on "3". **Removing demographics kept the mean right but dropped correlation attainment from 92% to ~50%** (Gemini). Reference sets were tuned on the same 57 surveys. |
| **Wang, Morgenstern & Dickerson 2025** ([arXiv 2402.01908](https://arxiv.org/abs/2402.01908), Nature Machine Intelligence 7:400-411 per a citing paper, **UNVERIFIED** venue detail) | 4 LLMs vs 3,200 human participants across 16 identities. | Inference-time fixes "reduce" harms (abstract gives no sizes). Arxiv figures note identity-coded names beat explicit identity labels for some groups (search snippet, **UNVERIFIED**). | Misportrayal (out-group view of a group), flattening (too little within-group diversity), essentialising identity. |
| **Dominguez-Olmedo, Hardt & Mendler-Dünner 2024** ([NeurIPS / arXiv HTML](https://arxiv.org/html/2306.07951v4)) | 43 LLMs answer 25 ACS questions; compared with ~3.2M census respondents. | Shows the right control: randomise answer order. | After randomising order, base-model answers are near uniform; even GPT-4 is closer to census than to uniform on only 6 of 25 questions. A discriminator told model data from census data with >90% accuracy. |

### Public datasets you can sample personas from in Python in a few hours

From the audience-data agent's live checks (it downloaded and ran RECS itself; see section 5 for URLs).

| Dataset | Access without sign-up? | Licence | Useful fields |
|---|---|---|---|
| **EIA RECS 2024 public microdata** ([page](https://www.eia.gov/consumption/residential/data/2024/index.php?view=microdata), CSV 24.7 MB) | Yes, direct CSV | US government, public domain | `AIRFRYER` (used at least weekly), `NWEIGHT` + 60 replicate weights, income, age, household size, region/state, race, tenure, education. n = 16,676 households. |
| **ACS PUMS CSV** ([www2.census.gov](https://www2.census.gov/programs-surveys/acs/data/pums/)) | Yes, direct zip | Public domain | Full demographic joint distribution; no appliance data |
| Census Data API | No: unkeyed request redirected to missing_key | Free key needs sign-up (blocked for us) | Use the CSVs instead |
| **GSS 2024** ([NORC](https://gss.norc.org/Get-The-Data)) | Page shows no login (download not tested) | NORC terms (not read) | Confidence in major companies (`CONBUS`, codebook name **UNVERIFIED** this session), party ID |
| Nemotron-Personas-USA | Yes | CC BY 4.0 | Texture text, occupation |
| IPUMS USA, Pew ATP, ANES | Registration required | IPUMS bars redistribution ([terms](https://usa.ipums.org/usa/terms.shtml)) | Out of scope for a no-sign-up build |

---

## 2. Known failure modes of LLM survey simulation, and mitigations

| Failure mode | Evidence (numbers where given) | Mitigation / check | How it applies to 4 crisis statements |
|---|---|---|---|
| **Answer-position / label bias** | All 43 models show "A-bias"; after randomising option order base models go near-uniform; GPT-4 closer to census than uniform on only 6/25 ACS questions ([Dominguez-Olmedo et al. 2024](https://arxiv.org/html/2306.07951v4)). 20 LLMs prefer certain option IDs due to token priors; PriDe debiases by permuting contents ([Zheng et al., ICLR 2024](https://arxiv.org/abs/2309.03882)). | Randomise option order and scale direction; average over permutations. | Show **one statement per call** (between-subjects) so statements never compete on position. If a forced ranking of all 4 is also asked, randomise order per persona and report position effects. |
| **Midpoint / answer-option collapse** | Direct Likert answers mostly "3", almost never 1 or 5; KS similarity only 0.26 (GPT-4o) / 0.39 (Gemini) vs 0.88 with SSR ([Maier et al. 2025](https://arxiv.org/html/2510.08338)). | Elicit free text, then map to the scale with semantic similarity (SSR) or a follow-up Likert. | Ask "how do you react?" in the persona's words first; score it. |
| **Mean collapse / low variance** | ChatGPT personas show "far smaller standard deviations" than ANES ([Bisbee et al. 2024](https://doi.org/10.1017/pan.2024.5)). RLHF models collapse to the modal view, ">99% approval" example ([Santurkar et al. 2023](https://arxiv.org/abs/2303.17548)). Grounded self-reports closed 57% of the variance-compression gap ([Park et al.](https://arxiv.org/abs/2411.10109)). Simulated spread 0.45 of real (low-star repo, **UNVERIFIED** method: [silicon-sampling-benchmark](https://github.com/sumba101/silicon-sampling-benchmark)). | Ground personas in real records, not labels; report SD per statement; temperature raises variance (Bisbee SI 2) but does not fix bias. | With 100 personas, report the spread, not only the mean; flag if every persona answers alike. |
| **Effect inflation and false positives** | Demographic simulation inflated experimental effect sizes by a median 8.2x (combined self-report 4.9x) ([Park et al.](https://arxiv.org/abs/2411.10109)); predictions "overestimated effect sizes" ([Ashokkumar et al., Nature 2026](https://www.gsb.stanford.edu/faculty-research/publications/large-language-models-can-predict-results-social-science-experiments)); false-positive rate 0.168 vs nominal 0.05 (**UNVERIFIED**, low-star repo). | Interpret rank order, not magnitude. Do not treat p-values from 100 simulated personas as if from 100 humans; express confidence as rank stability / effective human sample ([Huang, Wu & Wang](https://arxiv.org/abs/2502.17773)). | Report "statement X ranked first in N% of bootstrap resamples", not "X is 1.2 points better". |
| **Sycophancy / agreeableness** | Five assistants across four tasks favour responses that "match user beliefs over truthful ones" ([Sharma et al.](https://arxiv.org/abs/2310.13548)). Listed as a core challenge for social simulation ([Anthis et al., ICML 2025](https://arxiv.org/abs/2504.02234)). | Neutral framing; never reveal that the statement is "the CEO's preferred option"; include a **negative control** statement that theory says should lose. | Add a deny/minimise control (SCCT "deny"; denial scored lowest in [Siomkos & Kurzbard](https://www2.aueb.gr/users/siomkos/docs/articles/Siomkos_Kruzbard_1994.pdf)). If the panel does not rank it last, the panel is not discriminating. |
| **Stereotyping / caricature / flattening** | GPT-4 simulations of "political and marginalized groups" and general topics are highly caricature-prone ([Cheng, Piccardi & Yang, EMNLP 2023](https://arxiv.org/abs/2310.11501)). Misportray and flatten groups, 4 LLMs vs 3,200 humans ([Wang et al.](https://arxiv.org/abs/2402.01908)). Persona sims leaned 15.6 points toward the demographic stereotype ([Park et al.](https://arxiv.org/abs/2411.10109)). Twins show stereotyping, ideological bias, "blue shift" ([Peng, Gui et al.](https://arxiv.org/abs/2509.19088)). | Build personas from real microdata rows (joint distributions), avoid identity adjectives; persona ablation; inspect free text for clichés. | Persona = a real RECS household (age, income, household size, region, tenure) + a trust attribute, rather than "a 70-year-old conservative". |
| **Prompt sensitivity** | Up to 76 accuracy points from formatting changes (LLaMA-2-13B); recommend reporting a range across formats ([Sclar et al., ICLR 2024](https://arxiv.org/abs/2310.11324)). Distribution shifts with minor wording changes ([Bisbee et al.](https://doi.org/10.1017/pan.2024.5)). LLMs sensitive to perturbations that do not affect humans; worse after RLHF ([Tjuatja et al.](https://arxiv.org/abs/2311.04076)). | Paraphrase both the stimulus and the question; report rank stability across paraphrases. | Write 2 paraphrases of each statement holding meaning constant. No public repo found does this (section 6), so it is a differentiator. |
| **Confounding inside the prompt** | Changing the treatment (price) in a prompt shifted unspecified confounders such as competitor prices and demographics ([Gui & Toubia](https://arxiv.org/abs/2312.15524)). | Fix all scenario facts in an identical preamble; vary only the statement. | Statement 2 ("what we knew and when") may lead the model to infer prior knowledge; the shared preamble should state the known facts so arms differ only in the statement. |
| **Stochasticity and model drift** | Outputs stochastic; individual matches not expected ([Argyle et al.](https://www.cambridge.org/core/journals/political-analysis/article/out-of-one-many-using-language-models-to-simulate-human-samples/035D7C8A55B237942FB6DBAD7CAA4E49)). Same prompt gave significantly different results April vs July 2023 ([Bisbee et al.](https://doi.org/10.1017/pan.2024.5)). Temperature 0.5 vs 1.5 made little difference to SSR ([Maier et al.](https://arxiv.org/html/2510.08338)). | Repeat runs (seeds); pin the model version string; cache all raw responses. | 3 runs per persona x statement; report run-to-run rank agreement. |
| **Training-data leakage / doctrine recitation** | Accuracy stayed high on studies unpublished before the model's cutoff ([Ashokkumar et al.](https://www.gsb.stanford.edu/faculty-research/publications/large-language-models-can-predict-results-social-science-experiments)); prospective preregistration rules out memorisation ([Bafna et al. 2026](https://arxiv.org/abs/2611.31532)). | Compare persona panel with a no-persona "PR expert" prediction. | The risk here is not memorised answers but the model reciting crisis-PR textbook advice. If the 100-persona result equals the no-persona expert answer, the personas are adding nothing. |
| **Group skew** | RLHF models align with liberal, educated, high-income groups; 65+ poorly represented ([Santurkar et al.](https://arxiv.org/abs/2303.17548)). | Report subgroup cuts with caution, especially 65+. | 65+ are 23% of weekly air-fryer users (RECS, section 5): the weakest-simulated group is a large slice of this audience. |
| **Hyper-rationality** | Not reduced by richer self-reports ([Park et al.](https://arxiv.org/abs/2411.10109)). | Ask about intended behaviour plainly; treat stated intent as an upper bound. | "Would you return the product?" will be over-claimed; real consumer correction is 6% for press-release recalls ([CPSC slides](https://www.slideshare.net/slideshow/cpsc-recall-effectiveness-workshop-recall-data/78744492)). |

**Best-practice check set** (each item backed above): (1) repeat runs; (2) paraphrase robustness; (3) order randomisation for any within-subject ranking; (4) persona ablation (none / demographics / full record), since demographics drove ranking signal in SSR (92% vs ~50% correlation attainment); (5) bootstrap over personas for P(rank 1) and a CI on the top-vs-second gap; (6) known-bad negative control; (7) second model family; (8) agreement with an external theory/evidence benchmark (section 4); (9) "effective human sample" framing (Huang et al.). Argyle's four fidelity criteria are the vocabulary reviewers will know.

## 3. LLM message testing: how well do LLMs predict which message wins?

| Study | What was predicted | Result (numbers) | Implication |
|---|---|---|---|
| **Ashokkumar, Hewitt, Ghezae & Willer, Nature 656:115-122 (2026)** ([GSB page](https://www.gsb.stanford.edu/faculty-research/publications/large-language-models-can-predict-results-social-science-experiments)) | Treatment effects in 70 preregistered, nationally representative US survey experiments (469 effects, 119,330 participants), many of them message/framing manipulations | GPT-4 simulated-sample predictions "strongly correlated" with real effects, on a par with pooled human forecasters; held for studies unpublished before the cutoff; overestimated effect sizes. 15 megastudies (606 effects): lower correlations, comparable to pooled experts. The working-paper figures r = 0.85 overall and r = 0.90 for unpublished studies come from a search snippet (**UNVERIFIED**; the GSB page gives no r). | Best available evidence that simulated samples can rank message effects, with magnitude inflated. Megastudies (many similar interventions, closer to our 4 similar statements) are harder. |
| **Park et al.** ([arXiv 2411.10109](https://arxiv.org/abs/2411.10109)) | Effect sizes in 5 replicated experiments | Simulated vs real effect sizes r = 0.92 (combined) and 0.91-0.94 for other conditions; magnitudes inflated 4.9-8.2x; one spurious significant effect. | Ranking works better than magnitude. |
| **Maier et al. (SSR)** ([arXiv 2510.08338](https://arxiv.org/html/2510.08338)) | Which of 57 product concepts gets higher purchase intent | 90% of human test-retest correlation attainment; KS 0.88. Without demographics, attainment fell to ~50%. | Closest commercial analogue to "which message wins"; personas matter for ranking. |
| **Bafna et al. 2026** ([arXiv 2611.31532](https://arxiv.org/abs/2611.31532)) | Preregistered prospective ranking of 22 new survey questions | Spearman ρ = 0.71 on means; subgroup gaps ρ = 0.57-0.88. | Prospective, leakage-free: decent ordering, imperfect. |
| Lippert, Dreber, Johannesson, Uhlmann et al., Royal Society Open Science, Sep 2024 ([Macquarie record](https://researchers.mq.edu.au/en/publications/can-large-language-models-help-predict-results-from-a-complex-beh/); numbers from search snippet, **UNVERIFIED**) | Effects across 27 designs of an anger x target-gender experiment | Correlation of aggregated forecasts with realised effects: GPT-4 0.89, GPT-3.5 0.07, 119 human experts 0.87. | Model generation matters; a strong model is about as good as pooled experts. |
| **Peng, Gui et al., "Digital Twins as Funhouse Mirrors"** ([arXiv 2509.19088](https://arxiv.org/abs/2509.19088)) | 19 preregistered studies, 164 outcomes, twins built from 500+ answers each | Average correlation with human responses r = 0.20; only modestly better than a homogeneous base LLM. | Do not claim individual-level prediction. |
| **Hewitt, Broockman, Coppock et al., APSR 2024** ([Cambridge](https://www.cambridge.org/core/product/identifier/S0003055423001387/type/journal_article)) | Human benchmark: 146 experiments, 617 ads, 51 campaigns, >500,000 respondents | Mean vote effects 0.8-2.3 pts; SD of true ad effects about half the mean. Of 39 theory/practitioner hypotheses about what makes ads work, only 1 held consistently; adjusted R² 0-0.34. | Real differences between messages are modest and hard to predict even for experts, so a simulation should be framed as a cheap pre-test that picks what to field, not a final verdict. |
| **Coppock, Hill & Vavreck 2020, Science Advances** ([author page](https://alexandercoppock.com/coppock_hill_vavreck_2020.html)) | 49 ads, 59 experiments, ~34,000 people | Small average effects; little heterogeneity by sender, receiver or content; attack vs promotional similar. | Expect similar rankings across subgroups; large subgroup reversals in a simulation deserve suspicion. |
| **Gui & Toubia** ([arXiv 2312.15524](https://arxiv.org/abs/2312.15524)) | Simulated demand experiments | Varying the treatment shifted unspecified confounders. | Hold scenario facts fixed across statements. |
| **Crisis communication with LLM-as-participant** | Searched; none found | Only human-participant studies of AI-*written* apologies, e.g. ChatGPT-attributed responses read as less authentic ([Kim 2025, JCCM](https://onlinelibrary.wiley.com/doi/10.1111/1468-5973.70066)). | No validation exists for LLM-simulated crisis-statement testing, so the external SCCT/product-harm benchmark (section 4) is the only available ground truth. |

---

## 4. Crisis communication theory: an external benchmark for the 4 statements

### SCCT and Benoit mapping

How SCCT works ([Coombs & Holladay 2002, PDF](https://staticssl.sagepub.com/sites/default/files/Coombs.pdf)):
- Three crisis clusters: victim (minimal responsibility), accidental (moderate), preventable (strong).
- A "technical breakdown product recall" sits in the **accidental** cluster; their test case was a Sharp TV fire-hazard recall (70,000 sets, faulty supplier connector), very close to an overheating air fryer. A "human breakdown" recall is **preventable**.
- Severity or a track record can move a case up: severe technical accidents should "perhaps be treated more like the preventable cluster."
- Recalls always involve corrective action; SCCT picks what to say alongside it. Apology accepts responsibility and so weakens legal position.
- Perceived responsibility vs reputation: r = -.51 (victim), -.32 (accidental), -.46 (preventable).
- Guidelines (Coombs 2007, via [Wikipedia summary](https://en.wikipedia.org/wiki/Situational_crisis_communication_theory); original paywalled): accidental + no history = **diminish**; accidental + history/poor reputation = **rebuild**; preventable = **rebuild**. Base response of **instructing + adjusting information** is "required for all crises" ([Kim & Sung 2014 PDF](https://www.com.cuhk.edu.hk/publication/sora-journal-2014-revisiting.pdf)).

| # | Statement | SCCT category | Benoit image repair | Risk note |
|---|---|---|---|---|
| 1 | Accountability ("I take responsibility") | Rebuild: apology (+ light bolstering, "people trusted us") | Mortification | SCCT reserves it for preventable/history cases; concedes legal responsibility; gives no safety instruction on its own |
| 2 | Transparency ("what we knew and when") | No named reputation strategy; a promise of future instructing information / disclosure | Weak: promised account-giving | "What we knew and when" can imply prior knowledge, inviting a preventable or reporting-failure frame (Peloton pattern). Our inference. |
| 3 | Independent scrutiny ("independent review ... publish findings") | Adjusting information (corrective action to prevent recurrence) + borrowed third-party credibility | Corrective action | Can read as deferral if it replaces action |
| 4 | Immediate action ("recalling ... halting shipments today") | **Base response**: instructing + adjusting information (corrective action); partial rebuild if remedy offered | Corrective action | Matches CPSC Fast Track criteria ("immediately stop selling and distributing") |

### Empirical evidence, by stakeholder

**Consumers**
- [Siomkos & Kurzbard 1994](https://www2.aueb.gr/users/siomkos/docs/articles/Siomkos_Kruzbard_1994.pdf) (384 consumers; hair dryer + apple juice; denial / involuntary recall / voluntary recall / super-effort). Future purchase of the firm's other products (hair dryer, 7-pt, higher = less harm): 2.35 / 2.48 / 2.67 / **3.06**. Positive media/regulator reaction lowered perceived danger at every response level.
- Ma & Zhan 2016 meta-analysis (J. Public Relations Research 28(2); **UNVERIFIED**, abstract via search): 35 investigations from 24 studies; perceived responsibility vs reputation r = -.54, response strategy vs reputation r = .23. Responsibility attribution matters more than which statement is chosen.
- [Kim & Sung 2014](https://www.com.cuhk.edu.hk/publication/sora-journal-2014-revisiting.pdf) (242 students, 2 crisis types x 5 strategies): reputation strategies were no better than the base instructing+adjusting response; base + compensation beat base alone on corporate evaluation (3.1 vs 2.2, p < .02).
- [Kim, Avery & Lariscy 2009](https://www.com.cuhk.edu.hk/publication/sora-journal-2009-crisis.pdf) (content analysis of 51 crisis studies, authors' judgements not experiments): rated effective: full apology 71.4% (n = 5), mortification 52.4%, corrective action 52.2%, denial 13.8%; any strategy used alone was rated ineffective.
- [Dardis & Haigh 2009](https://www.emerald.com/insight/content/doi/10.1108/13563280910931108/full/html): product-harm experiment; "reducing offensiveness" beat corrective action and mortification on reputation.
- Kim, Ferrin, Cooper & Dirks 2004 (J. Applied Psychology; **UNVERIFIED**): apology repairs trust better for competence violations; denial better for integrity violations. A defective part is a competence violation; "what we knew" makes it an integrity question.
- [Heinze, Uhlmann & Diermeier "Unlikely allies" (manuscript)](https://www.socialjudgments.com/docs/Heinze.Uhlmann.Diermeier.Unlikely_Allies.pdf) (N = 268, product-harm scenario, 9-pt evaluation): independent investigation by a consumer group 5.64 vs internal investigation 4.75 vs none 4.37 (F(2,265) = 22.95, p < .001); internal was not significantly better than nothing (p = .15). Larger benefit for liberals; ns when conservative values primed. Directly supports statement 3 only if the reviewer is genuinely independent.

**Investors**
- Chen, Ganesan & Liu 2009, Journal of Marketing ([MSI abstract](https://msi.org/working-papers/does-a-firms-product-recall-strategy-affect-its-financial-value)): CPSC recalls 1996-2007; proactive recalls hurt firm value more than passive ones (read as a signal of severity/cost). Abnormal-return sizes **UNVERIFIED** (full text not opened).
- [Adams & ten Brinke 2015, "Saving face?"](https://lbsresearch.london.edu/id/eprint/105): inappropriate emotion (smiling) during a CEO apology predicts negative returns for up to three months.
- Peloton, 5 May 2021 recall + apology: shares about -15%, ~$4B value ([Fortune](https://fortune.com/2021/05/05/peloton-treadmill-recall-pton-stock-share-price-falls/)).
- Event studies (abstracts only, **UNVERIFIED** detail): delaying a recall enlarges the stock drop ([NBER w15183](https://www.nber.org/system/files/working_papers/w15183/w15183.pdf)).

**Regulators (CPSC)**
- Section 15(b): report "within 24 hours of obtaining reportable information" ([CPSC duty to report](https://cpsc.gov/Business--Manufacturing/Recall-Guidance/Duty-To-Report-Questions)).
- [Fast Track recall](https://cpsc.gov/Business--Manufacturing/Recall-Guidance/CPSC-Fast-Track-Recall-Program): firm must offer a consumer remedy and immediately stop sale/distribution; reward is no preliminary hazard determination.
- [Peloton civil penalty $19,065,000](https://www.cpsc.gov/Newsroom/News-Releases/2023/Peloton-Agrees-to-Pay-19-Million-Civil-Penalty-for-Failure-to-Immediately-Report-Tread-Treadmill-Entrapment-Hazards-and-for-Distributing-Recalled-Treadmills) for late reporting and distributing recalled units. Regulators punish delay, not wording.

**Media / third parties**
- Stealing thunder (Arpan & Roskos-Ewoldsen 2005; Claeys & Cauberghe 2012, **UNVERIFIED**, abstracts via search): self-disclosure first raises credibility and reduces the importance of which strategy is used.

### Cases

| Case | SCCT type | Response | Size / outcome | Source |
|---|---|---|---|---|
| J&J Tylenol 1982 | Victim (tampering): not a defect analogue | National recall | >31M bottles; share fell from >35% to <8%, recovered within a year | [PBS](https://www.pbs.org/newshour/health/tylenol-murders-1982) |
| Samsung Galaxy Note7 2016 | Accidental, worsened by failed replacements | Recall 15 Sep, discontinued 11 Oct | ~1M US units initially; 92 overheating reports, 26 burns, 55 property damage; >$5B forecast loss | [CPSC](https://cpsc.gov/Recalls/2016/Samsung-Recalls-Galaxy-Note7-Smartphones), [Fortune](https://fortune.com/2016/10/13/samsung-profit-hit-note-7-failure/) |
| Peloton Tread+ 2021 | Accidental, then preventable once delay surfaced | First called CPSC warning "inaccurate and misleading", then recall + CEO apology | ~125,000 units; 72 incidents, 1 child death; stock -15%; $19.065M penalty | [CPSC recall](https://www.cpsc.gov/Recalls/2021/Peloton-Recalls-Tread-Plus-Treadmills-After-One-Child-Died-and-More-than-70-Incidents-Reported?language=en), [NBC](https://www.nbcnews.com/business/consumer/peloton-reverses-course-recalling-all-treadmills-after-safety-concerns-one-n1266384) |
| **Cosori (Atekcity) air fryer 2023** | Accidental (overheating wire connection) | Fast Track recall 23 Feb 2023; free replacement, no receipt needed | ~2M US + 250k Canada + 21k Mexico; 205 reports of fire/burning/melting/overheating/smoke; 10 minor burns; 23 property damage; sold Jun 2018-Dec 2022 at $70-130 | [CPSC](https://www.cpsc.gov/Recalls/2023/Two-Million-COSORI-Air-Fryers-Recalled-by-Atekcity-Due-to-Fire-and-Burn-Hazards) |
| Best Buy Insignia air fryers 2022 | Accidental | Refund | ~635k US; 68 US fire/burn/melt reports; 2 injuries | [CPSC](https://www.cpsc.gov/Recalls/2022/Best-Buy-Recalls-Insignia-Air-Fryers-and-Air-Fryer-Ovens-Due-to-Fire-and-Burn-Hazards) |
| Other air-fryer recalls | Accidental | Various | Insignia 2024 ~187k; PowerXL 2023 ~319k; Secura 2023 ~6.4k; Gourmia Nov 2026 ~176k (via CPSC recall API, agent live query) | [CPSC API query](https://www.saferproducts.gov/RestWebServices/Recall?format=json&ProductName=air%20fryer) |

### What the evidence predicts, by audience

1. **Consumers / owners:** statement 4 first (base response; voluntary recall / super-effort least harmful to purchase intent, Siomkos). Statement 1 second, stronger when the fault reads as competence not integrity. Statement 3 modest plus if truly independent (Heinze). Statement 2 weakest; may raise "what did they know?"
2. **Investors:** order may flip short-term; proactive recall carries a more negative stock reaction (Chen et al. 2009). Apology admits liability (Coombs & Holladay 2002).
3. **Regulators:** statement 4 is what CPSC rewards (Fast Track); statement 2 only credible if reported within 24 hours.
4. **Media:** acting/disclosing first shortens coverage; independent beats internal review.
5. **Overall:** literature favours 4 + 1 combined. Because strategy explains much less of reputation than perceived responsibility (r = .23 vs -.54, **UNVERIFIED** meta-analysis), the **true gaps between the four statements should be modest**. A simulation that shows huge gaps is a warning sign.

---

## 5. Audience data: "US owners of the affected air fryer"

### Penetration and owner demographics
- **EIA RECS 2024 microdata, our own weighted computation** (audience agent ran it; re-run 2026-12-11, which printed `overall weekly-use 43.7% (SE 0.11)` and the age/region/income/size/tenure rows below; scratchpad is temporary, so copy the script if it is needed later; data [recs2024_public_v1.csv](https://www.eia.gov/consumption/residential/data/2024/csv/recs2024_public_v1.csv)): **43.7% of US households use an air fryer at least weekly** (n = 16,676, weighted 132.5M; replicate-weight SE ~0.1 pt). This is weekly use, not ownership. Preliminary v1 file.

| Group | Weekly-use rate | Share of weekly users |
|---|---|---|
| Age 18-34 / 35-49 / 50-64 / 65+ | 54% / 53% / 47% / 30% | 20% / 29% / 28% / 23% |
| Income <$50k / $50-100k / $100-150k / $150k+ | 39% / 45% / 47% / 47% | 31% / 31% / 17% / 20% |
| Household size 1 / 2 / 3 / 4+ | 33% / 43% / 52% / 57% | 25% / 33% / 17% / 26% |
| South / West / Midwest / Northeast | 47% / 43% / 43% / 39% | 42% / 22% / 21% / 15% |
| Own / rent | 42% / 47% | 65% / 34% |
| White / Black / Asian / Hispanic | 42% / 53% / 52% / 51% | 76% / 12% / 7% / 14% |

- Ownership (secondary, **UNVERIFIED**): Circana "nearly two-thirds" of households in Jan 2023, up from 11% in 2017 ([Star Tribune](https://www.startribune.com/air-fryer-instructions-appear-on-food-packaging-as-the-cooking-methods-popularity-grows-appliance/600287806)); NFRA trade body 71% (no method) ([PerishableNews](https://perishablenews.com/retailfoodservice/air-fryers-are-now-in-71-of-american-homes-and-frozen-and-refrigerated-brands-are-positioned-to-win/)). [Circana primary page](https://www.circana.com/post/america-reveals-what-s-in-their-kitchens-their-recipe-usage-and-cooking-skills) gives only that two-thirds of owners used it in the past 4 weeks.

### Recall response behaviour (CPSC)
- [CPSC 2018 Recall Effectiveness Workshop report](https://www.cpsc.gov/s3fs-public/Recall_Effectiveness_Workshop_Report-2018.pdf): 865 closed cases FY2014-16, overall correction rate 65% (all levels of the chain).
- [CPSC workshop slides](https://www.slideshare.net/slideshow/cpsc-recall-effectiveness-workshop-recall-data/78744492): consumer-level correction **50% for direct-notice Recall Alerts vs 6% for press-release recalls**.
- [CPSC 2016 Report to Congress](https://www.cpsc.gov/s3fs-public/February_2016_Report_to_Congress_Pursuant_to_Section_104d_Recall_Notification_Effectiveness-FINAL.pdf): across 21 recalls, average 33% of consumer units returned/repaired; average 13% product registration (range 1-45%); cites a 2015 U. Michigan survey (n = 522): 31% "always or usually" register products.
- [GAO-21-56](https://www.gao.gov/products/GAO-21-56): correction rate is CPSC's only effectiveness metric; only 61% of firms filed monthly progress reports >75% of the time.

### Trust and recall expectations
- [Gallup June 2025 topline](https://news.gallup.com/file/poll/692660/2025_07_17_Confidence%20in%20Institutions%20Topline%20and%20Tabs.pdf): **15%** confident in big business (great deal + quite a lot); 43% very little; small business 70%. By party ([Gallup](https://news.gallup.com/poll/270296/americans-dislike-big-business.aspx)): R 26%, I 13%, D 11%.
- Edelman 2026: US has the largest high-vs-low income trust gap, 29 points (**UNVERIFIED**, PDFs 403).
- [Harris Poll for Marketpoint Recall, 2017](https://www.agilitypr.com/pr-news/public-relations/brand-crises-product-recalls-anger-consumers-get-prepared/) (n = 2,081, online non-probability): 85% get angry at a crisis/recall; 63% angered by slow response; 63% by refusal to acknowledge; 60% by lack of communication.
- [Morning Consult 2025](https://intel.morningconsult.com/mc-content/analysis/how-to-respond-brand-crisis-2025) (n = 4,410): apology + admission of wrongdoing and updated procedures lead by "a notable gap" (percentages in paywalled chart, **UNVERIFIED**).
- [YouGov 2023](https://yougov.com/en-us/articles/47449-how-americans-react-to-electronics-and-phone-recalls) (n = 1,178): after an electronics recall, 49% likely and 37% unlikely to buy the brand again; reasons among unlikely: safety 71%, loss of trust 54%, how the recall was handled 41%.

### Data for alternative audiences
- **Regulators/CPSC:** keyless [Recall REST API](https://www.saferproducts.gov/RestWebServices/Recall?format=json&ProductName=air%20fryer) (7 air-fryer recalls returned live); SaferProducts.gov incident API may need a key ([FAQ](https://www.saferproducts.gov/FAQs/FrequentlyAskedQuestions11)).
- **Investors:** recall event-study literature (above); no microdata for persona sampling.
- **Safety advocates:** [US PIRG Safe at Home 2024](https://publicinterestnetwork.org/wp-content/uploads/2024/03/SAFE-AT-HOME-FINAL.pdf), [Consumer Reports "When recalls fail"](https://www.consumerreports.org/recalls/when-recalls-fail/), Kids In Danger 2024 (22% of children's-product units recovered from consumers, **UNVERIFIED**, cert error).
- **Retail buyers:** only trade-press numbers (US air fryer spend $958M in 2022 per Circana via press, **UNVERIFIED**); would need hand-specified personas.

---

## 6. Related public repos

**Exact matches: none found.** No public repo or paper found that uses LLM personas to test crisis or recall statements (gh repo/code search and web search, 2026-12-11).

Near miss: [alaamd-1000/artificial-societies-lab](https://github.com/alaamd-1000/artificial-societies-lab) (1 star; classical agent-based crisis-warning model, no LLM, no CEO statements).

Stars from `gh api` on 2026-12-11.

| Repo | Stars | Licence | Last push | Approach | Validation | Verdict |
|---|---|---|---|---|---|---|
| [pymc-labs/semantic-similarity-rating](https://github.com/pymc-labs/semantic-similarity-rating) | 273 | Apache-2.0 | 2026-10-23 | Free text -> embedding similarity to anchor statements -> Likert pmf | Paper: 90% of test-retest, KS > 0.85 | **Adopt** for the outcome measure |
| [microsoft/TinyTroupe](https://github.com/microsoft/TinyTroupe) | 7,765 | MIT | 2026-12-11 | Persona factory, conversations, focus groups | `ABRandomizer` order blinding; `StatisticalTester` (t, Welch, Mann-Whitney, ANOVA, chi-sq, KS) | Borrow ideas; too heavy/chatty for 400+ calls |
| [expectedparrot/edsl](https://github.com/expectedparrot/edsl) | 525 | MIT | 2026-12-11 | Agents x questions x models, tabular results | Option/block randomisation (code-search hit, not read) | Borrow idea; big dependency |
| [StanfordHCI/genagents](https://github.com/StanfordHCI/genagents) | 644 | MIT | 2024-11-18 | Park et al. agents; 3,000+ GSS-demographic agents | Test-retest benchmark is in the paper, not the repo | Borrow persona-grounding idea |
| [joonspk-research/generative_agents](https://github.com/joonspk-research/generative_agents) | 22,475 | Apache-2.0 | 2024-08-05 | Smallville sandbox | None relevant | Reject |
| [tencent-ailab/persona-hub](https://github.com/tencent-ailab/persona-hub) | 1,691 | Code MIT, data CC BY-NC-SA 4.0 (badges) | 2025-02-19 | 1B web-derived personas | None | Reject (not US-representative, non-commercial) |
| [CannyLab/anthology](https://github.com/CannyLab/anthology) | 37 | BSD-3 | 2026-02-10 | Backstories + demographic matching | Pew ATP comparison (paper) | Borrow matching idea |
| [tatsu-lab/opinions_qa](https://github.com/tatsu-lab/opinions_qa) | 124 | none | 2024-05-02 | Pew questions to LMs | 1 - Wasserstein representativeness | Borrow metric idea |
| [JosephJeesungSuh/subpop](https://github.com/JosephJeesungSuh/subpop) | 53 | BSD-3 | 2025-04-21 | Fine-tune for subgroup opinion distributions | Real survey comparison | Reject (needs fine-tuning); cite |
| [yw3453/uq-llm-survey-simulation](https://github.com/yw3453/uq-llm-survey-simulation) | 5 | MIT | 2026-12-06 | Code for "How Many Human Survey Respondents is a LLM Worth?" (ICML 2025) | CIs that account for sim-vs-human gap | Borrow idea for the confidence check |
| [sumba101/silicon-sampling-benchmark](https://github.com/sumba101/silicon-sampling-benchmark) | 2 | NOASSERTION | 2026-08-02 | Do LLM-respondent studies reach human conclusions? | README: direction agreement 0.840 [0.767, 0.892]; false-positive rate 0.168 vs nominal 0.05; simulated spread 0.45 of real (low-star, **UNVERIFIED** method) | Cite the caveat only |
| [BayramAnnakov/synthetic-market-research](https://github.com/BayramAnnakov/synthetic-market-research) | 49 | MIT | 2026-02-14 | Personas + SSR via local sentence-transformers + segment breakdown | Relies on SSR paper | Borrow pipeline shape |
| [StartupBros-com/synthetic-panel](https://github.com/StartupBros-com/synthetic-panel) | 2 | MIT | 2026-12-07 | Message-variant comparison with SSR (all-MiniLM-L6-v2), n samples per persona | Labels results "directional only" | Closest in shape; borrow framing |
| [takechanman1228/claude-persona](https://github.com/takechanman1228/claude-persona) | 65 | MIT | 2026-12-06 | One isolated schema-checked call per persona; cost logging | None | Borrow isolation + logging |
| [camel-ai/oasis](https://github.com/camel-ai/oasis) / [google-deepmind/concordia](https://github.com/google-deepmind/concordia) / [tsinghua-fib-lab/AgentSociety](https://github.com/tsinghua-fib-lab/AgentSociety) | 5,521 / 1,970 / 1,446 | Apache-2.0 | Dec 2026 | Large social/network simulators | Not survey validation | Reject for a few-hour build; mention as "network spread" future work |
| [wingated/out_of_one_many](https://github.com/wingated/out_of_one_many) | 4 | MIT | 2022-11-29 | Argyle et al. replication code | ANES comparison | Cite only |

**Gap we can own:** nobody found paraphrases the *stimulus itself* (the four statements) as a robustness check; SSR repos vary only the anchor sets. Few repos report bootstrap CIs on the *difference* between variants or rank stability.


---

## 7. Decisions this supports

| Decision | Recommended | Alternatives rejected, and why | Sources |
|---|---|---|---|
| **Audience** | US owners of the affected air fryer (consumers) | **Investors:** no persona microdata, and their reaction is a market price (event studies), not an individual attitude. **Regulators/CPSC:** a handful of people whose response is set by law (24-hour reporting, Fast Track), so simulating 100 of them adds nothing. **Retail buyers:** no public data. **Safety advocates:** small, ideologically uniform group. | RECS `AIRFRYER` gives a real sampling frame (s5); SSR validation is on consumers (s1, s3); CPSC Fast Track and 15(b) (s4); Chen et al. 2009 (s4) |
| **Why owners matter to the CEO** | The statement has to get people to act on the recall. Consumer correction is 6% for press-release recalls vs 50% with direct notice; Cosori had 205 incident reports across ~2M units. | n/a | [CPSC slides](https://www.slideshare.net/slideshow/cpsc-recall-effectiveness-workshop-recall-data/78744492), [Cosori recall](https://www.cpsc.gov/Recalls/2023/Two-Million-COSORI-Air-Fryers-Recalled-by-Atekcity-Due-to-Fire-and-Burn-Hazards) |
| **Persona source** | Sample 100 RECS 2024 households with `AIRFRYER == 1`, probability proportional to `NWEIGHT` (public domain, direct CSV). Add a trust-in-business attribute calibrated to Gallup (15% confident; R 26 / I 13 / D 11), or match to GSS. Nemotron-Personas-USA optional, for texture only. | **PersonaHub:** not US-representative, data CC BY-NC-SA. **LLM-invented personas:** flattening and caricature. **Census API / IPUMS / Pew / ANES:** need sign-up. **Nemotron as the backbone:** census alignment is the vendor's claim and there is no income field. | s1 dataset table; s5; [Wang et al.](https://arxiv.org/abs/2402.01908); [Cheng et al.](https://arxiv.org/abs/2310.11501) |
| **Persona format** | First-person backstory rendered from the record's fields (Argyle/Anthology style); no identity adjectives. | Label lists ("65+, Republican"): stereotype lean of 15.6 points in Park et al. | [Argyle](https://www.cambridge.org/core/journals/political-analysis/article/out-of-one-many-using-language-models-to-simulate-human-samples/035D7C8A55B237942FB6DBAD7CAA4E49), [Anthology](https://arxiv.org/html/2407.06576v4), [Park](https://arxiv.org/abs/2411.10109) |
| **Prompt structure** | Identical scenario preamble (fixed facts: model, incidents, what is known), then **one statement per call** (between-subjects). Optional secondary within-persona ranking with randomised order. | All four statements in one prompt as the primary design: position/label bias, and statements contaminate each other. | [Dominguez-Olmedo](https://arxiv.org/html/2306.07951v4), [Zheng](https://arxiv.org/abs/2309.03882), [Gui & Toubia](https://arxiv.org/abs/2312.15524) |
| **Outcome measure** | Free-text reaction, scored with SSR against anchor sentences on 2-3 business outcomes: trust in brand, intent to act on the recall, intent to buy the brand again. Cross-check with a follow-up Likert. | Direct 1-5 Likert: piles on "3" (KS 0.26-0.39). Sentiment score: not tied to a decision. | [Maier et al.](https://arxiv.org/html/2510.08338), [pymc-labs SSR](https://github.com/pymc-labs/semantic-similarity-rating), [YouGov recall reasons](https://yougov.com/en-us/articles/47449-how-americans-react-to-electronics-and-phone-recalls) |
| **Confidence checks** | Core: bootstrap over personas giving P(each statement ranks 1st) and a CI on the top-vs-second gap; 3 repeat runs; 2 paraphrases per statement; persona ablation (none / demographics / full). Plus a **deny/minimise negative control** that should rank last, and a no-persona "PR expert" baseline to detect doctrine recitation. Stretch: second model family. | A single run with point estimates, or treating 100 simulated personas as 100 humans for p-values. Inflation runs 4.9-8.2x (Park), and the false-positive rate of 0.168 is UNVERIFIED. | s2 table; [Sclar](https://arxiv.org/abs/2310.11324); [Huang et al.](https://arxiv.org/abs/2502.17773) |
| **External benchmark** | Compare the simulated ranking with the evidence-based consumer prediction: 4 (recall) > 1 (accountability) > 3 (independent review) > 2 (transparency). Say plainly that this order is a literature synthesis and not a measured human result for these exact words. | Using the simulation alone: no validation exists for LLM-simulated crisis statements (s3). | [Coombs & Holladay 2002](https://staticssl.sagepub.com/sites/default/files/Coombs.pdf), [Siomkos & Kurzbard](https://www2.aueb.gr/users/siomkos/docs/articles/Siomkos_Kruzbard_1994.pdf), [Heinze et al.](https://www.socialjudgments.com/docs/Heinze.Uhlmann.Diermeier.Unlikely_Allies.pdf), [Kim & Sung](https://www.com.cuhk.edu.hk/publication/sora-journal-2014-revisiting.pdf) |
| **Expected gap size** | Expect modest differences; treat a huge gap as a red flag. | Presenting the magnitude as real. | Ma & Zhan r = .23 vs -.54 (UNVERIFIED); [Hewitt et al. APSR](https://www.cambridge.org/core/product/identifier/S0003055423001387/type/journal_article) SD about half the mean; [Park](https://arxiv.org/abs/2411.10109) inflation |
| **What to claim** | The ranking and its stability, plus the segments where it flips (e.g. 65+, low trust), flagged as the least reliable cells. | Individual-level prediction (r = 0.20 for twins) or exact percentages. | [Peng, Gui et al.](https://arxiv.org/abs/2509.19088), [Santurkar](https://arxiv.org/abs/2303.17548) |

## 8. Three-slide story: research facts that support it

This is a frame for the deck. Results are not predicted; fill in from the run.

**Slide 1: Approach ("Who we asked and how").**
- Audience = owners, because the statement's job is to get people to act: 6% vs 50% consumer correction, press release vs direct notice (CPSC).
- 100 personas drawn from real US households in the government's 2024 energy survey that use an air fryer weekly (43.7% of households). The panel skews 35-64, larger households, and the South, and 23% are 65+ (RECS, our computation).
- Each persona reads one statement and reacts in their own words; reactions are scored on trust, recall action and repurchase (SSR, validated at 90% of human test-retest on 57 consumer surveys).

**Slide 2: Finding ("What resonated").**
- Ranking with bootstrap intervals, plus one segment cut.
- Next to it, the external benchmark: what 30 years of product-harm research predicts for consumers (recall first; apology helps for competence failures; independent review helps only if truly independent; "what we knew" invites suspicion). Agreement or disagreement is itself the story.
- One verbatim persona quote per statement (short).

**Slide 3: Recommendation + confidence.**
- Lead with the action that wins, fold in the accountability line (literature favours combining corrective action with rebuild), and push the notification channel, since direct notice beats a press release roughly 8:1 on correction (50% vs 6%).
- Confidence box:
  - share of bootstrap resamples with the same winner
  - stable across paraphrases, repeat runs and persona ablation?
  - negative control ranked last?
  - agrees with the external benchmark?
- Caveat line: LLM panels rank messages reasonably well (Nature 2026; r = 0.92 across 5 experiments in Park et al.) but inflate effect sizes 5-8x, so this is a pre-test to choose what to field with a real 300-500-person survey, not a substitute. Note that the 300-500 survey size is our suggestion, not sourced.

**Appendix candidates.**
1. Persona composition vs RECS weighted marginals (table above).
2. SCCT/Benoit mapping of the 4 statements.
3. Robustness grid (paraphrase x run x ablation x model).
4. Failure-mode checklist (s2) with what we did about each.
5. Prompt templates and anchor sentences.
6. Real-case anchors: Cosori 2023 (Fast Track, ~2M units), Peloton 2021 (initial denial, then apology; -15% stock; $19.065M penalty).
7. Cost and runtime of the run.
8. Audience-choice rationale: why not investors or regulators.

---

## URLs and repos actually opened (proof)

Opened by me in this session (WebFetch, or PDF text extracted locally with pdftotext):
- https://www.cambridge.org/core/journals/political-analysis/article/out-of-one-many-using-language-models-to-simulate-human-samples/035D7C8A55B237942FB6DBAD7CAA4E49
- https://arxiv.org/abs/2411.10109 and https://arxiv.org/pdf/2411.10109 (text extracted)
- https://arxiv.org/abs/2407.06576 and https://arxiv.org/html/2407.06576v4
- https://arxiv.org/abs/2303.17548 and https://arxiv.org/pdf/2303.17548 (text extracted)
- https://www.cambridge.org/core/services/aop-cambridge-core/content/view/B92267DC26195C7F36E63EA04A47D2FE/S1047198724000056a.pdf/... (Bisbee, text extracted)
- https://arxiv.org/abs/2510.08338 and https://arxiv.org/html/2510.08338
- https://www.gsb.stanford.edu/faculty-research/publications/large-language-models-can-predict-results-social-science-experiments
- https://arxiv.org/html/2306.07951v4
- https://arxiv.org/abs/2406.20094
- https://arxiv.org/abs/2402.01908
- https://arxiv.org/abs/2611.31532
- https://www.cambridge.org/core/product/identifier/S0003055423001387/type/journal_article
- https://arxiv.org/abs/2502.17773
- https://arxiv.org/abs/2310.11324
- https://arxiv.org/abs/2309.03882
- https://arxiv.org/abs/2310.13548
- https://arxiv.org/abs/2310.11501
- https://arxiv.org/abs/2311.04076
- https://arxiv.org/abs/2504.02234
- https://arxiv.org/abs/2509.19088
- https://arxiv.org/abs/2408.09682 (opened to check a citation; it is a different paper, Chen, Hu & Lu, so the citation was corrected)

Search-result-only (not opened): Coppock/Hill/Vavreck author page, Gui & Toubia arXiv listing, Lippert et al. records, Kim 2025 JCCM, Ma & Zhan 2016.

Opened by the delegated sub-agents (crisis comms, audience data, GitHub); full lists in sections 4-6:
- CPSC pages: Cosori 2023, Insignia 2022, Samsung Note7, Peloton recall + penalty, Duty to Report, Fast Track, 2018 Recall Effectiveness Workshop report, 2016 Report to Congress, Recall REST API query.
- Papers: Coombs & Holladay 2002 PDF, Siomkos & Kurzbard 1994 PDF, Heinze et al. PDF, Kim et al. 2009 PDF, Kim & Sung 2014 PDF, MSI Chen et al. abstract, LBS Adams & ten Brinke, Emerald Dardis & Haigh, ISB Dawar & Pillutla.
- Data and surveys: EIA RECS 2024 page + CSV + codebook, www2.census.gov PUMS, GSS, IPUMS terms, Pew datasets, HF Nemotron-Personas-USA + blog, Gallup topline PDF + pages, YouGov, Morning Consult, Agility PR (Harris), GAO-21-56, Circana, PerishableNews.
- GitHub via `gh api` (stars on 2026-12-11): microsoft/TinyTroupe, joonspk-research/generative_agents, StanfordHCI/genagents, tencent-ailab/persona-hub, camel-ai/oasis, expectedparrot/edsl, tatsu-lab/opinions_qa, google-deepmind/concordia, tsinghua-fib-lab/AgentSociety, CannyLab/anthology, JosephJeesungSuh/subpop, YSocialTwin/YSocial, alaamd-1000/artificial-societies-lab, pymc-labs/semantic-similarity-rating, plus search hits listed in s6.
